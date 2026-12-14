"""Policy runtime and shared component loading."""
from pathlib import Path
from collections import OrderedDict
import json
import torch

class WAMPolicy:
    def __init__(self, checkpoint, tokenizer_path, vae_config=None, model_config=None, device='cuda:0', steps=10,
                 *, joint_video_action=False, text_encoder_device=None):
        from world_action_model.models import CasualWorldActionTransformer_MoT
        from world_action_model.models.mot_weights import load_transformer,load_vae,load_text_encoder,vae_scale
        from wan.modules.tokenizers import HuggingfaceTokenizer
        if model_config is None:
            model_config = Path(__file__).resolve().parents[2]/'configs/model_defaults.json'
        cfg=dict(model_config) if isinstance(model_config, dict) else json.loads(Path(model_config).read_text())
        if not cfg.get('joint_compat') or cfg['in_action_channels']!=80 or cfg['out_action_channels']!=80:
            raise ValueError('The checkpoint requires the 80-slot architecture')
        if not joint_video_action and cfg['attention_mask_mode'] not in ('video_sees_action','isolated'):
            raise ValueError('Action-only inference requires future-video-invisible attention')
        if int(steps)!=steps or steps<1: raise ValueError('steps must be a positive integer')
        self.device=torch.device(device); self.steps=int(steps)
        with torch.device('meta'):
            self.model=CasualWorldActionTransformer_MoT(**cfg)
        self.load_receipt=load_transformer(self.model,checkpoint,assign=True)
        self.model=self.model.to(self.device,torch.bfloat16).eval().requires_grad_(False)
        self.vae=load_vae(checkpoint).to(self.device,torch.bfloat16)
        encoder_device = self.device if text_encoder_device is None else torch.device(text_encoder_device)
        self.text_encoder=load_text_encoder(checkpoint).to(encoder_device,torch.bfloat16)
        self.tokenizer=HuggingfaceTokenizer(tokenizer_path,seq_len=512,clean='whitespace')
        self.scale=vae_scale(vae_config,device=self.device,dtype=torch.bfloat16)
        self.prompt_cache_size=32;self._prompt_cache=OrderedDict();WAMPolicy.reset(self)

    def _encode_prompt(self, prompt):
        """Shared bounded text cache for action-only and joint inference."""
        cache_enabled = getattr(self, "prompt_cache_enabled", True)
        if not cache_enabled or prompt not in self._prompt_cache:
            ids,mask=self.tokenizer([prompt],return_mask=True,add_special_tokens=True)
            encoder_device = next(self.text_encoder.parameters()).device
            if self.device.type == "cuda" and encoder_device.type == "cpu":
                self.text_encoder.to(self.device)
                try:
                    ids_d, mask_d = ids.to(self.device), mask.to(self.device)
                    context = self.text_encoder(ids_d, mask_d).masked_fill(~mask_d.bool()[:, :, None], 0)
                    mask = mask_d
                finally:
                    self.text_encoder.to("cpu")
            else:
                ids,mask=ids.to(encoder_device),mask.to(encoder_device)
                context=self.text_encoder(ids,mask).masked_fill(~mask.bool()[:,:,None],0)
                context, mask = context.to(self.device), mask.to(self.device)
            if not cache_enabled:
                return context, mask
            if len(self._prompt_cache) >= self.prompt_cache_size:
                self._prompt_cache.popitem(last=False)
            self._prompt_cache[prompt] = (context,mask)
        self._prompt_cache.move_to_end(prompt)
        return self._prompt_cache[prompt]

    def reset(self, seed=0):
        self.episode_seed=int(seed); self.query_index=0

    def _encode_video(self, pixels):
        """Clean RGB prefix [1,3,T,H,W] -> latents. Per-view checkpoints encode each camera rectangle."""
        slots = getattr(self, "view_coding_slots", None)
        if not slots:
            return self.vae.encode(pixels, self.scale)
        from world_action_model.models.gwp_views import encode_views
        return encode_views(lambda crops: self.vae.encode(crops, self.scale), pixels, slots)

    def _validate(self,image,state,prompt,mask):
        from world_action_model.inputs import validate_batch
        image=torch.as_tensor(image);state=torch.as_tensor(state);mask=torch.as_tensor(mask)
        if image.ndim!=3 or image.shape[0]!=3 or state.shape!=(1,80) or mask.shape!=(80,):
            raise ValueError('Expected image [3,H,W], state [1,80], mask [80]')
        validate_batch(dict(images=image[None,None].expand(1,5,*image.shape),state=state[None],
            action=torch.zeros((1,32,80),device=state.device),action_dim_mask=mask[None].to(state.device),prompt=[prompt]))
        return dict(images=image[None],state=state,prompt=prompt,action_dim_mask=mask)

    @torch.no_grad()
    def predict(self, *, image, state, prompt, action_dim_mask):
        inputs = self._validate(image, state, prompt, action_dim_mask)
        from world_action_model.flow_sampler import schedule,masked_flow_step
        dtype=torch.bfloat16
        ref=self.vae.encode(inputs["images"][:1].to(self.device,dtype).permute(1,0,2,3)[None],self.scale)
        context,mask = self._encode_prompt(inputs["prompt"])
        state=inputs["state"][None].to(self.device,dtype)
        generator=torch.Generator(device=self.device).manual_seed(self.episode_seed+self.query_index)
        action=torch.randn((1,32,80),device=self.device,dtype=dtype,generator=generator)
        initial=action.clone()
        times,sigmas,_=schedule(steps=self.steps)
        active=inputs["action_dim_mask"].to(self.device)
        for i,t in enumerate(times):
            _,velocity=self.model(ref_latents=ref,noisy_latents=ref[:,:,:0],
                visual_timestep=torch.zeros(1,device=self.device,dtype=dtype),
                action_timestep=t.reshape(1).to(self.device,dtype),encoder_hidden_states=context,
                context_mask=mask.bool(),state=state,action=action)
            sn=float(sigmas[i+1]) if i+1<len(sigmas) else 0.
            action=masked_flow_step(action,velocity,float(sigmas[i]),sn,initial,active)
        self.query_index += 1
        return action[0].float().cpu().numpy()

    @torch.no_grad()
    def predict_joint(self, *, video, state, prompt, action_dim_mask, action_horizon,
                      future_frames, seed=42, video_shift=5., action_shift=5., velocity_cache=None,
                      precomputed_clean=None):
        """Generate future video and actions with the joint MoT.

        ``video`` is the clean RGB prefix [T,3,H,W] in [-1,1]. Future RGB
        length is a multiple of four. Clean latents never participate in Euler
        updates; inactive action slots follow their analytic noise trajectory.
        """
        from world_action_model.flow_sampler import schedule, masked_flow_step
        from world_action_model.models.velocity_cache import make_velocity_cache

        cache = make_velocity_cache(velocity_cache)

        video = torch.as_tensor(video)
        state = torch.as_tensor(state)
        active = torch.as_tensor(action_dim_mask, device=self.device)
        if video.ndim != 4 or video.shape[1] != 3 or video.shape[0] % 4 != 1:
            raise ValueError("Condition video must be [4k+1,3,H,W]")
        if any(d % 32 for d in video.shape[-2:]) or not torch.isfinite(video).all() or video.abs().max() > 1:
            raise ValueError("Condition pixels must be finite in [-1,1], with H/W multiples of 32")
        width = self.model.config.in_action_channels
        if state.shape != (1, width) or not torch.isfinite(state).all():
            raise ValueError(f"Normalized state must be finite [1,{width}]")
        if active.dtype != torch.bool or active.shape != (width,) or not active.any():
            raise ValueError("Expected a nonempty boolean action-slot mask")
        if future_frames < 4 or future_frames % 4 or int(future_frames) != future_frames:
            raise ValueError("future_frames must be a positive multiple of four")
        if action_horizon < 1 or int(action_horizon) != action_horizon:
            raise ValueError("action_horizon must be a positive integer")

        dtype = torch.bfloat16
        if precomputed_clean is not None:
            clean = precomputed_clean
        else:
            pixels = video.to(self.device, dtype).permute(1, 0, 2, 3)[None]
            clean = self._encode_video(pixels)
        context, context_mask = self._encode_prompt(prompt)
        # Draw the whole video grid before slicing: prefix slots consume the
        # same RNG positions as checkpoints trained with a complete grid.
        shape = list(clean.shape)
        shape[2] += int(future_frames) // 4
        noise = torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32, device="cpu")
        future = noise[:, :, clean.shape[2]:].to(self.device, dtype)
        action = torch.randn((1, int(action_horizon), width), device=self.device, dtype=dtype,
                             generator=torch.Generator(device=self.device).manual_seed(seed))
        initial = action.clone()
        state = state[None].to(self.device, dtype)
        vtimes, _, _ = schedule(shift=video_shift, steps=self.steps)
        atimes, _, _ = schedule(shift=action_shift, steps=self.steps)
        # The deployment schedule serializes FP32 timesteps to Python floats
        # before converting back to sigma. Keep that rounding boundary exactly.
        vsigmas = [float(t) / 1000 for t in vtimes] + [0.]
        asigmas = [float(t) / 1000 for t in atimes] + [0.]
        prefix_keep = torch.ones((1, 1, shape[2], 1, 1), device=self.device, dtype=dtype)
        if clean.shape[2] > 1:
            prefix_keep[:, :, :clean.shape[2]] = 0
        for i in range(self.steps):
            cached = cache.get() if cache is not None else None
            if cached is None:
                vflow, aflow = self.model(
                    ref_latents=clean, noisy_latents=future, state=state, action=action,
                    encoder_hidden_states=context, context_mask=context_mask.bool(),
                    visual_timestep=vtimes[i:i+1].to(self.device, dtype),
                    action_timestep=atimes[i:i+1].to(self.device, dtype),
                )
                if cache is not None:
                    vflow = vflow * prefix_keep
                    cache.update(vflow, aflow)
            else:
                vflow, aflow = cached
            future = future + vflow[:, :, clean.shape[2]:] * (vsigmas[i+1]-vsigmas[i])
            action = masked_flow_step(action, aflow, asigmas[i], asigmas[i+1], initial, active)
        return {"actions": action[0].float().cpu().numpy(),
                "video_latents": torch.cat((clean, future), dim=2)}

    @torch.no_grad()
    def predict_joint_batch(self, *, clean, state, prompt, action_dim_mask, action_horizon,
                            future_frames, seeds, video_shift=5., action_shift=5.):
        """Batched multi-seed joint MoT generation sharing a single 3D VAE prefix encode."""
        from world_action_model.flow_sampler import schedule, masked_flow_step

        state = torch.as_tensor(state)
        active = torch.as_tensor(action_dim_mask, device=self.device)
        width = self.model.config.in_action_channels
        if state.shape != (1, width) or not torch.isfinite(state).all():
            raise ValueError(f"Normalized state must be finite [1,{width}]")
        if active.dtype != torch.bool or active.shape != (width,) or not active.any():
            raise ValueError("Expected a nonempty boolean action-slot mask")
        if future_frames < 4 or future_frames % 4 or int(future_frames) != future_frames:
            raise ValueError("future_frames must be a positive multiple of four")
        if action_horizon < 1 or int(action_horizon) != action_horizon:
            raise ValueError("action_horizon must be a positive integer")

        b = len(seeds)
        if b == 0:
            return np.zeros((0, int(action_horizon), width), dtype=np.float32)

        dtype = torch.bfloat16
        context, context_mask = self._encode_prompt(prompt)
        shape = list(clean.shape)
        shape[2] += int(future_frames) // 4

        futures = []
        actions = []
        for s in seeds:
            s_int = int(s)
            noise_s = torch.randn(shape, generator=torch.Generator().manual_seed(s_int), dtype=torch.float32, device="cpu")
            futures.append(noise_s[:, :, clean.shape[2]:].to(self.device, dtype))
            act_s = torch.randn(
                (1, int(action_horizon), width),
                device=self.device,
                dtype=dtype,
                generator=torch.Generator(device=self.device).manual_seed(s_int),
            )
            actions.append(act_s)

        future = torch.cat(futures, dim=0)
        action = torch.cat(actions, dim=0)
        initial = action.clone()
        clean_b = clean.repeat(b, 1, 1, 1, 1)
        state_b = state.to(self.device, dtype).repeat(b, 1)
        ctx_b = context.repeat(b, 1, 1)
        mask_b = context_mask.bool().repeat(b, 1)

        vtimes, _, _ = schedule(shift=video_shift, steps=self.steps)
        atimes, _, _ = schedule(shift=action_shift, steps=self.steps)
        vsigmas = [float(t) / 1000 for t in vtimes] + [0.]
        asigmas = [float(t) / 1000 for t in atimes] + [0.]

        for i in range(self.steps):
            vt_b = vtimes[i:i+1].to(self.device, dtype).repeat(b)
            at_b = atimes[i:i+1].to(self.device, dtype).repeat(b)
            vflow, aflow = self.model(
                ref_latents=clean_b,
                noisy_latents=future,
                state=state_b,
                action=action,
                encoder_hidden_states=ctx_b,
                context_mask=mask_b,
                visual_timestep=vt_b,
                action_timestep=at_b,
            )
            future = future + vflow[:, :, clean.shape[2]:] * (vsigmas[i+1] - vsigmas[i])
            action = masked_flow_step(action, aflow, asigmas[i], asigmas[i+1], initial, active)
        return action.float().cpu().numpy()
