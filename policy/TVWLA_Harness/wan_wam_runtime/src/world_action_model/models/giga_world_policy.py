"""GigaBrain-0.8-WAM: joint video/action inference."""

from collections import deque
from pathlib import Path
import json
import os
import warnings

import numpy as np
import torch

from world_action_model.policy import WAMPolicy
from .gwp_checkpoint import read_checkpoint
from .gwp_io import ActionCodec, HistoryWindow, compose_observation


class GigaWorldPolicy(WAMPolicy):
    """Joint MoT with checkpoint-derived history, normalization and joint flow.

    The public observation API accepts raw robot state and camera images.
    ``predict_chunk`` generates a full chunk; ``predict_action`` buffers that
    chunk and returns one action per native control step. Deployment YAML sets
    the execution horizon, contact latch and compilation. Reset before changing APIs.
    """

    model_name = "gigabrain08_wam"
    version = "0.8"

    def __init__(self, checkpoint_dir, *, checkpoint_name=None, device="cuda:0",
                 steps=None, seed=None, inference_config=None, execution_horizon=None, velocity_cache=None,
                 deploy_config=None, checkpoint_dataset=None):
        config_path = Path(inference_config) if inference_config else (
            Path(__file__).resolve().parents[3] / "configs/gigabrain08_wam.json"
        )
        runtime = json.loads(config_path.read_text())
        if runtime.get("model_name") != self.model_name:
            raise ValueError(f"Expected runtime configuration for {self.model_name}")
        from .deploy_config import read_deploy_config
        self.deploy_config = read_deploy_config(deploy_config)
        self.execution_config = self.deploy_config.get("inference", {})
        optimization = self.deploy_config.get("optimization", {})
        if steps is None:
            steps = self.execution_config.get("denoise_steps", runtime["denoise_steps"])
        if execution_horizon is None:
            execution_horizon = self.execution_config.get("inference_horizon")
        from .velocity_cache import make_velocity_cache
        cache_config = optimization.get("dit_cache", runtime.get("velocity_cache", False))
        self.velocity_cache = cache_config if velocity_cache is None else velocity_cache
        make_velocity_cache(self.velocity_cache)  # Validate before allocating weights.
        directory, weights, tokenizer, model_config, saved = read_checkpoint(
            checkpoint_dir, checkpoint_name, dataset=checkpoint_dataset)
        data = saved["dataloader"]
        self.codec = ActionCodec(directory, data)
        self._state_dim = len(self.codec.state_slots)
        self.height = int(self.execution_config.get("height", data["height"]))
        self.width = int(self.execution_config.get("width", data["width"]))
        if min(self.height, self.width) < 32 or self.height % 32 or self.width % 32:
            raise ValueError("Image dimensions must be positive multiples of 32")
        self.multiview = bool(data.get("multiview", False))
        self.view_layout = model_config.get("view_layout") or "lshape"
        self.action_horizon = int(data["num_frames"]) - 1
        video_stride = int(data.get("video_stride", 1))
        if self.action_horizon <= 0 or video_stride <= 0 or self.action_horizon % video_stride:
            raise ValueError("Invalid action horizon / video sampling stride")
        self.future_frames = self.action_horizon // video_stride
        if self.future_frames < 4 or self.future_frames % 4:
            raise ValueError("Future RGB frame count must be a positive multiple of four")
        history = data.get("history") or {}
        self.history_enabled = bool(history.get("enabled", False))
        self._history_args = {
            "frames": int(history.get("frames", 8)) if self.history_enabled else 1,
            "stride": int(history.get("stride", 25)) if self.history_enabled else 1,
            "anchor": bool(history.get("include_episode_first", True)) if self.history_enabled else False,
        }
        if min(self._history_args["frames"], self._history_args["stride"]) < 1:
            raise ValueError("History frames and stride must be positive")
        if (self._history_args["frames"] + int(self._history_args["anchor"])) % 4 != 1:
            raise ValueError("History RGB prefix must have 4k+1 frames")
        self.execution_horizon = self.action_horizon if execution_horizon is None else execution_horizon
        if isinstance(self.execution_horizon, bool) or int(self.execution_horizon) != self.execution_horizon:
            raise ValueError("execution_horizon must be an integer")
        self.execution_horizon = int(self.execution_horizon)
        if not 1 <= self.execution_horizon <= self.action_horizon:
            raise ValueError("execution_horizon must lie within the predicted chunk")
        if seed is None:
            # GWP_POLICY_SEED overrides the config noise seed (evaluation seed replicates).
            seed = os.environ.get("GWP_POLICY_SEED") or runtime["seed"]
        self.seed = int(seed)
        self.video_shift = float(saved["model"]["video_backbone"].get("shift_video", 5))
        self.action_shift = float(saved["model"]["action_backbone"].get("shift_action", 5))
        if min(self.video_shift, self.action_shift) <= 0:
            raise ValueError("Flow shifts must be positive")
        from .gwp_views import PER_VIEW, coding_slots, view_slots
        view_slots(self.height, self.width, self.view_layout)  # A fixed layout requires its own canvas.
        self.view_coding_slots = (coding_slots(self.height, self.width, self.view_layout)
                                  if model_config.get("view_encode") == PER_VIEW else None)
        if model_config.get("dynamic_history", {}).get("enabled", False) and make_velocity_cache(self.velocity_cache):
            # Routing depends on the current noisy streams, so velocity reuse is disabled.
            warnings.warn("Disabling the velocity cache for a dynamic-history checkpoint", stacklevel=2)
            self.velocity_cache = False
        super().__init__(weights, str(tokenizer), model_config=model_config, device=device,
                         steps=steps, joint_video_action=True,
                         text_encoder_device=optimization.get("text_encoder_device"))
        from .mot_math import configure_joint_compile
        configure_joint_compile(self.model, optimization.get("compile", {}))
        prompt_cache = optimization.get("prompt_embed_cache", {})
        self.prompt_cache_enabled = prompt_cache.get("enabled", True)
        self.prompt_cache_size = int(prompt_cache.get("maxsize", 32))
        if self.prompt_cache_size < 1:
            raise ValueError("Prompt cache capacity must be positive")
        self.decode_video = bool(optimization.get("decode_video", False))
        self.checkpoint_path = weights
        self._closed = False
        self.reset()

    def history_indices(self, control_step):
        return HistoryWindow(**self._history_args).indices(control_step)

    def _compose(self, cameras):
        return compose_observation(cameras, height=self.height, width=self.width, multiview=self.multiview,
                                   view_layout=getattr(self, "view_layout", None))

    def _prepare(self, observation, mode):
        if self._closed:
            raise RuntimeError("Policy is closed")
        if self._api_mode is not None and self._api_mode != mode:
            raise ValueError("Call reset() before switching chunk/action interfaces")
        state = self.codec.encode_state(observation["state"])
        prompt = observation.get("prompt", "")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        image = self._compose(observation["images"])
        env = observation.get("env_idx", 0)
        history = self._histories.get(env, HistoryWindow(**self._history_args))
        if self.history_enabled and "control_step" not in observation:
            raise ValueError("History inference requires a native control_step")
        episode = observation.get("episode_id")
        fresh_episode = history.last_step is None or episode != history.episode
        next_step = 0 if history.last_step is None or episode != history.episode else history.last_step + 1
        step = observation.get("control_step", next_step)
        explicit = observation.get("history_images")
        if explicit is not None:
            explicit = [self._compose(cameras) for cameras in explicit]
        frames, discontinuity = history.append(image, step, episode, explicit,
                                               observation.get("history_frame_indices"))
        self._histories[env] = history
        if discontinuity:
            self._buffers.pop(env, None)
            if fresh_episode:
                self._execution_states.pop(env, None)
            elif env in self._execution_states:
                self._execution_states[env].reset()
        self._api_mode = mode
        return env, frames, state, prompt

    def _generate_multi(self, frames, state, prompt, seeds):
        """Batched multi-seed generation sharing a single 3D VAE prefix encode and single B=len(seeds) DiT pass."""
        pixels = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames]).copy())
        pixels = (pixels.to(self.device, torch.bfloat16) * (2 / 255) - 1).permute(0, 3, 1, 2)
        clean = self._encode_video(pixels.permute(1, 0, 2, 3)[None])
        resolved_seeds = [self.seed if s is None else int(s) for s in seeds]
        if getattr(self, "velocity_cache", None):
            out = []
            for s in resolved_seeds:
                result = self.predict_joint(
                    video=pixels,
                    state=state,
                    prompt=prompt,
                    action_dim_mask=self.codec.active_mask,
                    action_horizon=self.action_horizon,
                    future_frames=self.future_frames,
                    seed=s,
                    video_shift=self.video_shift,
                    action_shift=self.action_shift,
                    velocity_cache=self.velocity_cache,
                    precomputed_clean=clean,
                )
                actions = self.codec.decode_actions(result["actions"])
                if not np.isfinite(actions).all():
                    raise RuntimeError("Inference produced non-finite actions")
                out.append(actions)
            return out

        raw_batch = self.predict_joint_batch(
            clean=clean,
            state=state,
            prompt=prompt,
            action_dim_mask=self.codec.active_mask,
            action_horizon=self.action_horizon,
            future_frames=self.future_frames,
            seeds=resolved_seeds,
            video_shift=self.video_shift,
            action_shift=self.action_shift,
        )
        out = []
        for bi in range(len(resolved_seeds)):
            actions = self.codec.decode_actions(raw_batch[bi])
            if not np.isfinite(actions).all():
                raise RuntimeError("Inference produced non-finite actions")
            out.append(actions)
        return out

    def _generate(self, frames, state, prompt, decode_video=False, seed=None):
        pixels = torch.from_numpy(np.stack([np.asarray(frame) for frame in frames]).copy())
        # Normalize after the BF16 cast, matching the existing checkpoint input convention.
        pixels = (pixels.to(self.device, torch.bfloat16) * (2 / 255) - 1).permute(0, 3, 1, 2)
        result = self.predict_joint(video=pixels, state=state, prompt=prompt,
                                    action_dim_mask=self.codec.active_mask, action_horizon=self.action_horizon,
                                    future_frames=self.future_frames,
                                    seed=self.seed if seed is None else seed,
                                    video_shift=self.video_shift, action_shift=self.action_shift,
                                    velocity_cache=getattr(self, "velocity_cache", None))
        actions = self.codec.decode_actions(result["actions"])
        if not np.isfinite(actions).all():
            raise RuntimeError("Inference produced non-finite actions")
        video = None
        if decode_video:
            with torch.no_grad():
                slots = getattr(self, "view_coding_slots", None)
                if slots:
                    from .gwp_views import decode_views
                    factor = self.height // result["video_latents"].shape[-2]
                    decoded = decode_views(lambda z: self.vae.decode(z, self.scale), result["video_latents"],
                                           slots, factor)[0]
                else:
                    decoded = self.vae.decode(result["video_latents"], self.scale)[0]
                video = ((decoded.float().permute(1, 2, 3, 0) + 1) * 127.5).clamp(0, 255).byte().cpu().numpy()
        return {"actions": actions, "video": video}

    def generate(self, observation, *, decode_video=None):
        """Return physical actions and optionally decoded RGB video [T,H,W,3]."""
        _, frames, state, prompt = self._prepare(observation, "chunk")
        decode = getattr(self, "decode_video", False) if decode_video is None else decode_video
        return self._generate(frames, state, prompt, decode)

    def predict_chunk(self, observation):
        return self.generate(observation)["actions"]

    def predict(self, observation):
        """Public full-chunk API for GigaBrain-0.8-WAM."""
        return self.predict_chunk(observation)

    def predict_action(self, observation):
        from .deploy_execution import ActionExecution
        env, frames, state, prompt = self._prepare(observation, "action")
        execution = self._execution_states.get(env)
        if execution is None:
            execution = ActionExecution(getattr(self, "execution_config", {}),
                                        self.execution_horizon, self.codec.binary_dims)
            self._execution_states[env] = execution
        buffer = self._buffers.setdefault(env, deque())
        if not buffer:
            chunks = [self._generate(frames, state, prompt, seed=seed)["actions"]
                      for seed in execution.sample_seeds(self.seed)]
            buffer.extend(execution.prepare(execution.select(chunks)))
        return execution.emit(buffer.popleft())

    def reset(self, seed=None):
        if getattr(self, "_closed", False):
            raise RuntimeError("Policy is closed")
        if seed is not None:
            self.seed = int(seed)
        WAMPolicy.reset(self, self.seed)
        self._histories, self._buffers = {}, {}
        self._execution_states = {}
        self._api_mode = None

    def close(self):
        """Release observation/action caches; delete the policy to free weights."""
        self._histories.clear()
        self._buffers.clear()
        self._execution_states.clear()
        self._prompt_cache.clear()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
