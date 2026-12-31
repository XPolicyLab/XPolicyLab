"""Joint video/action MoT calculations.

GWP owns patch embedding, conditioners, experts, projections and head.
The plain forward remains available through joint_compat=False.
"""
import math
from functools import lru_cache, partial
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class JointRMSNorm(nn.Module):
    def __init__(self, width, eps=1e-6, *, single_cast=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps
        self.single_cast = single_cast

    def forward(self, x):
        # Wan video RMSNorm shares one FP32 cast node; the action
        # implementation has two. In BF16 their backward rounding differs.
        if self.single_cast:
            value = x.float()
            return (value * torch.rsqrt(value.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def configure_joint_modules(model, action_dim, text_dim, action_width, video_width, eps):
    model.state_encoder = nn.Linear(action_dim, text_dim)
    model.action_encoder = nn.Linear(action_dim, action_width)
    model.action_decoder = nn.Linear(action_width, action_dim)
    # Rotary phases are computed explicitly; discard unused buffers,
    # which would otherwise remain on meta after strict assign=True loading.
    for name in ("rope", "action_rope"):
        if hasattr(model, name):
            delattr(model, name)
    del model.action_norm_out
    del model.action_scale_shift_table
    model.norm_out = nn.LayerNorm(video_width, eps=eps, elementwise_affine=False)
    for block in model.blocks:
        for expert, width in ((block.action_expert, action_width), (block.visual_expert, video_width)):
            expert.norm1 = nn.LayerNorm(width, eps=eps, elementwise_affine=False)
            expert.norm3 = nn.LayerNorm(width, eps=eps, elementwise_affine=False)
            expert.norm2 = nn.LayerNorm(width, eps=eps)
            for attn in (expert.attn1, expert.attn2):
                attn.norm_q = JointRMSNorm(video_width, eps, single_cast=expert is block.visual_expert)
                attn.norm_k = JointRMSNorm(video_width, eps, single_cast=expert is block.visual_expert)


def configure_feature_modules(model, *, view_layout, view_encode, view_packing, num_views,
                              action_tokenization, dynamic_history, num_layers, video_width,
                              action_width, action_dim):
    """Create optional per-camera, grouped-action and history-reader parameters.

    Defaults add nothing. Each option is accepted only on the joint path.
    """
    from .gwp_views import CANVAS, PER_VIEW, SEQUENCES, STITCHED, LSHAPE
    model.view_layout = view_layout or LSHAPE
    model.view_encode = view_encode or STITCHED
    model.view_packing = view_packing or CANVAS
    model.action_groups = ()
    model.dynamic_history_reader = None
    tokenization = dict(action_tokenization or {})
    mode = tokenization.pop("mode", "single")
    groups = tokenization.pop("groups", None)
    history_enabled = bool((dynamic_history or {}).get("enabled", False))
    extended = (model.view_layout != LSHAPE or model.view_encode != STITCHED or model.view_packing != CANVAS
                or mode != "single" or history_enabled)
    if extended and not model.joint_compat:
        raise ValueError("View layouts, grouped actions and history readers require joint_compat=True")
    if model.view_encode not in (STITCHED, PER_VIEW) or model.view_packing not in (CANVAS, SEQUENCES):
        raise ValueError(f"Unsupported view_encode/view_packing: {model.view_encode}/{model.view_packing}")
    if model.view_packing == SEQUENCES:
        if model.view_encode != PER_VIEW or int(num_views) < 1:
            raise ValueError("view_packing=sequences requires view_encode=per_view and num_views >= 1")
        model.view_embedding = nn.Parameter(torch.zeros(int(num_views), video_width))
    if tokenization:
        raise ValueError(f"Unknown action tokenization options: {sorted(tokenization)}")
    if mode == "left_right":
        if not isinstance(groups, dict) or set(groups) != {"left", "right"}:
            raise ValueError("left_right action tokenization requires exactly left and right groups")
        seen, validated = set(), []
        for name in ("left", "right"):
            indices = tuple(int(i) for i in groups[name])
            if not indices or any(not 0 <= i < action_dim for i in indices) or seen & set(indices) \
                    or len(set(indices)) != len(indices):
                raise ValueError(f"Invalid or overlapping action group {name!r}")
            seen |= set(indices)
            validated.append(indices)
        model.action_groups = tuple(validated)
        model.action_group_embedding = nn.Parameter(torch.zeros(len(validated), action_width))
    elif mode != "single" or groups is not None:
        raise ValueError(f"Unsupported action tokenization mode: {mode!r}")
    if history_enabled:
        if model.attention_mask_mode != "mutual":
            raise ValueError("Dynamic history requires mutual cross-modal attention")
        from .history_reader import build_history_reader
        model.dynamic_history_reader = build_history_reader(
            dynamic_history, num_layers=num_layers, video_dim=video_width, action_dim=action_width)


def _group_index(model, device):
    cache = model.__dict__.setdefault("_action_group_index", {})
    if device not in cache:
        cache[device] = tuple(torch.tensor(g, dtype=torch.long, device=device) for g in model.action_groups)
    return cache[device]


def encode_actions(model, action):
    """[B,T,A] -> [B,T*G,D]; grouped tokens interleave L_t, R_t (single: [B,T,D])."""
    if not model.action_groups:
        return model.action_encoder(action)
    encoder, tokens = model.action_encoder, []
    for group, index in enumerate(_group_index(model, action.device)):
        token = F.linear(action.index_select(-1, index), encoder.weight.index_select(1, index), encoder.bias)
        tokens.append(token + model.action_group_embedding[group].to(dtype=token.dtype))
    return torch.stack(tokens, dim=2).flatten(1, 2)


def decode_actions(model, tokens):
    """[B,T*G,D] -> [B,T,A]; slots outside every group are zero."""
    if not model.action_groups:
        return model.action_decoder(tokens)
    decoder, count = model.action_decoder, len(model.action_groups)
    grouped = tokens.unflatten(1, (-1, count))
    prediction = tokens.new_zeros((tokens.shape[0], grouped.shape[1], decoder.out_features))
    for group, index in enumerate(_group_index(model, tokens.device)):
        values = F.linear(grouped[:, :, group], decoder.weight.index_select(0, index), decoder.bias.index_select(0, index))
        prediction = prediction.index_copy(-1, index, values)
    return prediction


def sinusoid(t, width):
    # Compute phases in float64, then cast exactly once.
    freqs = torch.pow(10000., -torch.arange(width // 2, device=t.device, dtype=torch.float64) / (width // 2))
    phase = t.reshape(-1).double()[:, None] * freqs
    return torch.cat((phase.cos(), phase.sin()), -1).to(t.dtype)


def conditioner(module, timestep, context, width):
    encoded = module.time_embedder(sinusoid(timestep, width))
    encoded = encoded.reshape(*timestep.shape, -1)
    modulation = module.time_proj(module.act_fn(encoded)).unflatten(-1, (6, -1))
    return encoded, modulation, module.text_embedder(context)


@lru_cache(maxsize=32)
def _cpu_frequencies(length, width):
    # Preserve the checkpoint implementation's CPU reciprocal-power ordering.
    # Negative GPU powers are mathematically equivalent but not bit-identical.
    inverse = 1.0 / (10000. ** (torch.arange(0, width, 2, device="cpu").double() / width))
    phase = torch.outer(torch.arange(length, device="cpu").double(), inverse)
    return torch.polar(torch.ones_like(phase), phase)


def frequencies(length, width, device):
    return _cpu_frequencies(length, width).to(device)


def video_frequencies(grid, width, device):
    f, h, w = grid
    hdim = wdim = 2 * (width // 6)
    tdim = width - hdim - wdim
    tf = frequencies(f, tdim, device)[:, None, None].expand(f, h, w, -1)
    hf = frequencies(h, hdim, device)[None, :, None].expand(f, h, w, -1)
    wf = frequencies(w, wdim, device)[None, None, :].expand(f, h, w, -1)
    return torch.cat((tf, hf, wf), -1).reshape(f * h * w, -1)


def sequence_frequencies(grid, rows, cols, width, device):
    """Video RoPE whose rows/columns restart inside every camera rectangle; time is shared."""
    f, h, w = grid
    hdim = wdim = 2 * (width // 6)
    tdim = width - hdim - wdim
    tf = frequencies(f, tdim, device)[:, None, None].expand(f, h, w, -1)
    hf = frequencies(int(rows.max()) + 1, hdim, device)[rows.to(device)][None].expand(f, h, w, -1)
    wf = frequencies(int(cols.max()) + 1, wdim, device)[cols.to(device)][None].expand(f, h, w, -1)
    return torch.cat((tf, hf, wf), -1).reshape(f * h * w, -1)


def view_tokens(model, grid, device):
    """``(view_id, rows, cols, kept)`` for sequences packing, else ``None``.

    ``kept`` holds flat (f h w) indices of camera tokens over all frames, or
    ``None`` when the layout has no padding.
    """
    if getattr(model, "view_packing", "canvas") != "sequences":
        return None
    from .gwp_views import view_token_index
    f, h, w = grid
    view_id, rows, cols, kept = view_token_index(h, w, model.view_layout)
    if kept is not None:
        cache = model.__dict__.setdefault("_view_kept_tokens", {})
        key = (f, h, w, str(device), model.view_layout)
        if key not in cache:
            offsets = torch.arange(f) * (h * w)
            cache[key] = (offsets.view(-1, 1) + kept.view(1, -1)).reshape(-1).to(device)
        kept = cache[key]
    return view_id, rows, cols, kept


def rotary(x, freqs, heads):
    b, s, _ = x.shape
    z = torch.view_as_complex(x.double().reshape(b, s, heads, -1, 2))
    return torch.view_as_real(z * freqs[None, :, None]).flatten(-2).reshape(b, s, -1).to(x.dtype)


def attention(q, k, v, heads, mask=None):
    b, s, dim = q.shape
    split = lambda x: x.reshape(b, -1, heads, dim // heads).transpose(1, 2)
    out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask, dropout_p=0.)
    return out.transpose(1, 2).reshape(b, s, dim)


def visibility(actions, video, prefix, mode, device):
    # Concatenation order: [video, action].
    if mode not in {"mutual", "action_sees_video", "video_sees_action", "isolated"}:
        raise ValueError("Unknown cross-modal attention mode: " + mode)
    mask = torch.zeros(video + actions, video + actions, device=device, dtype=torch.bool)
    mask[:video, :video] = True
    mask[video:, video:] = True
    mask[:prefix, prefix:video] = False
    mask[video:, :prefix] = True
    if mode in {"mutual", "action_sees_video"}:
        mask[video:, :video] = True
    if mode in {"mutual", "video_sees_action"}:
        mask[prefix:video, video:] = True
    return mask[None, None]


def pre(expert, x, modulation, freqs):
    params = expert.scale_shift_table.to(modulation.dtype) + modulation
    axis = 2 if params.ndim == 4 else 1
    parts = params.chunk(6, dim=axis)
    if axis == 2:
        parts = tuple(v.squeeze(2) for v in parts)
    shift, scale, gate, fshift, fscale, fgate = parts
    h = expert.norm1(x) * (1 + scale) + shift
    a = expert.attn1
    q = rotary(a.norm_q(a.to_q(h)), freqs, a.heads)
    k = rotary(a.norm_k(a.to_k(h)), freqs, a.heads)
    return q, k, a.to_v(h), (gate, fshift, fscale, fgate)


def post(expert, x, mixed, context, context_mask, parts):
    gate, shift, scale, fgate = parts
    x = x + gate * expert.attn1.to_out[0](mixed)
    h = expert.norm2(x)
    a = expert.attn2
    # Training K/V MUST retain their graph. The old GWP prefix-cache helper
    # detaches K/V for inference and must not be used on this training path.
    q, k, v = a.norm_q(a.to_q(h)), a.norm_k(a.to_k(context)), a.to_v(context)
    x = x + a.to_out[0](attention(q, k, v, a.heads, context_mask[:, None, None]))
    return x + fgate * expert.ffn(expert.norm3(x) * (1 + scale) + shift)


def block_forward(block, action, video, acontext, vcontext, atime, vtime, afreq, vfreq, mask, cmask):
    qa, ka, va, pa = pre(block.action_expert, action, atime, afreq)
    qv, kv, vv, pv = pre(block.visual_expert, video, vtime, vfreq)
    mixed = attention(torch.cat((qv, qa), 1), torch.cat((kv, ka), 1),
                      torch.cat((vv, va), 1), block.action_expert.attn1.heads, mask)
    n = video.shape[1]
    return (post(block.action_expert, action, mixed[:, n:].contiguous(), acontext, cmask, pa),
            post(block.visual_expert, video, mixed[:, :n].contiguous(), vcontext, cmask, pv))


def run_joint_blocks(model, ax, vx, ac, vc, amod, vmod, afreq, vfreq, mask, cmask, history=None):
    """Run the MoT blocks; ``history`` = (action time embedding, raw video time, obs, prefix tokens).

    With a dynamic history reader, post-block snapshots of the configured source
    layers are kept for this forward only. At each injection layer the reader
    reads those snapshots and writes gated residuals; the clean video prefix is
    restored unchanged.
    """
    reader = getattr(model, "dynamic_history_reader", None) if history is not None else None
    if reader is not None:
        action_time, video_time, obs, prefix = history
        direction = reader.direction
        sources, action_sources = {}, {}
    checkpointed = model.training and model.gradient_checkpointing
    for layer, block in enumerate(model.blocks):
        args = (ax, vx, ac, vc, amod, vmod, afreq, vfreq, mask, cmask)
        if checkpointed:
            ax, vx = checkpoint(block_forward, block, *args, use_reentrant=False)
        else:
            ax, vx = block_forward(block, *args)
        if reader is None:
            continue
        video_snapshot, action_snapshot = vx, ax
        if layer in reader.source_layers:
            sources[layer] = action_snapshot if direction == "video_reads_action" else video_snapshot
            if direction == "both":
                action_sources[layer] = action_snapshot
        if layer not in reader.source_map:
            continue
        ids = reader.source_map[layer]
        selected = tuple(sources[j] for j in ids)
        if direction == "both":
            inputs = (video_snapshot[:, prefix:], action_snapshot, action_time, video_time, obs,
                      *selected, *(action_sources[j] for j in ids))
        elif direction == "action_reads_video":
            inputs = (action_snapshot, action_time, video_time, obs, *selected)
        else:
            inputs = (video_snapshot[:, prefix:], action_time, video_time, obs, *selected)
        call = partial(reader, stage=layer)
        if checkpointed and reader.checkpoint_reader:
            updated = checkpoint(call, *inputs, use_reentrant=False)
        else:
            updated = call(*inputs)
        if direction == "action_reads_video":
            ax = updated
        elif direction == "both":
            vx = torch.cat((video_snapshot[:, :prefix], updated[0]), dim=1)
            ax = updated[1]
        else:
            vx = torch.cat((video_snapshot[:, :prefix], updated), dim=1)
    return ax, vx


def configure_joint_compile(model, config):
    """Compile the joint block loop, keeping conditioning and heads eager."""
    model._compiled_joint_loop = None
    if not config.get("enabled", False):
        return
    options = config.get("self_attn", {})
    if not options.get("enabled", True):
        return

    def loop(*args):
        return run_joint_blocks(model, *args)

    model._compiled_joint_loop = torch.compile(
        loop, mode=options.get("torch_mode", "reduce-overhead"),
        dynamic=options.get("dynamic", False),
    )


def forward_joint(model, ref_latents, noisy_latents, timestep=None, encoder_hidden_states=None,
                  state=None, action=None, embodiment_id=None, return_dict=False,
                  visual_timestep=None, action_timestep=None, context_mask=None, **kwargs):
    if kwargs:
        raise ValueError("Unsupported forward options: " + str(sorted(kwargs)))
    if timestep is not None:
        raise ValueError("Use separate visual_timestep/action_timestep, not old GWP token timesteps")
    if visual_timestep is None or action_timestep is None or state is None or action is None:
        raise ValueError("Both modality timesteps and state/action are required")
    if state.ndim != 3 or state.shape[1] != 1:
        raise ValueError("State must be [B,1,D]")
    if ref_latents.ndim != 5 or ref_latents.shape[2] < 1:
        raise ValueError("Expected a nonempty clean latent prefix [B,C,T,H,W]")
    if noisy_latents.ndim != 5 or any(
        ref_latents.shape[d] != noisy_latents.shape[d] for d in (0, 1, 3, 4)
    ):
        raise ValueError("Clean and future latents must share batch, channels and spatial dimensions")
    context = encoder_hidden_states
    if context_mask is None:
        context_mask = context.abs().sum(-1).ne(0)
    if context_mask.shape != context.shape[:2] or context_mask.dtype != torch.bool:
        raise ValueError("context_mask must be boolean [B,text_tokens]")
    context = torch.cat((context, model.state_encoder(state)), 1)
    cmask = torch.cat((context_mask, torch.ones(state.shape[:2], device=state.device, dtype=torch.bool)), 1)
    video = torch.cat((ref_latents, noisy_latents), 2)
    pt, ph, pw = model.config.patch_size
    if any(n % p for n, p in zip(video.shape[-3:], (pt, ph, pw))) or pt != 1:
        raise ValueError("Video dimensions must be divisible by TI2V patch size")
    grid = (video.shape[2], video.shape[3] // ph, video.shape[4] // pw)
    # All observed history latents are clean conditioning tokens. Their
    # timestep stays zero and they cannot attend to generated video/actions.
    prefix = ref_latents.shape[2] * grid[1] * grid[2]
    vx = model.patch_embedding(video).flatten(2).transpose(1, 2).contiguous()
    views = view_tokens(model, grid, vx.device)
    if views is not None:
        # Sequences packing: a learned camera embedding separates cameras whose RoPE coordinates overlap.
        per_frame = model.view_embedding.to(dtype=vx.dtype)[views[0].reshape(-1).clamp(min=0).to(vx.device)]
        vx = vx + per_frame.unsqueeze(0).expand(grid[0], -1, -1).reshape(1, -1, per_frame.shape[-1])
    ax = encode_actions(model, action)
    vt = visual_timestep.to(video.dtype).reshape(-1, 1).expand(-1, vx.shape[1]).clone()
    vt[:, :prefix] = 0
    at = action_timestep.to(action.dtype).reshape(-1)
    vembed, vmod, vc = conditioner(model.condition_embedder, vt, context, model.config.freq_dim)
    aembed, amod, ac = conditioner(model.action_condition_embedder, at, context, model.config.freq_dim)
    head_dim = model.config.attention_head_dim
    afreq = frequencies(action.shape[1], head_dim, ax.device)
    if model.action_groups:
        afreq = afreq.repeat_interleave(len(model.action_groups), dim=0)  # Groups share each time step.
    if views is None:
        vfreq = video_frequencies(grid, head_dim, vx.device)
    else:
        vfreq = sequence_frequencies(grid, views[1], views[2], head_dim, vx.device)
    kept = views[3] if views is not None else None
    if kept is not None:
        # Black layout padding belongs to no camera and is dropped from the DiT sequence.
        vx, vfreq = vx.index_select(1, kept), vfreq.index_select(0, kept)
        vmod, vembed = vmod.index_select(1, kept), vembed.index_select(1, kept)
        prefix = ref_latents.shape[2] * (kept.numel() // grid[0])
    mask = visibility(ax.shape[1], vx.shape[1], prefix, model.attention_mask_mode, vx.device)
    history = None
    if getattr(model, "dynamic_history_reader", None) is not None:
        tokens_per_frame = vx.shape[1] // grid[0]
        history = (aembed, visual_timestep, vx[:, :tokens_per_frame].mean(dim=1), prefix)
    loop = getattr(model, "_compiled_joint_loop", None) if not model.training else None
    args = (ax, vx, ac, vc, amod, vmod, afreq, vfreq, mask, cmask, history)
    ax, vx = loop(*args) if loop is not None else run_joint_blocks(model, *args)
    shift, scale = (model.scale_shift_table.to(vembed.dtype)[None] + vembed[:, :, None]).chunk(2, 2)
    vox = model.proj_out(model.norm_out(vx) * (1 + scale.squeeze(2)) + shift.squeeze(2))
    b, f, h, w = video.shape[0], *grid
    if kept is not None:
        vox = vox.new_zeros(b, f * h * w, vox.shape[-1]).index_copy(1, kept, vox)
    vox = vox.reshape(b, f, h, w, pt, ph, pw, model.config.out_channels)
    vox = vox.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(b, model.config.out_channels, f*pt, h*ph, w*pw)
    aout = decode_actions(model, ax)
    if return_dict:
        return {"video": vox, "action": aout}
    return vox, aout
