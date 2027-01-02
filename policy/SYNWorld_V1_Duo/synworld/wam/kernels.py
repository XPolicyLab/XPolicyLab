"""WAM normalization, residual and attention kernels for one episode."""

from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _adaln(
    X,
    SCALE,
    SHIFT,
    SCALE_BIAS,
    SHIFT_BIAS,
    IDS,
    Y,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    offsets = row * WIDTH + cols
    raw = tl.load(X + offsets, mask, 0)
    x = raw.to(tl.float32)
    mean = tl.sum(x, 0) / WIDTH
    centered = tl.where(mask, x - mean, 0.0)
    rstd = tl.rsqrt(tl.sum(centered * centered, 0) / WIDTH + EPS)
    # Round to the residual dtype before applying the FP32 scale and shift.
    normalized = (centered * rstd).to(raw.dtype).to(tl.float32)
    group = tl.load(IDS + row) if IDS is not None else row
    scale = tl.load(SCALE + group * STRIDE + cols, mask, 0)
    scale += tl.load(SCALE_BIAS + cols, mask, 0)
    shift = tl.load(SHIFT + group * STRIDE + cols, mask, 0)
    shift += tl.load(SHIFT_BIAS + cols, mask, 0)
    tl.store(Y + offsets, normalized * (1.0 + scale) + shift, mask)


@triton.jit
def _gate(
    X,
    BRANCH,
    GATE,
    BIAS,
    IDS,
    Y,
    WIDTH: tl.constexpr,
    STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    offsets = row * WIDTH + cols
    x = tl.load(X + offsets, mask, 0).to(tl.float32)
    branch = tl.load(BRANCH + offsets, mask, 0).to(tl.float32)
    group = tl.load(IDS + row) if IDS is not None else row
    gate = tl.load(GATE + group * STRIDE + cols, mask, 0)
    gate += tl.load(BIAS + cols, mask, 0)
    tl.store(Y + offsets, x + branch * gate, mask)


# The six modulation factors can be stored per token or per unique timestep.
# For video, optional row IDs index a small table shared by all patches at the
# same timestep, avoiding a full [tokens, 6, hidden] allocation.
type Modulation = tuple[Tensor, Tensor | None]


def adaln(x: Tensor, factors: Modulation, bias: Tensor, offset: int, eps: float) -> Tensor:
    """Normalize [tokens, hidden] rows and apply the shift and scale at the given offset."""
    values, ids = factors
    shift, scale = values[:, offset], values[:, offset + 1]
    shift_bias, scale_bias = bias[0, offset], bias[0, offset + 1]
    if not x.is_cuda:
        norm = torch.nn.functional.layer_norm(x.float(), (x.shape[1],), eps=eps)
        return norm.to(x.dtype).float() * (1 + (scale + scale_bias)) + (shift + shift_bias)
    rows, width = x.shape
    out = x.new_empty(x.shape, dtype=torch.float32)
    _adaln[(rows,)](
        x.contiguous(),
        scale,
        shift,
        scale_bias,
        shift_bias,
        ids,
        out,
        width,
        scale.stride(0),
        eps,
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return out


def gated_residual(x: Tensor, branch: Tensor, factors: Modulation, bias: Tensor, index: int) -> Tensor:
    """Add the branch to the residual using the specified per-channel gate."""
    values, ids = factors
    gate = values[:, index]
    if not x.is_cuda:
        return x + branch * (gate + bias[0, index])
    rows, width = x.shape
    out = x.new_empty(x.shape, dtype=torch.float32)
    _gate[(rows,)](
        x.contiguous(),
        branch.contiguous(),
        gate,
        bias[0, index],
        ids,
        out,
        width,
        gate.stride(0),
        triton.next_power_of_2(width),
        enable_fp_fusion=False,
    )
    return out


@triton.jit
def _rms_rope(
    X,
    WEIGHT,
    ROT,
    Y,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    HEAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    x = tl.load(X + row * WIDTH + cols, mask, other=0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / WIDTH + EPS)
    y = (x * inv).to(X.dtype.element_ty).to(tl.float32)
    y *= tl.load(WEIGHT + cols, mask, other=0)
    if HEAD:
        # Each head reuses the token's complex phases for adjacent feature pairs.
        real, imag = tl.split(tl.reshape(y, (BLOCK // 2, 2)))
        pairs = tl.arange(0, BLOCK // 2)
        offsets = row * HEAD + (pairs % (HEAD // 2)) * 2
        cosine = tl.load(ROT + offsets, pairs < WIDTH // 2, other=0)
        sine = tl.load(ROT + offsets + 1, pairs < WIDTH // 2, other=0)
        # Preserve the FP64 complex product and FP32 rounding before the BF16 store.
        r = real.to(tl.float64) * cosine - imag.to(tl.float64) * sine
        i = imag.to(tl.float64) * cosine + real.to(tl.float64) * sine
        y = tl.reshape(tl.join(r, i), (BLOCK,)).to(tl.float32)
    tl.store(Y + row * WIDTH + cols, y, mask)


def rms_rope(x: Tensor, weight: Tensor, eps: float, rotations: Tensor | None) -> Tensor:
    """Fuse RMS normalization and optional per-head RoPE on [tokens, width] projections."""
    rows, width = x.shape
    out = x.new_empty(x.shape)
    rotation = None if rotations is None else torch.view_as_real(rotations.contiguous())
    head = 0 if rotation is None else 2 * rotation.shape[1]
    _rms_rope[(rows,)](
        x.contiguous(),
        weight,
        rotation,
        out,
        width,
        eps,
        head,
        triton.next_power_of_2(width),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@lru_cache(maxsize=32)
def _boundaries(length: int, device: torch.device) -> Tensor:
    return torch.tensor([0, length], device=device, dtype=torch.int32)


def attention(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    """Attend over one unmasked sequence and flatten heads to [queries, hidden].

    FlashAttention uses packed [tokens, heads, head_dim] inputs. The PyTorch
    fallback expects [batch, heads, tokens, head_dim].
    """
    if query.is_cuda and torch.cuda.get_device_capability(query.device)[0] in (9, 10, 11, 12):
        from flash_attn.cute import flash_attn_varlen_func

        out, _ = flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=_boundaries(len(query), query.device),
            cu_seqlens_k=_boundaries(len(key), key.device),
            max_seqlen_q=len(query),
            max_seqlen_k=len(key),
            return_lse=True,
        )
        return out.flatten(1)
    q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (query, key, value))
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)[0].transpose(0, 1).flatten(1)
