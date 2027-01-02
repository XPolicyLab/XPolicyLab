"""Triton kernels for video patches, channel normalization and resampling."""

import torch
import triton as tr
import triton.language as tl
from torch import Tensor
from triton.language.extra.cuda import libdevice


@tr.jit
def _normalize_pixels(
    SOURCE, DESTINATION, POSITIONS: tl.constexpr, ELEMENTS: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    channel = offsets // POSITIONS
    spatial = offsets % POSITIONS
    source_offsets = spatial * 3 + channel
    pixels = tl.load(SOURCE + source_offsets, offsets < ELEMENTS, other=0).to(tl.float32)
    # Torch scalar true-division uses reciprocal multiplication for FP32.
    normalized = pixels * (1.0 / 127.5) - 1.0
    tl.store(DESTINATION + offsets, normalized, offsets < ELEMENTS)


def normalize_pixels(pixels: Tensor) -> Tensor:
    """Convert contiguous uint8 THWC frames to FP32 NCTHW values in [-1, 1]."""
    frames, height, width, _ = pixels.shape
    output = torch.empty((1, 3, frames, height, width), device=pixels.device, dtype=torch.float32)
    _normalize_pixels[(tr.cdiv(output.numel(), 1024),)](
        pixels, output, frames * height * width, output.numel(), 1024, enable_fp_fusion=False
    )
    return output


@tr.jit
def _pad_channels(
    X,
    Y,
    ELEMENTS: tl.constexpr,
    CHANNELS: tl.constexpr,
    PADDED_CHANNELS: tl.constexpr,
    FRAMES: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    STRIDE_BATCH: tl.constexpr,
    STRIDE_CHANNEL: tl.constexpr,
    STRIDE_FRAME: tl.constexpr,
    STRIDE_HEIGHT: tl.constexpr,
    STRIDE_WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    width = offset % WIDTH
    height = offset // WIDTH % HEIGHT
    frame = offset // (WIDTH * HEIGHT) % FRAMES
    channel = offset // (WIDTH * HEIGHT * FRAMES) % PADDED_CHANNELS
    batch = offset // (WIDTH * HEIGHT * FRAMES * PADDED_CHANNELS)
    source = (
        batch * STRIDE_BATCH
        + channel * STRIDE_CHANNEL
        + frame * STRIDE_FRAME
        + height * STRIDE_HEIGHT
        + width * STRIDE_WIDTH
    )
    values = tl.load(X + source, (offset < ELEMENTS) & (channel < CHANNELS), other=0.0)
    tl.store(Y + offset, values, offset < ELEMENTS)


def pad_channels(x: Tensor) -> Tensor:
    """Pad the 12 patch channels to 16 before the first cuDNN convolution."""
    # The causal prefix has two zero frames. The anchor uses FP32 convolution.
    dtype = torch.float32 if x.size(2) == 3 else torch.float16
    output = x.new_empty((x.size(0), 16, *x.shape[2:]), dtype=dtype)
    _pad_channels[(tr.cdiv(output.numel(), 1024),)](
        x, output, output.numel(), x.size(1), 16, *x.shape[2:], *x.stride(), 1024, num_warps=4
    )
    return output


@tr.jit
def _affine_store(
    VALUE,
    INV,
    GAMMA,
    Y,
    CHANNEL,
    POSITION,
    BATCH,
    C: tl.constexpr,
    N: tl.constexpr,
    SILU: tl.constexpr,
):
    gamma = tl.load(GAMMA + CHANNEL)
    result = ((VALUE * INV[None, :]) * (C**0.5)) * gamma[:, None]
    if SILU:
        result = result / (1.0 + tl.exp(-result))
    tl.store(Y + (BATCH * C + CHANNEL[:, None]) * N + POSITION[None, :], result, POSITION[None, :] < N)


@tr.jit
def _five_way_norm(
    X,
    GAMMA,
    Y,
    C: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    SB: tl.constexpr,
    SC: tl.constexpr,
    ST: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    SILU: tl.constexpr,
    GROUP_C: tl.constexpr,
    POSITIONS: tl.constexpr,
):
    batch = tl.program_id(1)
    position_block = tl.program_id(0)
    channels = tl.arange(0, GROUP_C)
    positions = position_block * POSITIONS + tl.arange(0, POSITIONS)
    spatial = T * H * W
    base = batch * SB + (positions // (H * W)) * ST + (positions // W % H) * SH + (positions % W) * SW
    mask = positions[None, :] < spatial
    offsets = base[None, :] + channels[:, None] * SC
    v0 = tl.load(X + offsets, mask, other=0).to(tl.float32)
    v1 = tl.load(X + offsets + GROUP_C * SC, mask, other=0).to(tl.float32)
    v2 = tl.load(X + offsets + 2 * GROUP_C * SC, mask, other=0).to(tl.float32)
    v3 = tl.load(X + offsets + 3 * GROUP_C * SC, mask, other=0).to(tl.float32)
    v4 = tl.load(X + offsets + 4 * GROUP_C * SC, mask, other=0).to(tl.float32)
    # Sum across the five groups in this order before the parallel reduction within a group.
    squares = (((v0 * v0 + v1 * v1) + v2 * v2) + v3 * v3) + v4 * v4
    denominator = tl.maximum(libdevice.sqrt_rn(tl.sum(squares, axis=0)), 1e-12)
    inverse = tl.div_rn(1.0, denominator)
    _affine_store(v0, inverse, GAMMA, Y, channels, positions, batch, C, spatial, SILU)
    _affine_store(v1, inverse, GAMMA, Y, channels + GROUP_C, positions, batch, C, spatial, SILU)
    _affine_store(v2, inverse, GAMMA, Y, channels + 2 * GROUP_C, positions, batch, C, spatial, SILU)
    _affine_store(v3, inverse, GAMMA, Y, channels + 3 * GROUP_C, positions, batch, C, spatial, SILU)
    _affine_store(v4, inverse, GAMMA, Y, channels + 4 * GROUP_C, positions, batch, C, spatial, SILU)


def channel_norm(x: Tensor, gamma: Tensor, *, silu: bool = True) -> Tensor:
    """Keep normalized attention features in FP32 and round SiLU outputs to FP16 for Winograd."""
    b, c, h, w = x.size(0), x.size(1), *x.shape[-2:]
    # Channel loads have no mask. Each of the five groups must fill a power-of-two block.
    if c not in (160, 320, 640) or gamma.numel() != c:
        raise ValueError("Unexpected VAE channel count")
    t = x.size(2) if x.ndim == 5 else 1
    strides = x.stride() if x.ndim == 5 else (*x.stride()[:2], 0, *x.stride()[2:])
    block = 64 if c <= 320 else (32 if silu else 16)
    output = x.new_empty(x.shape, dtype=torch.float16 if silu else torch.float32)
    _five_way_norm[(tr.cdiv(t * h * w, block), b)](
        x,
        gamma,
        output,
        c,
        t,
        h,
        w,
        *strides,
        silu,
        c // 5,
        block,
        num_warps=4 if c == 160 else 8,
        enable_fp_fusion=False,
    )
    return output


@tr.jit
def _channel_bias_inplace(
    OUTPUT,
    BIAS,
    CHANNELS: tl.constexpr,
    POSITIONS: tl.constexpr,
    BLOCK_ELEMENTS: tl.constexpr,
):
    batch_channel = tl.program_id(0)
    positions = tl.program_id(1) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    offsets = batch_channel.to(tl.int64) * POSITIONS + positions
    mask = positions < POSITIONS
    values = tl.load(OUTPUT + offsets, mask, other=0.0)
    bias = tl.load(BIAS + batch_channel % CHANNELS)
    tl.store(OUTPUT + offsets, values + bias, mask)


@tr.jit
def _channel_last_bias_inplace(
    OUTPUT, BIAS, CHANNELS: tl.constexpr, ELEMENTS: tl.constexpr, BLOCK_ELEMENTS: tl.constexpr
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_ELEMENTS + tl.arange(0, BLOCK_ELEMENTS)
    mask = offsets < ELEMENTS
    values = tl.load(OUTPUT + offsets, mask, other=0.0)
    bias = tl.load(BIAS + offsets % CHANNELS, mask, other=0.0)
    tl.store(OUTPUT + offsets, values + bias, mask)


def add_bias(x: Tensor, bias: Tensor) -> Tensor:
    """Add the bias to a fresh convolution output in a separate FP32 operation."""
    b, c = x.shape[:2]
    if bias.numel() != c or not bias.is_contiguous():
        raise ValueError("Expected one contiguous VAE bias per output channel")
    positions = x.numel() // (b * c)
    if x.is_contiguous():
        _channel_bias_inplace[(b * c, tr.cdiv(positions, 4096))](
            x, bias, c, positions, 4096, num_warps=4, enable_fp_fusion=False
        )
    elif x.is_contiguous(memory_format=torch.channels_last if x.ndim == 4 else torch.channels_last_3d):
        _channel_last_bias_inplace[(tr.cdiv(x.numel(), 4096),)](
            x, bias, c, x.numel(), 4096, num_warps=4, enable_fp_fusion=False
        )
    else:
        raise ValueError("Expected contiguous or channels-last convolution output")
    return x


@tr.jit
def _frame_pad_channels(
    X,
    Y,
    CHANNELS: tl.constexpr,
    FRAMES: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    S_BATCH: tl.constexpr,
    S_CHANNEL: tl.constexpr,
    S_FRAME: tl.constexpr,
    S_HEIGHT: tl.constexpr,
    S_WIDTH: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    spatial = (tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
    channel = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    frame_batch = tl.program_id(2).to(tl.int64)
    height = spatial // (WIDTH + 1)
    width = spatial % (WIDTH + 1)
    source = (
        frame_batch // FRAMES * S_BATCH
        + frame_batch % FRAMES * S_FRAME
        + channel[None, :] * S_CHANNEL
        + height[:, None] * S_HEIGHT
        + width[:, None] * S_WIDTH
    )
    value = tl.load(
        X + source,
        (height[:, None] < HEIGHT) & (width[:, None] < WIDTH) & (channel[None, :] < CHANNELS),
        other=0.0,
    )
    destination = (frame_batch * ((HEIGHT + 1) * (WIDTH + 1)) + spatial[:, None]) * CHANNELS + channel[
        None, :
    ]
    tl.store(
        Y + destination,
        value,
        (spatial[:, None] < (HEIGHT + 1) * (WIDTH + 1)) & (channel[None, :] < CHANNELS),
    )


def pad_frames(x: Tensor) -> Tensor:
    """Fuse NCTHW to NHWC layout conversion with bottom/right zero padding."""
    b, c, t, h, w = x.shape
    result = torch.empty(
        (b * t, c, h + 1, w + 1), device=x.device, dtype=x.dtype, memory_format=torch.channels_last
    )
    grid = (tr.cdiv((h + 1) * (w + 1), 128), tr.cdiv(c, 16), b * t)
    _frame_pad_channels[grid](x, result, c, t, h, w, *x.stride(), 128, 16, num_warps=4)
    return result


@tr.jit
def _average_channels_last_residual(
    X,
    R,
    Y,
    CHANNELS: tl.constexpr,
    FRAMES: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
    XB: tl.constexpr,
    XC: tl.constexpr,
    XT: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    RB: tl.constexpr,
    RC: tl.constexpr,
    RT: tl.constexpr,
    RH: tl.constexpr,
    RW: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    p = (tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)).to(tl.int64)
    c = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    bt = tl.program_id(2).to(tl.int64)
    group = tl.arange(0, 4)
    b = bt // FRAMES
    t = bt % FRAMES
    h, w = p // WIDTH, p % WIDTH
    offset = (
        b * XB
        + c[None, :, None] * XC
        + t * XT
        + (h[None, None, :] * 2 + group[:, None, None] // 2) * XH
        + (w[None, None, :] * 2 + group[:, None, None] % 2) * XW
    )
    valid = (p[None, :] < HEIGHT * WIDTH) & (c[:, None] < CHANNELS)
    values = tl.load(X + offset, valid[None, :, :], other=0.0).to(tl.float32)
    average = tl.div_rn(tl.sum(values, axis=0), 4.0)
    residual = tl.load(
        R + b * RB + c[:, None] * RC + t * RT + h[None, :] * RH + w[None, :] * RW, valid, other=0.0
    )
    result = residual + average
    output = ((b * CHANNELS + c[:, None]) * FRAMES + t) * (HEIGHT * WIDTH) + p[None, :]
    tl.store(Y + output, result, valid)


@tr.jit
def _avg_downsample(
    X,
    RESIDUAL,
    Y,
    ELEMENTS: tl.constexpr,
    CHANNELS_OUT: tl.constexpr,
    FRAMES_IN: tl.constexpr,
    FRAMES_OUT: tl.constexpr,
    HEIGHT_OUT: tl.constexpr,
    WIDTH_OUT: tl.constexpr,
    FACTOR_T: tl.constexpr,
    FACTOR_S: tl.constexpr,
    PAD_T: tl.constexpr,
    GROUP: tl.constexpr,
    X_BATCH: tl.constexpr,
    X_CHANNEL: tl.constexpr,
    X_FRAME: tl.constexpr,
    X_HEIGHT: tl.constexpr,
    X_WIDTH: tl.constexpr,
    R_BATCH: tl.constexpr,
    R_CHANNEL: tl.constexpr,
    R_FRAME: tl.constexpr,
    R_HEIGHT: tl.constexpr,
    R_WIDTH: tl.constexpr,
    BLOCK_GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    position = program * BLOCK + tl.arange(0, BLOCK)
    width = position % WIDTH_OUT
    height = position // WIDTH_OUT % HEIGHT_OUT
    frame = position // (WIDTH_OUT * HEIGHT_OUT) % FRAMES_OUT
    channel = position // (WIDTH_OUT * HEIGHT_OUT * FRAMES_OUT) % CHANNELS_OUT
    batch = position // (WIDTH_OUT * HEIGHT_OUT * FRAMES_OUT * CHANNELS_OUT)
    group = tl.arange(0, BLOCK_GROUP)
    packed_channel = channel[None, :] * GROUP + group[:, None]
    factor = FACTOR_T * FACTOR_S * FACTOR_S
    input_channel = packed_channel // factor
    packed_remainder = packed_channel % factor
    # Left-pad time so the first frame stays aligned across temporal downsampling stages.
    input_frame = frame[None, :] * FACTOR_T + packed_remainder // (FACTOR_S * FACTOR_S) - PAD_T
    input_height = height[None, :] * FACTOR_S + packed_remainder // FACTOR_S % FACTOR_S
    input_width = width[None, :] * FACTOR_S + packed_remainder % FACTOR_S
    offset = (
        batch[None, :] * X_BATCH
        + input_channel * X_CHANNEL
        + input_frame * X_FRAME
        + input_height * X_HEIGHT
        + input_width * X_WIDTH
    )
    valid = (position[None, :] < ELEMENTS) & (group[:, None] < GROUP)
    valid = valid & (input_frame >= 0) & (input_frame < FRAMES_IN)
    value = tl.load(X + offset, valid, other=0.0).to(tl.float32)
    output = tl.div_rn(tl.sum(value, axis=0), GROUP)
    residual_offset = (
        batch * R_BATCH + channel * R_CHANNEL + frame * R_FRAME + height * R_HEIGHT + width * R_WIDTH
    )
    output = tl.load(RESIDUAL + residual_offset, position < ELEMENTS, other=0.0) + output
    tl.store(Y + position, output, position < ELEMENTS)


def downsample(x: Tensor, residual: Tensor, ft: int, fs: int) -> Tensor:
    """Pool the spatial/temporal patches and add the downsampled residual branch."""
    b, c, t, h, w = residual.shape
    group, remainder = divmod(x.size(1) * ft * fs * fs, c)
    if remainder or x.size(0) != b or tr.cdiv(x.size(2), ft) != t or x.shape[3:] != (fs * h, fs * w):
        raise ValueError(f"Invalid VAE downsample shapes {x.shape} and {residual.shape}")
    # Keep spatial pyramid outputs in the input precision. The last block
    # returns FP32 features for attention even when its input is FP16.
    out = x.new_empty(residual.shape, dtype=x.dtype if fs == 2 else residual.dtype)
    if (ft, fs) == (1, 2) and c == x.size(1) and residual.stride(1) == 1:
        grid = (tr.cdiv(h * w, 128), tr.cdiv(c, 8), b * t)
        _average_channels_last_residual[grid](
            x,
            residual,
            out,
            c,
            t,
            h,
            w,
            *x.stride(),
            *residual.stride(),
            128,
            8,
            num_warps=4,
            enable_fp_fusion=False,
        )
    else:
        _avg_downsample[(tr.cdiv(out.numel(), 256),)](
            x,
            residual,
            out,
            out.numel(),
            c,
            x.size(2),
            t,
            h,
            w,
            ft,
            fs,
            (-x.size(2)) % ft,
            group,
            *x.stride(),
            *residual.stride(),
            tr.next_power_of_2(group),
            256,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out
