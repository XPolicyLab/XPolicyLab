"""Run the causal video encoder as one CUDA graph per distinct window length."""

from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor

from .kernels import (
    add_bias,
    channel_norm,
    downsample,
    normalize_pixels,
    pad_channels,
    pad_frames,
)
from .native import load_winograd


@contextmanager
def _capture_precision():
    """Limit the VAE convolution and reduction settings to graph construction."""
    matmul = torch.backends.cuda.matmul
    precision = torch.get_float32_matmul_precision()
    fp16 = (
        matmul.allow_fp16_reduced_precision_reduction,
        matmul.allow_fp16_reduced_precision_reduction_split_k,
    )
    bf16 = (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )
    benchmark = torch.backends.cudnn.benchmark
    limit = torch.backends.cudnn.benchmark_limit
    tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        # Keep the first valid cuDNN plan. Timing several plans can change the FP32 reduction order.
        torch.backends.cudnn.benchmark_limit = 1
        matmul.allow_tf32 = False
        matmul.allow_fp16_reduced_precision_reduction = False
        matmul.allow_bf16_reduced_precision_reduction = False
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.backends.cudnn.benchmark = benchmark
        torch.backends.cudnn.benchmark_limit = limit
        torch.set_float32_matmul_precision(precision)
        matmul.allow_fp16_reduced_precision_reduction = fp16
        matmul.allow_bf16_reduced_precision_reduction = bf16


class CausalVideoEncoder:
    """Encode one RGB window at a time with a fresh temporal context for each window."""

    @torch.no_grad()
    def __init__(self, path: Path, device: torch.device, lengths: list[int]) -> None:
        self.params = {}
        self.graphs = {}
        self.ring_weights = {}
        self.half_weights = {}
        load_winograd(device)
        with torch.cuda.device(device), _capture_precision():
            with safe_open(path, framework="pt", device="cpu") as weights:
                for key in weights.offset_keys():
                    if key.startswith(("encoder.", "quant_conv.")):
                        self._load(key.removeprefix("encoder."), weights.get_tensor(key).to(device))

            stream = torch.cuda.Stream(device=device)
            caller = torch.cuda.current_stream(device)
            stream.wait_stream(caller)
            with torch.cuda.stream(stream), torch.inference_mode():
                # Warm up each shape on the capture stream so kernel compilation finishes before capture.
                for length in dict.fromkeys(lengths):
                    pixels = torch.zeros((length, 512, 448, 3), device=device, dtype=torch.uint8)
                    for _ in range(3):
                        self._encode(pixels)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        result = self._encode(pixels)
                    self.graphs[length] = graph, pixels, result
            caller.wait_stream(stream)

    def _load(self, key: str, tensor: Tensor) -> None:
        """Pack each convolution's weights once in the layout used by its inference kernel."""
        if tensor.dtype != torch.float32:
            raise ValueError(f"Expected FP32 VAE weights, got {tensor.dtype} for {key}")
        if key == "conv_in.weight":
            # Match the four zero channels added to the 12 RGB patch features.
            tensor = F.pad(tensor, (0, 0, 0, 0, 0, 0, 0, 4))
        elif key.endswith("resample.1.weight"):
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        elif key.endswith("time_conv.weight"):
            tensor = tensor.contiguous(memory_format=torch.channels_last_3d)
        elif tensor.ndim == 5 and tensor.shape[2:] == (3, 3, 3):
            out_channels, channels = tensor.shape[:2]
            tensor = torch.ops.synworld_vae.weight(tensor.contiguous())
            if channels == out_channels:
                self.ring_weights[key] = torch.ops.synworld_vae.rotate(tensor, channels)
        if key.endswith(("conv_in.weight", "conv_shortcut.weight", "resample.1.weight", "time_conv.weight")):
            self.half_weights[key] = tensor.half()
        self.params[key] = tensor

    def _conv(self, name: str, x: Tensor, *, promote: bool = False, **options) -> Tensor:
        """Round the convolution before adding its FP32 bias."""
        conv = F.conv2d if x.ndim == 4 else F.conv3d
        weights = self.half_weights if x.dtype == torch.float16 else self.params
        y = conv(x, weights[name + ".weight"], **options)
        return add_bias(y.float() if promote else y, self.params[name + ".bias"])

    def _causal(
        self, name: str, x: Tensor, residual: Tensor | None = None, *, half_output: bool = False
    ) -> Tensor:
        """Use the temporal ring for multi-frame convolutions with equal channel counts."""
        key = name + ".weight"
        ring = x.size(2) > 1 and key in self.ring_weights
        weights = self.ring_weights[key] if ring else self.params[key]
        tile = 512
        if ring:
            tile = 256 if x.size(1) == 640 else 1024
        elif key in self.ring_weights:
            tile = 256 if x.size(1) == 320 else 1024
        return torch.ops.synworld_vae.convolution(
            x.contiguous(), weights, self.params[name + ".bias"], tile, residual, ring and half_output
        )

    def _resnet(self, name: str, x: Tensor, *, half_output: bool = False) -> Tensor:
        """Fuse the skip connection into the second causal convolution."""
        shortcut = name + ".conv_shortcut"
        residual = self._conv(shortcut, x) if shortcut + ".weight" in self.params else x
        x = channel_norm(x, self.params[name + ".norm1.gamma"])
        x = self._causal(name + ".conv1", x, half_output=True)
        x = channel_norm(x, self.params[name + ".norm2.gamma"])
        return self._causal(name + ".conv2", x, residual.contiguous(), half_output=half_output)

    def _attention(self, x: Tensor) -> Tensor:
        """Run spatial self-attention independently for each encoded frame."""
        name = "mid_block.attentions.0."
        b, c, t, h, w = x.shape
        features = x.transpose(1, 2).reshape(b * t, c, h, w)
        features = channel_norm(features, self.params[name + "norm.gamma"], silu=False)
        qkv = (
            self._conv(name + "to_qkv", features).reshape(b * t, 1, 3 * c, h * w).transpose(2, 3).contiguous()
        )
        result = F.scaled_dot_product_attention(*qkv.chunk(3, dim=-1))
        value = self._conv(name + "proj", result.squeeze(1).transpose(1, 2).reshape(b * t, c, h, w))
        return value.reshape(b, t, c, h, w).transpose(1, 2) + x

    def _down_block(self, index: int, x: Tensor) -> Tensor:
        """Reduce spatial resolution first, preserving the leading frame across temporal strides."""
        name = f"down_blocks.{index}."
        shortcut = x
        x = self._resnet(name + "resnets.0", x, half_output=True)
        x = self._resnet(name + "resnets.1", x, half_output=index < 3)
        if index == 3:
            return downsample(shortcut, x, 1, 1)

        b, _, t, _, _ = x.shape
        x = self._conv(name + "downsampler.resample.1", pad_frames(x), stride=2, promote=index == 0)
        x = x.view(b, t, *x.shape[1:]).transpose(1, 2)
        if index > 0 and t > 1:
            temporal = self._conv(name + "downsampler.time_conv", x, stride=(2, 1, 1))
            x = torch.cat((x[:, :, :1], temporal), dim=2)
        return downsample(shortcut, x, 1 if index == 0 else 2, 2)

    def _encode(self, pixels: Tensor) -> Tensor:
        """Build the graph for one window and return the posterior mean."""
        x = normalize_pixels(pixels)
        b, c, t, h, w = x.shape
        # Each 2x2 patch packs channels in (color, column, row) order.
        x = (
            x.view(b, c, t, h // 2, 2, w // 2, 2)
            .permute(0, 1, 6, 4, 2, 3, 5)
            .reshape(b, c * 4, t, h // 2, w // 2)
        )
        # Keep the entire window together. Splitting off the first frame would
        # change both the precision boundaries and the temporal reduction order.
        x = self._conv("conv_in", pad_channels(F.pad(x, (0, 0, 0, 0, 2, 0))), padding=(0, 1, 1))
        for index in range(4):
            x = self._down_block(index, x)
        x = self._resnet("mid_block.resnets.0", x)
        x = self._resnet("mid_block.resnets.1", self._attention(x))
        out = self._causal("conv_out", channel_norm(x, self.params["norm_out.gamma"]))
        posterior = F.conv3d(out, self.params["quant_conv.weight"], self.params["quant_conv.bias"])
        return posterior.chunk(2, dim=1)[0]

    @torch.inference_mode()
    def encode(self, pixels: Tensor) -> Tensor:
        """Replay the graph for this window and return its own [C, T, H, W] latent tensor."""
        graph, buffer, result = self.graphs[len(pixels)]
        buffer.copy_(pixels)
        graph.replay()
        # A subsequent window may reuse the same graph and overwrite its output.
        return result[0].clone()
