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
    """Encode one RGB window at a time with shared weights and window-local temporal state."""

    @torch.no_grad()
    def __init__(self, path: Path, device: torch.device, lengths: list[int]) -> None:
        self.params = {}
        self.graphs = {}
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
        elif tensor.ndim == 5 and tensor.shape[2:] == (3, 3, 3):
            out_channels, channels = tensor.shape[:2]
            tensor = torch.ops.synworld_vae.weight(tensor.contiguous())
            if channels == out_channels:
                tensor = torch.ops.synworld_vae.rotate(tensor, channels)
        self.params[key] = tensor

    def _conv(self, name: str, x: Tensor, **options) -> Tensor:
        """Add the bias after convolution to preserve FP32 rounding."""
        conv = F.conv2d if x.ndim == 4 else F.conv3d
        return add_bias(conv(x, self.params[name + ".weight"], **options), self.params[name + ".bias"])

    def _causal(self, name: str, x: Tensor, history: dict, residual: Tensor | None = None) -> Tensor:
        """Cache the first frame at this layer for the rest of the window."""
        x = x.contiguous()
        previous = history.get(name)
        if previous is None:
            history[name] = x
        if name == "conv_in":
            prefix = x if previous is None else torch.cat((previous, x), dim=2)
            prefix = F.pad(prefix, (0, 0, 0, 0, 2 if previous is None else 1, 0))
            return self._conv(name, pad_channels(prefix), padding=(0, 1, 1))

        # The temporal ring changes the K reduction order. Use the same packing
        # for all devices, choosing the route from the tensor geometry alone.
        weights = self.params[name + ".weight"]
        tile = 512
        if weights.ndim == 4:
            if x.size(2) == 1:
                weights = weights[0]
                tile = 256 if x.size(1) == 320 else 1024
            else:
                tile = 256 if x.size(1) == 640 else 1024
        return torch.ops.synworld_vae.convolution(
            x, previous, weights, self.params[name + ".bias"], tile, residual
        )

    def _resnet(self, name: str, x: Tensor, history: dict) -> Tensor:
        """Fuse the skip connection into the second causal convolution."""
        shortcut = name + ".conv_shortcut"
        residual = self._conv(shortcut, x) if shortcut + ".weight" in self.params else x
        x = channel_norm(x, self.params[name + ".norm1.gamma"])
        x = self._causal(name + ".conv1", x, history)
        x = channel_norm(x, self.params[name + ".norm2.gamma"])
        return self._causal(name + ".conv2", x, history, residual.contiguous())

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

    def _chunk(self, x: Tensor, history: dict) -> Tensor:
        """Encode the first frame or the remaining frames with the same layer caches."""
        x = self._causal("conv_in", x, history)
        for i in range(4):
            name = f"down_blocks.{i}."
            shortcut = x
            for j in range(2):
                x = self._resnet(name + f"resnets.{j}", x, history)
            if i < 3:
                b, _, t, _, _ = x.shape
                x = self._conv(name + "downsampler.resample.1", pad_frames(x), stride=2)
                x = x.view(b, t, *x.shape[1:]).transpose(1, 2)
                if i > 0:
                    # Preserve the first frame. Each temporal stride then consumes pairs of later frames.
                    if name in history:
                        x = self._conv(
                            name + "downsampler.time_conv",
                            torch.cat((history[name], x), dim=2),
                            stride=(2, 1, 1),
                        )
                    else:
                        history[name] = x.contiguous()
            x = downsample(shortcut, x, 2 if i in (1, 2) else 1, 2 if i < 3 else 1)

        x = self._resnet("mid_block.resnets.0", x, history)
        x = self._resnet("mid_block.resnets.1", self._attention(x), history)
        return self._causal("conv_out", channel_norm(x, self.params["norm_out.gamma"]), history)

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
        history = {}
        out = self._chunk(x[:, :, :1], history)
        if t > 1:
            out = torch.cat((out, self._chunk(x[:, :, 1:], history)), dim=2)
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
