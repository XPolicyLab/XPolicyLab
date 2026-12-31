from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any

_LOGGER = logging.getLogger(__name__)
_PATCH_MARKER = "_simple_x1_qwen3_vl_cuda_prod_patch"
_ORIGINAL_METHOD = "_simple_x1_original_get_image_features"
_EXPECTED_UPSTREAM_EXPRESSION = "image_grid_thw.prod(-1)"


@dataclass(frozen=True)
class CudaProdProbeResult:
    """Result of the one-element CUDA reduction compatibility probe."""

    needs_patch: bool
    reason: str
    capability: tuple[int, int] | None
    torch_version: str
    cuda_version: str | None
    error_summary: str | None = None


@dataclass(frozen=True)
class Qwen3VLCudaProdPatchResult:
    """Observable state returned by the patch installer."""

    active: bool
    changed: bool
    reason: str
    probe: CudaProdProbeResult | None


def _load_torch() -> Any:
    import torch

    return torch


def _runtime_versions(torch_module: Any) -> tuple[str, str | None]:
    torch_version = str(getattr(torch_module, "__version__", "unknown"))
    cuda_namespace = getattr(torch_module, "version", None)
    cuda_version = getattr(cuda_namespace, "cuda", None)
    return (torch_version, None if cuda_version is None else str(cuda_version))


def _error_summary(error: BaseException) -> str:
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return lines[-1] if lines else type(error).__name__


def _is_invalid_nvrtc_arch_error(error: BaseException) -> bool:
    message = str(error).casefold()
    return "nvrtc" in message and "gpu-architecture" in message and ("invalid value" in message)


def probe_qwen3_vl_cuda_prod(torch_module: Any | None = None) -> CudaProdProbeResult:
    """Test whether CUDA ``prod`` fails specifically at NVRTC arch selection.

    Unrelated CUDA failures are raised instead of being hidden by a model-level
    workaround.  The failed NVRTC compilation does not poison the CUDA context;
    the replacement uses ordinary elementwise multiplication kernels.
    """
    torch_module = _load_torch() if torch_module is None else torch_module
    torch_version, cuda_version = _runtime_versions(torch_module)
    if not torch_module.cuda.is_available():
        return CudaProdProbeResult(
            needs_patch=False,
            reason="cuda_unavailable",
            capability=None,
            torch_version=torch_version,
            cuda_version=cuda_version,
        )
    device_index = int(torch_module.cuda.current_device())
    capability = tuple(
        (int(value) for value in torch_module.cuda.get_device_capability(device_index))
    )
    try:
        grid = torch_module.tensor(
            [[1, 2, 3]], dtype=torch_module.long, device=torch_module.device("cuda", device_index)
        )
        product = grid.prod(dim=-1)
        torch_module.cuda.synchronize(device_index)
        if product.tolist() != [6]:
            raise RuntimeError(f"CUDA prod probe returned an invalid value: {product.tolist()}")
    except RuntimeError as error:
        if not _is_invalid_nvrtc_arch_error(error):
            raise RuntimeError(
                "Qwen3-VL CUDA prod probe failed for a reason other than unsupported NVRTC architecture; refusing to install the narrow compatibility patch."
            ) from error
        return CudaProdProbeResult(
            needs_patch=True,
            reason="nvrtc_invalid_gpu_architecture",
            capability=capability,
            torch_version=torch_version,
            cuda_version=cuda_version,
            error_summary=_error_summary(error),
        )
    return CudaProdProbeResult(
        needs_patch=False,
        reason="cuda_prod_supported",
        capability=capability,
        torch_version=torch_version,
        cuda_version=cuda_version,
    )


def _resolve_qwen3_vl_model_class() -> type:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    return Qwen3VLModel


def _validate_upstream_method(method: Callable[..., Any]) -> None:
    try:
        source = inspect.getsource(inspect.unwrap(method))
    except (OSError, TypeError) as error:
        raise RuntimeError(
            "Cannot inspect Qwen3VLModel.get_image_features; refusing to replace an unknown Transformers implementation."
        ) from error
    if _EXPECTED_UPSTREAM_EXPRESSION not in source:
        raise RuntimeError(
            "Qwen3VLModel.get_image_features no longer contains the expected CUDA prod expression; update the outer compatibility patch for this Transformers version."
        )


def _build_get_image_features_patch(
    original_method: Callable[..., Any], torch_module: Any
) -> Callable[..., Any]:
    from transformers.utils import can_return_tuple

    @can_return_tuple
    @wraps(original_method)
    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        pixel_values = pixel_values.type(self.visual.dtype)
        vision_output = self.visual(
            pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs
        )
        image_embeds = vision_output.pooler_output
        grid_products = image_grid_thw[..., 0] * image_grid_thw[..., 1] * image_grid_thw[..., 2]
        split_sizes = (grid_products // self.visual.spatial_merge_size**2).tolist()
        vision_output.pooler_output = torch_module.split(image_embeds, split_sizes)
        return vision_output

    setattr(get_image_features, _PATCH_MARKER, True)
    setattr(get_image_features, _ORIGINAL_METHOD, original_method)
    return get_image_features


def install_qwen3_vl_cuda_prod_patch(
    *,
    torch_module: Any | None = None,
    model_class: type | None = None,
    probe_fn: Callable[[], CudaProdProbeResult] | None = None,
) -> Qwen3VLCudaProdPatchResult:
    """Install the Qwen3-VL workaround only after the targeted probe fails."""
    torch_module = _load_torch() if torch_module is None else torch_module
    model_class = _resolve_qwen3_vl_model_class() if model_class is None else model_class
    current_method = model_class.get_image_features
    if bool(getattr(current_method, _PATCH_MARKER, False)):
        return Qwen3VLCudaProdPatchResult(
            active=True, changed=False, reason="already_installed", probe=None
        )
    probe = probe_qwen3_vl_cuda_prod(torch_module) if probe_fn is None else probe_fn()
    if not probe.needs_patch:
        return Qwen3VLCudaProdPatchResult(
            active=False, changed=False, reason=probe.reason, probe=probe
        )
    _validate_upstream_method(current_method)
    model_class.get_image_features = _build_get_image_features_patch(current_method, torch_module)
    _LOGGER.warning(
        "Installed Qwen3-VL CUDA prod compatibility patch: capability=%s, torch=%s, cuda=%s, probe=%s",
        probe.capability,
        probe.torch_version,
        probe.cuda_version,
        probe.error_summary,
    )
    return Qwen3VLCudaProdPatchResult(
        active=True, changed=True, reason="installed_after_targeted_probe_failure", probe=probe
    )


def restore_qwen3_vl_cuda_prod_patch(*, model_class: type | None = None) -> bool:
    """Restore the exact upstream method saved by the installer."""
    model_class = _resolve_qwen3_vl_model_class() if model_class is None else model_class
    current_method = model_class.get_image_features
    if not bool(getattr(current_method, _PATCH_MARKER, False)):
        return False
    model_class.get_image_features = getattr(current_method, _ORIGINAL_METHOD)
    _LOGGER.info("Restored upstream Qwen3VLModel.get_image_features")
    return True
