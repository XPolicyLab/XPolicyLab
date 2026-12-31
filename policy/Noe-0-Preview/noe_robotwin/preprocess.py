"""Provide the frozen preprocess implementation.

Provenance:
    Internal source: archived NOE extraction (F011).
    Source SHA256: dba81610dbaa7f87a04021c5501791ed2b917a4fb589f06403cac1d5af72055a.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: Reimplemented the fixed three-camera layout from FastWAMInferenceEngine._preprocess_images_grid for the audited RoboTwin configuration.
    Audit record: F011 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from __future__ import annotations

from typing import Mapping

import numpy as np
import torch


CAMERAS = ("head_camera", "left_camera", "right_camera")


def _rgb_tensor(image: np.ndarray) -> torch.Tensor:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB image, got {image.shape}")
    if image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB image, got {image.dtype}")
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float()


def _resize(image: np.ndarray, size: tuple[int, int]) -> torch.Tensor:
    """Retain the source ``FastWAMInferenceEngine._preprocess_images_grid`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::FastWAMInferenceEngine._preprocess_images_grid; see
        module provenance (F011).
    """
    return torch.nn.functional.interpolate(
        _rgb_tensor(image)[None],
        size=size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )


def build_canvas(images: Mapping[str, np.ndarray]) -> torch.Tensor:
    """Retain the source ``FastWAMInferenceEngine._preprocess_images_grid`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::FastWAMInferenceEngine._preprocess_images_grid; see
        module provenance (F011).
    """
    missing = [name for name in CAMERAS if name not in images]
    if missing:
        raise ValueError(f"Missing RoboTwin cameras: {missing}")
    canvas = torch.zeros((1, 3, 384, 320), dtype=torch.float32)
    canvas[:, :, :256] = _resize(images[CAMERAS[0]], (256, 320))
    canvas[:, :, 256:, :160] = _resize(images[CAMERAS[1]], (128, 160))
    canvas[:, :, 256:, 160:] = _resize(images[CAMERAS[2]], (128, 160))
    return canvas / 127.5 - 1.0
