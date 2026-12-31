"""Opt-in temporal color augmentation for FastWAM training.

Legacy configs use lookup tables that reproduce the OpenWAM PIL recipe exactly.
Source-style probability, hue, and factor ranges use torchvision ColorJitter.

Provenance:
    Internal source: archived NOE extraction (F037).
    Source SHA256: 497378c1468e7665816d168a4e0540350048030c744b27ac5a01ca0f108b8c7e.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F037 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import math
import random
from collections.abc import Mapping

import numpy as np
import torch
from torchvision.transforms import ColorJitter


class WAMVideoColorJitter:
    """Retain the source ``WAMVideoColorJitter`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::WAMVideoColorJitter; see module provenance
        (F037).
    """

    def __init__(self, config=None):
        """Retain the source ``WAMVideoColorJitter.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoColorJitter.__init__; see module
            provenance (F037).
        """
        if config is None or config is False:
            config = {}
        if not isinstance(config, Mapping):
            raise ValueError("color_jitter must be a mapping or false")
        config = dict(config)
        unknown = set(config) - {
            "enabled",
            "probability",
            "brightness",
            "contrast",
            "saturation",
            "hue",
        }
        if unknown:
            raise ValueError(f"Unknown color_jitter fields: {sorted(unknown)}")

        enabled = config.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError("color_jitter.enabled must be a boolean")
        self.enabled = bool(config) and enabled
        self.probability = float(config.get("probability", 1.0))
        if not math.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError("color_jitter.probability must be in [0, 1]")

        self._torchvision_transform = None
        if not self.enabled:
            self.backend = "disabled"
            self.strengths = []
            return

        hue = config.get("hue", 0.0)
        ranged_factor = any(
            isinstance(config.get(key), (list, tuple))
            for key in ("brightness", "contrast", "saturation", "hue")
        )
        try:
            nonzero_hue = (
                ranged_factor if isinstance(hue, (list, tuple)) else float(hue) != 0
            )
        except (TypeError, ValueError):
            nonzero_hue = True
        use_torchvision = "probability" in config or ranged_factor or nonzero_hue
        if use_torchvision:

            def factor(name):
                """Retain the source ``WAMVideoColorJitter.__init__.factor`` implementation with documented adaptations.

                Provenance:
                    Extracted from archived NOE source::WAMVideoColorJitter.__init__.factor; see
                    module provenance (F037).
                """
                value = config.get(name, 0.0)
                return tuple(value) if isinstance(value, list) else value

            try:
                self._torchvision_transform = ColorJitter(
                    brightness=factor("brightness"),
                    contrast=factor("contrast"),
                    saturation=factor("saturation"),
                    hue=factor("hue"),
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid FastWAM color_jitter config: {exc}") from exc
            self.backend = "torchvision"
            self.strengths = []
            return

        self.backend = "pil"
        self.strengths = [
            float(config.get(key, 0.2))
            for key in ("brightness", "contrast", "saturation")
        ]
        if any(
            not math.isfinite(value) or not 0 <= value <= 1 for value in self.strengths
        ):
            raise ValueError("color_jitter strengths must be finite values in [0, 1]")

    def __call__(self, video, *, training):
        """Retain the source ``WAMVideoColorJitter.__call__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoColorJitter.__call__; see module
            provenance (F037).
        """
        if not self.enabled or not training:
            return video
        if video.ndim != 4 or video.shape[1] != 3:
            raise ValueError("color_jitter expects [T, 3, H, W] RGB in [0, 1]")
        if self.probability < 1 and bool(torch.rand(()) >= self.probability):
            return video
        if self._torchvision_transform is not None:
            return self._torchvision_transform(video)
        factors = [1 + random.uniform(-value, value) for value in self.strengths]
        return apply_pil_color_enhance(video, factors)


_LEVELS = np.arange(256, dtype=np.float32)


def _blend_table(base, alpha) -> np.ndarray:
    """PIL ``Image.blend(base, image, alpha)`` for every uint8 value of ``image``.

    ImagingBlend computes ``base + alpha * (image - base)`` in float32 and
    truncates; with alpha > 1 it clips to [0, 255]. Rows follow ``base``.

    Provenance:
        Extracted from archived NOE source::_blend_table; see module provenance (F037).
    """
    base = np.asarray(base, dtype=np.float32)[..., None]
    out = base + np.float32(alpha) * (_LEVELS - base)
    return np.clip(np.floor(out), 0, 255).astype(np.uint8)


def _luma(rgb: np.ndarray) -> np.ndarray:
    """PIL RGB -> L for [T, 3, H, W] uint8: (19595 R + 38470 G + 7471 B + 2^15) >> 16.

    Provenance:
        Extracted from archived NOE source::_luma; see module provenance (F037).
    """
    r, g, b = (rgb[:, channel].astype(np.uint32) for channel in range(3))
    return ((r * 19595 + g * 38470 + b * 7471 + 0x8000) >> 16).astype(np.uint8)


def apply_pil_color_enhance(video, factors):
    """Brightness, contrast and color enhance of every frame, bit-identical to PIL.

    Same result as converting each frame to a PIL image and applying
    ``ImageEnhance.Brightness``, ``Contrast`` and ``Color`` with ``factors`` in
    that order, computed for the whole window with lookup tables.

    Provenance:
        Extracted from archived NOE source::apply_pil_color_enhance; see module
        provenance (F037).
    """
    brightness, contrast, saturation = (float(f) for f in factors)
    rgb = video.mul(255).round().clamp(0, 255).to(torch.uint8).numpy()
    rgb = _blend_table(0, brightness)[rgb]
    # Contrast blends toward the frame's mean luma, rounded as ImageStat + 0.5.
    luma = _luma(rgb)
    count = luma[0].size
    sums = luma.reshape(len(luma), -1).sum(axis=1, dtype=np.int64)
    means = [int(int(total) / count + 0.5) for total in sums]
    tables = _blend_table(means, contrast)
    rgb = np.stack([tables[t][rgb[t]] for t in range(len(rgb))])
    # Color blends each pixel toward its own luma: one table indexed by (L, value).
    luma = _luma(rgb).astype(np.uint16)
    table = _blend_table(np.arange(256), saturation).reshape(-1)
    rgb = np.take(table, (luma[:, None] << 8) | rgb)
    return torch.from_numpy(rgb).to(dtype=video.dtype).div(255)
