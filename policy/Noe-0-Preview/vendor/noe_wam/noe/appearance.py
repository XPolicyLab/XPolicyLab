"""PatchWAM C2R-DR4 appearance recipe with local, replayable clip RNG.

Adapted from TianhengW/PatchWAM dea19d21182a26a8ee16efc2c4125ee7aecf44fb,
src/patchwam/data/appearance.py (MIT, Copyright 2026 Yuyang "Alice.L").
See licenses/PATCHWAM_DATA_MIT.txt. Operator math and defaults are retained;
local per-camera generators replace global RNG and record realized parameters.

Provenance:
    Internal source: archived NOE extraction (F057).
    Source SHA256: c68994a6ebf0787ed8c85b815ead1735f7f2fa52869ce096e243cff682781c22.
    Upstream: PatchWAM: src/patchwam/data/appearance.py @ dea19d21182a26a8ee16efc2c4125ee7aecf44fb; shared implementations also occur in internal VPP2.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F057 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import copy
import hashlib
import math

import torch
import torch.nn.functional as neural
from torchvision.transforms import functional as vision

REFERENCE = "TianhengW/PatchWAM@dea19d21182a26a8ee16efc2c4125ee7aecf44fb"


def _seed(seed: int, role: str) -> int:
    """Retain the source ``_seed`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_seed; see module provenance (F057). Preserve the
        existing PatchWAM attribution; internal VPP2 shares this implementation lineage.
    """
    return int.from_bytes(
        hashlib.sha256(f"{seed}:{role}".encode()).digest()[:8], "big"
    ) % (2**63)


def _uniform(generator, low, high):
    """Retain the source ``_uniform`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_uniform; see module provenance (F057). Preserve
        the existing PatchWAM attribution; internal VPP2 shares this implementation lineage.
    """
    return low + (high - low) * float(torch.rand((), generator=generator))


PROFILE = "patchwam_c2r_dr4_v1"
DEFAULTS = dict(
    p=0.8,
    photometric=dict(
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.1,
        gamma=[0.7, 1.4],
        exposure=[-0.5, 0.5],
        color_temperature=0.15,
        gaussian_noise_std=0.03,
        blur_sigma=[0.0, 1.5],
        blur_prob=0.3,
    ),
    style=dict(
        enabled=True,
        p=0.5,
        target_mean=[0.2, 0.8],
        target_std=[0.05, 0.4],
        strength=[0.4, 1.0],
        eps=1e-5,
    ),
    fourier=dict(
        enabled=True,
        p=0.5,
        amp_jitter=[0.5, 1.5],
        envelope_strength=[0.0, 0.6],
        envelope_grid=8,
        eps=1e-8,
    ),
    background=dict(enabled=False),
)


def validate_policy(policy: dict) -> dict:
    """Retain the source ``validate_policy`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::validate_policy; see module provenance (F057).
        Preserve the existing PatchWAM attribution; internal VPP2 shares this implementation
        lineage.
    """
    if not isinstance(policy, dict) or set(policy) - set(DEFAULTS):
        raise ValueError("Unknown C2R appearance fields")
    cfg = copy.deepcopy(DEFAULTS)
    for key, value in policy.items():
        if isinstance(cfg[key], dict):
            if not isinstance(value, dict) or set(value) - set(cfg[key]):
                raise ValueError("Unknown C2R " + key + " fields")
            cfg[key].update(value)
        else:
            cfg[key] = value

    def scalar(value, low, high):
        """Retain the source ``validate_policy.scalar`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::validate_policy.scalar; see module provenance
            (F057). Preserve the existing PatchWAM attribution; internal VPP2 shares this
            implementation lineage.
        """
        return (
            type(value) in (int, float)
            and math.isfinite(value)
            and low <= value <= high
        )

    def bounds(value, low, high):
        """Retain the source ``validate_policy.bounds`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::validate_policy.bounds; see module provenance
            (F057). Preserve the existing PatchWAM attribution; internal VPP2 shares this
            implementation lineage.
        """
        return (
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(scalar(item, low, high) for item in value)
            and value[0] <= value[1]
        )

    photo, style, fourier = (cfg[name] for name in ("photometric", "style", "fourier"))
    if not all(
        scalar(value, 0, 1)
        for value in (cfg["p"], style["p"], fourier["p"], photo["blur_prob"])
    ):
        raise ValueError("C2R probabilities must be in [0,1]")
    for key in (
        "brightness",
        "contrast",
        "saturation",
        "color_temperature",
        "gaussian_noise_std",
    ):
        if not scalar(photo[key], 0, 1):
            raise ValueError("Invalid C2R photometric " + key)
    if not scalar(photo["hue"], 0, 0.5):
        raise ValueError("Invalid C2R hue")
    ranges = [
        (photo["gamma"], 1e-6, 10),
        (photo["exposure"], -8, 8),
        (photo["blur_sigma"], 0, 3),
        (style["target_mean"], 0, 1),
        (style["target_std"], 1e-6, 1),
        (style["strength"], 0, 1),
        (fourier["amp_jitter"], 0, 4),
        (fourier["envelope_strength"], 0, 1),
    ]
    if any(not bounds(value, low, high) for value, low, high in ranges):
        raise ValueError("Invalid C2R parameter range")
    if any(
        type(item["enabled"]) is not bool
        for item in (style, fourier, cfg["background"])
    ):
        raise ValueError("C2R enabled fields must be bool")
    if cfg["background"]["enabled"]:
        raise ValueError("C2R background replacement is not implemented")
    if (
        type(fourier["envelope_grid"]) is not int
        or not 1 <= fourier["envelope_grid"] <= 64
    ):
        raise ValueError("C2R Fourier grid must be an integer in 1..64")
    if any(not scalar(item["eps"], 1e-12, 0.1) for item in (style, fourier)):
        raise ValueError("Invalid C2R epsilon")
    return cfg


def _lighting(frames, cfg, generator, receipt):
    """Retain the source ``_lighting`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_lighting; see module provenance (F057). Preserve
        the existing PatchWAM attribution; internal VPP2 shares this implementation lineage.
    """
    operations = []
    functions = dict(
        brightness=vision.adjust_brightness,
        contrast=vision.adjust_contrast,
        saturation=vision.adjust_saturation,
        hue=vision.adjust_hue,
    )
    for key, function in functions.items():
        amount = cfg[key]
        if amount:
            bounds = (-amount, amount) if key == "hue" else (1 - amount, 1 + amount)
            value = _uniform(generator, *bounds)
            receipt[key] = value
            operations.append((function, value))
    order = torch.randperm(len(operations), generator=generator).tolist()
    receipt["color_order"] = [list(receipt)[index] for index in order]
    for position in order:
        function, factor = operations[position]
        frames = function(frames, factor)
    receipt["gamma"] = _uniform(generator, *cfg["gamma"])
    frames = vision.adjust_gamma(frames.clamp(0, 1), receipt["gamma"])
    receipt["exposure"] = _uniform(generator, *cfg["exposure"])
    frames = frames * 2 ** receipt["exposure"]
    amount = cfg["color_temperature"]
    gains = [
        _uniform(generator, 1 - amount, 1 + amount),
        _uniform(generator, 1 - 0.5 * amount, 1 + 0.5 * amount),
        _uniform(generator, 1 - amount, 1 + amount),
    ]
    frames = (frames * frames.new_tensor(gains).view(1, 3, 1, 1)).clamp(0, 1)
    receipt["temperature_gains"] = gains
    receipt["blur_sigma"] = None
    if _uniform(generator, 0, 1) < cfg["blur_prob"] and cfg["blur_sigma"][1] > 1e-3:
        sigma = _uniform(
            generator, max(1e-3, cfg["blur_sigma"][0]), cfg["blur_sigma"][1]
        )
        if sigma > 1e-2:
            kernel = int(2 * round(3 * sigma) + 1)
            frames = vision.gaussian_blur(frames, [kernel, kernel], [sigma, sigma])
            receipt["blur_sigma"] = sigma
    if cfg["gaussian_noise_std"]:
        noise = torch.randn(
            (1, *frames.shape[1:]), generator=generator, dtype=frames.dtype
        )
        frames = frames + noise * cfg["gaussian_noise_std"]
    return frames.clamp(0, 1)


def _style(frames, cfg, generator, receipt, *, reference=None):
    """Retain the source ``_style`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_style; see module provenance (F057). Preserve the
        existing PatchWAM attribution; internal VPP2 shares this implementation lineage.
    """
    applied = cfg["enabled"] and _uniform(generator, 0, 1) < cfg["p"]
    receipt["applied"] = applied
    if not applied:
        return frames
    reference = frames if reference is None else reference
    flattened = reference.permute(1, 0, 2, 3).reshape(3, -1)
    mean = flattened.mean(1).view(1, 3, 1, 1)
    std = flattened.std(1).view(1, 3, 1, 1).clamp_min(cfg["eps"])
    target_mean = torch.empty(3, dtype=frames.dtype).uniform_(
        *cfg["target_mean"], generator=generator
    )
    target_std = torch.empty(3, dtype=frames.dtype).uniform_(
        *cfg["target_std"], generator=generator
    )
    strength = _uniform(generator, *cfg["strength"])
    receipt.update(
        target_mean=target_mean.tolist(),
        target_std=target_std.tolist(),
        strength=strength,
    )
    effective_mean = mean + strength * (target_mean.view(1, 3, 1, 1) - mean)
    effective_std = std + strength * (target_std.view(1, 3, 1, 1) - std)
    return ((frames - mean) / std * effective_std + effective_mean).clamp(0, 1)


def _spectrum(frames, cfg, generator, receipt):
    """Retain the source ``_spectrum`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_spectrum; see module provenance (F057). Preserve
        the existing PatchWAM attribution; internal VPP2 shares this implementation lineage.
    """
    applied = cfg["enabled"] and _uniform(generator, 0, 1) < cfg["p"]
    receipt["applied"] = applied
    if not applied:
        return frames
    spectrum = torch.fft.fft2(frames.float(), dim=(-2, -1))
    grid = cfg["envelope_grid"]
    jitter = torch.empty(1, 1, grid, grid).uniform_(
        *cfg["amp_jitter"], generator=generator
    )
    jitter = neural.interpolate(
        jitter, size=frames.shape[-2:], mode="bilinear", align_corners=False
    )
    strength = _uniform(generator, *cfg["envelope_strength"])
    envelope = torch.empty(1, 1, grid, grid).uniform_(0.5, 1.5, generator=generator)
    envelope = neural.interpolate(
        envelope, size=frames.shape[-2:], mode="bilinear", align_corners=False
    )
    modulation = jitter * (1 - strength) + envelope * strength
    modified = torch.polar(spectrum.abs() * modulation.clamp_min(0), spectrum.angle())
    receipt["envelope_strength"] = strength
    return torch.fft.ifft2(modified, dim=(-2, -1)).real.to(frames.dtype).clamp(0, 1)


def augment_views(
    event: dict, cameras: dict, policy: dict, *, seed: int, causal_style=False
):
    """One sample gate and independent, temporally shared per-camera parameters.

    Provenance:
        Extracted from archived NOE source::augment_views; see module provenance (F057).
        Preserve the existing PatchWAM attribution; internal VPP2 shares this implementation
        lineage.
    """
    cfg = validate_policy(policy)
    if type(seed) is not int or seed < 0:
        raise ValueError("C2R seed must be a nonnegative integer")
    receipt = dict(
        profile=PROFILE, reference=REFERENCE, applied=False, seed=seed, views={}
    )
    if causal_style:
        receipt["style_statistics"] = "first_frame"
    is_umi = event.get("source_profile") == "umi" or event.get("source_kind") == "umi"
    if (
        is_umi
        or _uniform(torch.Generator().manual_seed(_seed(seed, "sample")), 0, 1)
        >= cfg["p"]
    ):
        return cameras, receipt
    result = {}
    for role, original in cameras.items():
        if (
            original.device.type != "cpu"
            or original.ndim != 4
            or original.shape[1] != 3
            or not original.is_floating_point()
            or not torch.isfinite(original).all()
            or original.min() < 0
            or original.max() > 1
        ):
            raise ValueError("C2R expects finite CPU float TCHW RGB in [0,1]")
        generator = torch.Generator().manual_seed(_seed(seed, role))
        view = dict(photometric={}, style={}, fourier={})
        frames = _lighting(
            original.clone(), cfg["photometric"], generator, view["photometric"]
        )
        frames = _style(
            frames,
            cfg["style"],
            generator,
            view["style"],
            reference=frames[:1] if causal_style else None,
        )
        result[role] = _spectrum(frames, cfg["fourier"], generator, view["fourier"])
        receipt["views"][role] = view
    receipt["applied"] = True
    return result, receipt
