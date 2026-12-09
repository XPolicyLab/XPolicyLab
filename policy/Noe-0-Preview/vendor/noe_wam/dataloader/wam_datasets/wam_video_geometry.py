"""Train-only native-camera geometry with chunk-local, per-view parameters.

Provenance:
    Internal source: archived NOE extraction (F040).
    Source SHA256: cb81fdc87d8fe30917c5253b2aaec260b58ec6c417645f2e2c072a6aa8e6df0f.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F040 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import torch
import torch.nn.functional as torch_functional


def _mapping(value, name: str, allowed: set[str]) -> dict:
    """Retain the source ``_mapping`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_mapping; see module provenance (F040).
    """
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    unknown = set(value) - allowed
    if unknown:
        raise ValueError(f"Unknown {name} fields: {sorted(unknown)}")
    return dict(value)


def _number(value, name: str) -> float:
    """Retain the source ``_number`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_number; see module provenance (F040).
    """
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _probability(value, name: str) -> float:
    """Retain the source ``_probability`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_probability; see module provenance (F040).
    """
    result = _number(value, name)
    if not 0 <= result <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return result


def _interval(
    value, name: str, *, minimum=None, maximum=None, positive=False
) -> tuple[float, float]:
    """Retain the source ``_interval`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_interval; see module provenance (F040).
    """
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must contain [minimum, maximum]")
    lower, upper = (_number(item, name) for item in value)
    if lower > upper or (positive and lower <= 0):
        raise ValueError(f"Invalid {name} interval: {value}")
    if (minimum is not None and lower < minimum) or (
        maximum is not None and upper > maximum
    ):
        raise ValueError(f"Invalid {name} interval: {value}")
    return lower, upper


def _sample(bounds: tuple[float, float]) -> float:
    """Retain the source ``_sample`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_sample; see module provenance (F040).
    """
    return float(torch.empty(()).uniform_(*bounds))


def _selected(probability: float) -> bool:
    """Retain the source ``_selected`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_selected; see module provenance (F040).
    """
    return probability > 0 and (probability == 1 or bool(torch.rand(()) < probability))


@dataclass(frozen=True)
class GeometryContext:
    """Retain the source ``GeometryContext`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::GeometryContext; see module provenance
        (F040).
    """

    selected: bool
    crop_scale: float = 1.0
    rotation_degrees: float = 0.0
    crop_offset_fraction: tuple[float, float] = (0.0, 0.0)


def _geometry_matrix(
    height: int, width: int, context: GeometryContext, *, device
) -> torch.Tensor:
    """Retain the source ``_geometry_matrix`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_geometry_matrix; see module provenance
        (F040).
    """
    angle = math.radians(context.rotation_degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    linear = (
        torch.tensor(
            [[cosine, -sine], [sine, cosine]], dtype=torch.float32, device=device
        )
        * context.crop_scale
    )
    centre = torch.tensor([(width - 1) / 2, (height - 1) / 2], device=device)
    offset = (
        torch.tensor(context.crop_offset_fraction, device=device)
        * (1 - context.crop_scale)
        * centre
    )
    matrix = torch.eye(3, dtype=torch.float32, device=device)
    matrix[:2, :2] = linear
    matrix[:2, 2] = centre + offset - linear @ centre
    return matrix


def _apply_geometry(video: torch.Tensor, context: GeometryContext) -> torch.Tensor:
    """Retain the source ``_apply_geometry`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_apply_geometry; see module provenance
        (F040).
    """
    if not context.selected:
        return video
    if video.ndim != 4 or video.shape[1] != 3 or not video.is_floating_point():
        raise ValueError("geometry expects floating-point [T,3,H,W] native RGB")
    height, width = video.shape[-2:]
    matrix = _geometry_matrix(height, width, context, device=video.device)
    rows, columns = torch.meshgrid(
        torch.arange(height, device=video.device),
        torch.arange(width, device=video.device),
        indexing="ij",
    )
    pixels = torch.stack([columns, rows, torch.ones_like(columns)], dim=-1).float()
    source = pixels @ matrix.T
    grid = torch.stack(
        [
            (source[..., 0] + 0.5) * 2 / width - 1,
            (source[..., 1] + 0.5) * 2 / height - 1,
        ],
        dim=-1,
    )
    return torch_functional.grid_sample(
        video.float(),
        grid.unsqueeze(0).expand(video.shape[0], -1, -1, -1),
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    ).to(video.dtype)


class WAMVideoGeometryAugmentation:
    """Sample crop and rotation independently for each camera, once per chunk.

    Provenance:
        Extracted from archived NOE source::WAMVideoGeometryAugmentation; see module
        provenance (F040).
    """

    def __init__(self, config=None, *, shape_meta=None, concat_multi_camera=None):
        """Retain the source ``WAMVideoGeometryAugmentation.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoGeometryAugmentation.__init__; see
            module provenance (F040).
        """
        config = _mapping(
            None if config is False else config,
            "geometry",
            {"enabled", "camera_keys", "crop", "rotation"},
        )
        self.enabled = config.get("enabled", bool(config))
        if not isinstance(self.enabled, bool):
            raise ValueError("geometry.enabled must be a boolean")
        cameras = ["cam_high", "cam_left_wrist", "cam_right_wrist"]
        camera_keys = config.get("camera_keys", cameras)
        if not isinstance(camera_keys, (list, tuple)) or not camera_keys:
            raise ValueError(
                "geometry.camera_keys must be a nonempty list of camera names"
            )
        if any(not isinstance(key, str) for key in camera_keys):
            raise ValueError("geometry.camera_keys must contain camera names")
        self.camera_keys = tuple(
            key.removeprefix("observation.images.") for key in camera_keys
        )
        if len(set(self.camera_keys)) != len(self.camera_keys) or set(
            self.camera_keys
        ) - set(cameras):
            raise ValueError(
                "geometry.camera_keys must be unique RoboTwin camera names"
            )
        crop = _mapping(
            config.get("crop"), "geometry.crop", {"probability", "linear_scale"}
        )
        self.crop_probability = _probability(
            crop.get("probability", 0), "geometry.crop.probability"
        )
        self.crop_linear_scale = _interval(
            crop.get("linear_scale", [0.95, 1.0]),
            "geometry.crop.linear_scale",
            positive=True,
            maximum=1,
        )
        rotation = _mapping(
            config.get("rotation"), "geometry.rotation", {"probability", "degrees"}
        )
        self.rotation_probability = _probability(
            rotation.get("probability", 0), "geometry.rotation.probability"
        )
        self.rotation_degrees = _interval(
            rotation.get("degrees", [-5.0, 5.0]),
            "geometry.rotation.degrees",
            minimum=-180,
            maximum=180,
        )
        if self.enabled and (
            concat_multi_camera != "robotwin"
            or [
                str(image.get("key", "")).removeprefix("observation.images.")
                for image in (shape_meta or {}).get("images", [])
            ]
            != cameras
        ):
            raise ValueError("geometry requires the named three-camera RoboTwin layout")

    def sample_context(self, *, training: bool) -> dict[str, GeometryContext]:
        """Retain the source ``WAMVideoGeometryAugmentation.sample_context`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoGeometryAugmentation.sample_context;
            see module provenance (F040).
        """
        if (
            not self.enabled
            or not training
            or not (self.crop_probability or self.rotation_probability)
        ):
            return {}
        contexts = {}
        for camera_key in self.camera_keys:
            crop_selected = _selected(self.crop_probability)
            rotation_selected = _selected(self.rotation_probability)
            contexts[camera_key] = GeometryContext(
                selected=crop_selected or rotation_selected,
                crop_scale=_sample(self.crop_linear_scale) if crop_selected else 1.0,
                rotation_degrees=_sample(self.rotation_degrees)
                if rotation_selected
                else 0.0,
                crop_offset_fraction=tuple(torch.empty(2).uniform_(-1, 1).tolist())
                if crop_selected
                else (0.0, 0.0),
            )
        return contexts

    def apply_geometry(
        self,
        video: torch.Tensor,
        *,
        camera_key: str,
        context: Mapping[str, GeometryContext],
    ) -> torch.Tensor:
        """Retain the source ``WAMVideoGeometryAugmentation.apply_geometry`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoGeometryAugmentation.apply_geometry;
            see module provenance (F040).
        """
        if not self.enabled:
            return video
        camera_context = context.get(camera_key.removeprefix("observation.images."))
        return (
            video if camera_context is None else _apply_geometry(video, camera_context)
        )
