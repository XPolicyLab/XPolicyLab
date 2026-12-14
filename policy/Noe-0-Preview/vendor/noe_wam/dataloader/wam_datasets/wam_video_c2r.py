"""Opt-in, temporally shared multi-camera augmentation.

Provenance:
    Internal source: archived NOE extraction (F038).
    Source SHA256: 6c143ab81969ba2a01d66eda99301a71be29bcd3eee0f9cc085d827695c46fc2.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F038 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch
from torchvision.transforms import functional as vision_functional

from .wam_video_augmentation import WAMVideoColorJitter
from .wam_video_geometry import GeometryContext as C2RAugmentationContext
from .wam_video_geometry import (
    _apply_geometry,
    _interval,
    _mapping,
    _probability,
    _sample,
    _selected,
)
from .wam_video_geometry import _geometry_matrix as _geometry_matrix


def _route(config: dict, name: str) -> tuple[float, str]:
    """Retain the source ``_route`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_route; see module provenance (F038).
    """
    probability = _probability(config.get("probability", 0), f"{name}.probability")
    mode = config.get("mode", "one")
    if mode not in ("one", "all"):
        raise ValueError(f"{name}.mode must be one or all")
    return probability, mode


def _fft_amplitude(video: torch.Tensor, bounds: tuple[float, float]) -> torch.Tensor:
    """Retain the source ``_fft_amplitude`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_fft_amplitude; see module provenance (F038).
    """
    height, width = video.shape[-2:]
    spectrum = torch.fft.rfft2(video.float())
    gain = torch.empty((1, 3, height, width // 2 + 1), device=video.device).uniform_(
        *bounds
    )
    mirrored_rows = (-torch.arange(height, device=video.device)) % height
    gain[..., 0] = (gain[..., 0] + gain[..., 0].index_select(-1, mirrored_rows)) * 0.5
    if width % 2 == 0:
        gain[..., -1] = (
            gain[..., -1] + gain[..., -1].index_select(-1, mirrored_rows)
        ) * 0.5
    return torch.fft.irfft2(spectrum * gain, s=(height, width)).to(video.dtype)


class WAMVideoC2RAugmentation:
    """Apply sample routing and temporally shared per-camera transforms.

    Legacy composed-image ColorJitter stays shared unless independent cameras
    are requested. Spatial operators never cross camera seams. Only an
    identity-sized RoboTwin and horizontal two-camera layouts are supported.

    Provenance:
        Extracted from archived NOE source::WAMVideoC2RAugmentation; see module
        provenance (F038).
    """

    def __init__(
        self,
        config=None,
        *,
        color_jitter=None,
        shape_meta=None,
        concat_multi_camera=None,
        video_size=None,
    ):
        """Retain the source ``WAMVideoC2RAugmentation.__init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoC2RAugmentation.__init__; see module
            provenance (F038).
        """
        if config is False:
            config = None
        config = _mapping(
            config,
            "c2r_augmentation",
            {
                "enabled",
                "probability",
                "independent_cameras",
                "photometric",
                "corruption",
                "adain",
                "fft",
                "geometry",
            },
        )
        self.enabled = config.get("enabled", bool(config))
        if not isinstance(self.enabled, bool):
            raise ValueError("c2r_augmentation.enabled must be a boolean")
        jitter_config = dict(color_jitter or {})
        self.probability = _probability(
            config.get("probability", jitter_config.get("probability", 1)),
            "c2r_augmentation.probability",
        )
        self.independent_cameras = config.get("independent_cameras", False)
        if not isinstance(self.independent_cameras, bool):
            raise ValueError("c2r_augmentation.independent_cameras must be a boolean")
        geometry = _mapping(
            config.get("geometry"),
            "c2r_augmentation.geometry",
            {"enabled", "camera_keys", "crop_linear_scale", "rotation_degrees"},
        )
        geometry_enabled = geometry.get("enabled", bool(geometry))
        if not isinstance(geometry_enabled, bool):
            raise ValueError("c2r_augmentation.geometry.enabled must be a boolean")
        self.geometry_enabled = self.enabled and geometry_enabled
        self.geometry_camera_keys = geometry.get("camera_keys", ["cam_high"])
        if self.geometry_camera_keys != ["cam_high"]:
            raise ValueError("c2r_augmentation.geometry.camera_keys must be [cam_high]")
        self.crop_linear_scale = _interval(
            geometry.get("crop_linear_scale", [0.95, 1.0]),
            "geometry.crop_linear_scale",
            positive=True,
            maximum=1,
        )
        self.rotation_degrees = _interval(
            geometry.get("rotation_degrees", [-5.0, 5.0]),
            "geometry.rotation_degrees",
            minimum=-180,
            maximum=180,
        )
        photo = _mapping(
            config.get("photometric"),
            "c2r_augmentation.photometric",
            {"probability", "mode", "gamma", "exposure"},
        )
        self.photo_probability, self.photo_mode = _route(
            photo, "c2r_augmentation.photometric"
        )
        self.gamma = _interval(
            photo.get("gamma", [1, 1]), "photometric.gamma", positive=True
        )
        self.exposure = _interval(
            photo.get("exposure", [0, 0]), "photometric.exposure", minimum=-8, maximum=8
        )
        corruption = _mapping(
            config.get("corruption"),
            "c2r_augmentation.corruption",
            {
                "probability",
                "mode",
                "blur_sigma",
                "noise_std",
                "blur_kernel_size",
            },
        )
        self.corruption_probability, self.corruption_mode = _route(
            corruption, "c2r_augmentation.corruption"
        )
        self.blur_sigma = _interval(
            corruption.get("blur_sigma", [0.1, 0.8]),
            "corruption.blur_sigma",
            positive=True,
        )
        self.noise_std = _interval(
            corruption.get("noise_std", [0, 0.02]),
            "corruption.noise_std",
            minimum=0,
            maximum=1,
        )
        self.blur_kernel_size = corruption.get("blur_kernel_size", 3)
        if (
            isinstance(self.blur_kernel_size, bool)
            or not isinstance(self.blur_kernel_size, int)
            or self.blur_kernel_size <= 0
            or self.blur_kernel_size % 2 != 1
        ):
            raise ValueError(
                "corruption.blur_kernel_size must be a positive odd integer"
            )
        adain = _mapping(
            config.get("adain"),
            "c2r_augmentation.adain",
            {"probability", "alpha", "mean", "std"},
        )
        self.adain_probability = _probability(
            adain.get("probability", 0), "adain.probability"
        )
        self.adain_alpha = _interval(
            adain.get("alpha", [0.1, 0.3]), "adain.alpha", minimum=0, maximum=1
        )
        self.adain_mean = _interval(
            adain.get("mean", [0.3, 0.7]), "adain.mean", minimum=0, maximum=1
        )
        self.adain_std = _interval(
            adain.get("std", [0.05, 0.25]), "adain.std", positive=True, maximum=1
        )
        fft = _mapping(
            config.get("fft"), "c2r_augmentation.fft", {"probability", "amplitude"}
        )
        self.fft_probability = _probability(
            fft.get("probability", 0), "fft.probability"
        )
        self.fft_amplitude = _interval(
            fft.get("amplitude", [0.8, 1.2]), "fft.amplitude", positive=True
        )
        jitter_config["probability"] = 1.0
        self.color_jitter = WAMVideoColorJitter(jitter_config if color_jitter else None)
        self.rectangles = []
        if not self.enabled:
            return
        images = (shape_meta or {}).get("images", [])
        if self.geometry_enabled and (
            concat_multi_camera != "robotwin"
            or [
                str(image.get("key", "")).removeprefix("observation.images.")
                for image in images
            ]
            != ["cam_high", "cam_left_wrist", "cam_right_wrist"]
        ):
            raise ValueError(
                "c2r_augmentation.geometry requires the named RoboTwin head/left-wrist/right-wrist layout"
            )
        sizes = [tuple(int(value) for value in image["shape"][-2:]) for image in images]
        if any(len(size) != 2 or min(size) <= 0 for size in sizes):
            raise ValueError(
                "c2r_augmentation requires positive camera heights and widths"
            )
        if concat_multi_camera == "robotwin" and len(images) == 3:
            (
                (head_height, head_width),
                (left_height, left_width),
                (right_height, right_width),
            ) = sizes
            if left_height != right_height or head_width != left_width + right_width:
                raise ValueError(
                    "c2r_augmentation requires the configured RoboTwin head-over-wrists layout"
                )
            self.video_size = (head_height + left_height, head_width)
            self.rectangles = [
                (slice(0, head_height), slice(0, head_width)),
                (slice(head_height, self.video_size[0]), slice(0, left_width)),
                (slice(head_height, self.video_size[0]), slice(left_width, head_width)),
            ]
        elif concat_multi_camera == "horizontal" and len(images) == 2:
            (left_height, left_width), (right_height, right_width) = sizes
            if left_height != right_height:
                raise ValueError(
                    "c2r_augmentation requires equal camera heights for the horizontal layout"
                )
            self.video_size = (left_height, left_width + right_width)
            self.rectangles = [
                (slice(0, left_height), slice(0, left_width)),
                (slice(0, right_height), slice(left_width, self.video_size[1])),
            ]
        else:
            raise ValueError(
                "c2r_augmentation requires either concat_multi_camera=robotwin with three cameras "
                "or concat_multi_camera=horizontal with two cameras"
            )
        if tuple(video_size or ()) != self.video_size:
            raise ValueError(
                "c2r_augmentation requires video_size to equal the composed camera size; no crop or resize"
            )
        if self.corruption_probability and self.blur_kernel_size // 2 >= min(
            min(size) for size in sizes
        ):
            raise ValueError(
                "corruption.blur_kernel_size is too large for the configured cameras"
            )

    def sample_context(self, *, training: bool) -> C2RAugmentationContext | None:
        """Retain the source ``WAMVideoC2RAugmentation.sample_context`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoC2RAugmentation.sample_context; see
            module provenance (F038).
        """
        if not self.geometry_enabled or not training:
            return None
        if not _selected(self.probability):
            return C2RAugmentationContext(selected=False)
        return C2RAugmentationContext(
            selected=True,
            crop_scale=_sample(self.crop_linear_scale),
            rotation_degrees=_sample(self.rotation_degrees),
            crop_offset_fraction=tuple(torch.empty(2).uniform_(-1, 1).tolist()),
        )

    def apply_geometry(
        self, video: torch.Tensor, *, camera_key: str, context: C2RAugmentationContext
    ) -> torch.Tensor:
        """Retain the source ``WAMVideoC2RAugmentation.apply_geometry`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoC2RAugmentation.apply_geometry; see
            module provenance (F038).
        """
        if not self.geometry_enabled or not context.selected:
            return video
        if (
            camera_key.removeprefix("observation.images.")
            not in self.geometry_camera_keys
        ):
            return video
        return _apply_geometry(video, context)

    def _parameters(self) -> dict:
        """Retain the source ``WAMVideoC2RAugmentation._parameters`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoC2RAugmentation._parameters; see
            module provenance (F038).
        """
        parameters = {}
        if _selected(self.photo_probability):
            choices = (
                ("gamma", "exposure")
                if self.photo_mode == "all"
                else (("gamma",) if bool(torch.rand(()) < 0.5) else ("exposure",))
            )
            for name in choices:
                parameters[name] = _sample(getattr(self, name))
        if _selected(self.corruption_probability):
            choices = (
                ("blur_sigma", "noise_std")
                if self.corruption_mode == "all"
                else (("blur_sigma",) if bool(torch.rand(()) < 0.5) else ("noise_std",))
            )
            for name in choices:
                parameters[name] = _sample(getattr(self, name))
        if _selected(self.adain_probability):
            parameters["adain"] = (
                _sample(self.adain_alpha),
                torch.empty(1, 3, 1, 1).uniform_(*self.adain_mean),
                torch.empty(1, 3, 1, 1).uniform_(*self.adain_std),
            )
        parameters["fft"] = _selected(self.fft_probability)
        return parameters

    def _apply(self, video: torch.Tensor, parameters: dict) -> torch.Tensor:
        """Retain the source ``WAMVideoC2RAugmentation._apply`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoC2RAugmentation._apply; see module
            provenance (F038).
        """
        if "gamma" in parameters:
            video = video.clamp(0, 1).pow(parameters["gamma"])
        if "exposure" in parameters:
            video = (video * (2.0 ** parameters["exposure"])).clamp(0, 1)
        if "blur_sigma" in parameters:
            video = vision_functional.gaussian_blur(
                video, self.blur_kernel_size, parameters["blur_sigma"]
            )
        if "noise_std" in parameters:
            video = video + torch.randn_like(video) * parameters["noise_std"]
        if "adain" in parameters:
            alpha, target_mean, target_std = parameters["adain"]
            mean = video.mean(dim=(-2, -1), keepdim=True)
            std = video.var(dim=(-2, -1), keepdim=True, unbiased=False).add(1e-6).sqrt()
            styled = (video - mean) / std * target_std.to(video) + target_mean.to(video)
            video = video.lerp(styled, alpha)
        if parameters["fft"]:
            video = _fft_amplitude(video, self.fft_amplitude)
        return video.clamp(0, 1)

    def __call__(
        self,
        video: torch.Tensor,
        *,
        training: bool,
        context: C2RAugmentationContext | None = None,
    ) -> torch.Tensor:
        """Retain the source ``WAMVideoC2RAugmentation.__call__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoC2RAugmentation.__call__; see module
            provenance (F038).
        """
        if not self.enabled or not training:
            return video
        if (
            video.ndim != 4
            or video.shape[1] != 3
            or tuple(video.shape[-2:]) != self.video_size
        ):
            raise ValueError(
                f"c2r_augmentation expects [T,3,{self.video_size[0]},{self.video_size[1]}]"
            )
        if not video.is_floating_point():
            raise ValueError("c2r_augmentation expects floating-point RGB in [0,1]")
        if self.geometry_enabled and context is None:
            raise ValueError(
                "c2r_augmentation.geometry requires a shared native-camera sample context"
            )
        if not (
            context.selected if context is not None else _selected(self.probability)
        ):
            return video
        if self.independent_cameras:
            result = video.clone()
            for rows, columns in self.rectangles:
                camera = self.color_jitter(video[..., rows, columns], training=True)
                result[..., rows, columns] = self._apply(camera, self._parameters())
            return result
        colored = self.color_jitter(video, training=True)
        parameters = self._parameters()
        result = colored.clone()
        for rows, columns in self.rectangles:
            result[..., rows, columns] = self._apply(
                colored[..., rows, columns], parameters
            )
        return result
