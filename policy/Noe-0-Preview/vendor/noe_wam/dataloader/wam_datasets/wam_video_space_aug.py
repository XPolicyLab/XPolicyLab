"""Train-only image-space augmentation with EEF geometry alignment for RoboTwin C2R.

C2R lowers the workspace surface (and objects on it) by U(0, 3) cm while cameras and robot base stay fixed.
We emulate it on clean data: (1) warp cam_high with the homography induced by translating the
reference plane down by `drop`; (2) lower EEF z of state/action by drop * w, where w ramps from 0 at the
arm's episode home pose to 1 once the arm is `ramp_m` away from it. Wrist cameras are untouched:
gripper and objects move together, so their relative geometry is unchanged.
Local changes: symbol names and provenance wording only; numerical operations retained.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

_K320 = np.array(
    [[358.6421813964844, 0.0, 160.0], [0.0, 358.6421813964844, 120.0], [0.0, 0.0, 1.0]]
)
_E = np.array([[1.0, 0.0, 0.0, 0.032], [0.0, -0.8, -0.6, 0.45], [0.0, 0.6, -0.8, 1.35]])
_REFERENCE_PLANE_Z = 0.74
_ARM_XYZ = ((0, 1, 2), (8, 9, 10))


def _project(K, P):
    pc = (_E[:, :3] @ P.T + _E[:, 3:4]).T
    uv = (K @ pc.T).T
    return uv[:, :2] / uv[:, 2:3]


def space_aug_homography(drop_m: float, width: int, height: int) -> np.ndarray:
    """3x3 H mapping original pixel -> pixel after the workspace surface drops by drop_m (>0 means lower)."""
    K = _K320.copy()
    K[0] *= width / 320.0
    K[1] *= height / 240.0
    xs, ys = np.meshgrid(np.linspace(-0.45, 0.45, 8), np.linspace(-0.35, 0.25, 8))
    P = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, _REFERENCE_PLANE_Z)], 1)
    a = _project(K, P)
    b = _project(K, P - np.array([0.0, 0.0, drop_m]))
    A = []
    for (x, y), (u, v) in zip(a, b):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    _, _, vt = np.linalg.svd(np.asarray(A))
    H = vt[-1].reshape(3, 3)
    return H / H[2, 2]


@dataclass(frozen=True)
class SpaceAugContext:
    selected: bool
    drop_m: float = 0.0


class WAMSpaceAugmentation:
    def __init__(self, config=None):
        config = dict(config or {})
        unknown = set(config) - {
            "enabled",
            "probability",
            "drop_m",
            "ramp_m",
            "camera_key",
        }
        if unknown:
            raise ValueError(f"Unknown space_aug fields: {sorted(unknown)}")
        self.enabled = bool(config.get("enabled", False))
        self.probability = float(config.get("probability", 0.5))
        lo, hi = config.get("drop_m", [0.0, 0.03])
        self.drop_bounds = (float(lo), float(hi))
        if not (0 <= self.drop_bounds[0] <= self.drop_bounds[1] <= 0.1):
            raise ValueError("space_aug.drop_m must be within [0, 0.1]")
        self.ramp_m = float(config.get("ramp_m", 0.05))
        self.camera_key = str(config.get("camera_key", "cam_high")).removeprefix(
            "observation.images."
        )

    def sample_context(self, *, training: bool) -> SpaceAugContext:
        if not (self.enabled and training) or not (
            self.probability > 0 and bool(torch.rand(()) < self.probability)
        ):
            return SpaceAugContext(False)
        return SpaceAugContext(True, float(torch.empty(()).uniform_(*self.drop_bounds)))

    def apply_video(
        self, video: torch.Tensor, *, camera_key: str, context: SpaceAugContext
    ) -> torch.Tensor:
        if not context.selected or context.drop_m <= 0:
            return video
        if str(camera_key).removeprefix("observation.images.") != self.camera_key:
            return video
        height, width = video.shape[-2:]
        Hinv = torch.tensor(
            np.linalg.inv(space_aug_homography(context.drop_m, width, height)),
            dtype=torch.float32,
            device=video.device,
        )
        rows, cols = torch.meshgrid(
            torch.arange(height, device=video.device),
            torch.arange(width, device=video.device),
            indexing="ij",
        )
        pix = torch.stack([cols, rows, torch.ones_like(cols)], -1).float() @ Hinv.T
        src = pix[..., :2] / pix[..., 2:3]
        grid = torch.stack(
            [(src[..., 0] + 0.5) * 2 / width - 1, (src[..., 1] + 0.5) * 2 / height - 1],
            -1,
        )
        out = F.grid_sample(
            video.float(),
            grid.unsqueeze(0).expand(video.shape[0], -1, -1, -1),
            mode="bilinear",
            padding_mode="border",
            align_corners=False,
        )
        return out.to(video.dtype)

    def apply_eef(
        self, values: torch.Tensor, home: torch.Tensor, context: SpaceAugContext
    ) -> torch.Tensor:
        """values [T,16] absolute EEF16 (world frame); home [16] episode first-frame state."""
        if not context.selected or context.drop_m <= 0:
            return values
        if values.shape[-1] != 16 or home.shape[-1] != 16:
            raise ValueError("space_aug expects EEF16 action/state")
        out = values.clone()
        home = home.to(values)
        for idx in _ARM_XYZ:
            d = (values[..., list(idx)] - home[list(idx)]).norm(dim=-1)
            w = (d / self.ramp_m).clamp(0, 1)
            out[..., idx[2]] = values[..., idx[2]] - context.drop_m * w
        return out
