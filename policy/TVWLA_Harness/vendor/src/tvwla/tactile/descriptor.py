"""Zero-parameter high-frequency tactile parser: raw 3-axis array -> 16D descriptor c_t."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from tvwla.schemas.robot import ContactMode, TactileDescriptor, TactileFrame

# Canonical 16D tactile/contact descriptor channel definition shared across ALL embodiments
# (General Sim tactile array, OpenArm Damiao proprioception, RoboDojo ARX X5 ContactObserver):
#   Pad 0 [0..7] : F_n0 (N), A_0 ([0,1]), CoP_x0 (m), CoP_y0 (m), ||F_t0|| (N), sin(th_0), cos(th_0), E_hf0
#   Pad 1 [8..15]: F_n1 (N), A_1 ([0,1]), CoP_x1 (m), CoP_y1 (m), ||F_t1|| (N), sin(th_1), cos(th_1), E_hf1
CANONICAL_TACTILE_CHANNELS: Tuple[str, ...] = (
    "pad0_fn_n", "pad0_area_norm", "pad0_cop_x_m", "pad0_cop_y_m",
    "pad0_ft_n", "pad0_sin_theta", "pad0_cos_theta", "pad0_e_hf",
    "pad1_fn_n", "pad1_area_norm", "pad1_cop_x_m", "pad1_cop_y_m",
    "pad1_ft_n", "pad1_sin_theta", "pad1_cos_theta", "pad1_e_hf",
)


def build_canonical_tactile_vector(
    fn_total: float,
    area_norm: float,
    cop_xy: Tuple[float, float],
    ft_total: float,
    sin_theta: float,
    cos_theta: float,
    e_hf_total: float,
    pad1_fn: Optional[float] = None,
    pad1_area: Optional[float] = None,
    pad1_cop_xy: Optional[Tuple[float, float]] = None,
    pad1_ft: Optional[float] = None,
    pad1_sin_cos: Optional[Tuple[float, float]] = None,
    pad1_e_hf: Optional[float] = None,
) -> np.ndarray:
    """Build a physically consistent 16D tactile descriptor matching TactileDescriptorExtractor exactly.

    When only symmetric / aggregate finger signals are available (motor torque or proprioceptive proxy),
    pad 0 and pad 1 share half the aggregate forces/vibration and identical contact area, CoP proxy, and
    shear direction, guaranteeing every channel `i` has identical physical semantics across embodiments.
    """
    fn0 = float(max(0.0, 0.5 * fn_total if pad1_fn is None else fn_total))
    fn1 = float(max(0.0, 0.5 * fn_total if pad1_fn is None else pad1_fn))
    a0 = float(np.clip(area_norm, 0.0, 1.0))
    a1 = float(np.clip(area_norm if pad1_area is None else pad1_area, 0.0, 1.0))
    cx0, cy0 = float(np.clip(cop_xy[0], -0.02, 0.02)), float(np.clip(cop_xy[1], -0.02, 0.02))
    if pad1_cop_xy is None:
        cx1, cy1 = cx0, cy0
    else:
        cx1, cy1 = float(np.clip(pad1_cop_xy[0], -0.02, 0.02)), float(np.clip(pad1_cop_xy[1], -0.02, 0.02))
    ft0 = float(max(0.0, 0.5 * ft_total if pad1_ft is None else ft_total))
    ft1 = float(max(0.0, 0.5 * ft_total if pad1_ft is None else pad1_ft))
    s0, c0 = float(np.clip(sin_theta, -1.0, 1.0)), float(np.clip(cos_theta, -1.0, 1.0))
    if pad1_sin_cos is None:
        s1, c1 = s0, c0
    else:
        s1, c1 = float(np.clip(pad1_sin_cos[0], -1.0, 1.0)), float(np.clip(pad1_sin_cos[1], -1.0, 1.0))
    hf0 = float(max(0.0, 0.5 * e_hf_total if pad1_e_hf is None else e_hf_total))
    hf1 = float(max(0.0, 0.5 * e_hf_total if pad1_e_hf is None else pad1_e_hf))
    return np.array(
        [fn0, a0, cx0, cy0, ft0, s0, c0, hf0, fn1, a1, cx1, cy1, ft1, s1, c1, hf1],
        dtype=np.float32,
    )


class TactileDescriptorExtractor:
    """Compresses dual-pad 3-axis taxel arrays into a 16D analytic descriptor c_t + contact mode.

    Per pad (8D): [F_n, A, CoP_x, CoP_y, ||F_t||, sin(theta), cos(theta), E_hf].
    """

    def __init__(
        self,
        taxel_contact_thresh_n: float = 0.015,
        free_force_thresh_n: float = 0.25,
        stable_force_thresh_n: float = 1.0,
        slip_hf_thresh: float = 0.35,
    ) -> None:
        self.taxel_contact_thresh_n = taxel_contact_thresh_n
        self.free_force_thresh_n = free_force_thresh_n
        self.stable_force_thresh_n = stable_force_thresh_n
        self.slip_hf_thresh = slip_hf_thresh
        self._prev_shear: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_shear = None

    def extract(self, frame: TactileFrame) -> TactileDescriptor:
        pads = np.asarray(frame.pads, dtype=np.float32)
        coords = np.asarray(frame.pad_coords, dtype=np.float32)
        if pads.ndim != 3 or pads.shape[0] != 2 or pads.shape[2] != 3:
            raise ValueError(f"Expected pads shape (2, M, 3), got {pads.shape}")

        n_tax = max(pads.shape[1], 1)
        desc = np.zeros(16, dtype=np.float32)
        fn_total = 0.0
        ft_total = 0.0
        ehf_total = 0.0
        cur_shear = np.zeros((2, 2), dtype=np.float32)

        for pad_idx in range(2):
            fx = pads[pad_idx, :, 0]
            fy = pads[pad_idx, :, 1]
            fz = np.maximum(pads[pad_idx, :, 2], 0.0)

            fn = float(np.sum(fz))
            area = float(np.sum(fz > self.taxel_contact_thresh_n)) / float(n_tax)

            if fn > 1e-4:
                cop_x = float(np.sum(fz * coords[:, 0]) / fn)
                cop_y = float(np.sum(fz * coords[:, 1]) / fn)
            else:
                cop_x, cop_y = 0.0, 0.0

            ftx = float(np.sum(fx))
            fty = float(np.sum(fy))
            cur_shear[pad_idx, 0] = ftx
            cur_shear[pad_idx, 1] = fty
            ft_norm = float(np.hypot(ftx, fty))
            if ft_norm > 1e-4:
                sin_th = fty / ft_norm
                cos_th = ftx / ft_norm
            else:
                sin_th, cos_th = 0.0, 1.0

            if frame.hf_vibration is not None:
                e_hf = float(frame.hf_vibration[pad_idx])
            elif self._prev_shear is not None:
                e_hf = float(np.linalg.norm(cur_shear[pad_idx] - self._prev_shear[pad_idx]))
            else:
                e_hf = 0.0

            offset = pad_idx * 8
            desc[offset : offset + 8] = np.array(
                [fn, area, cop_x, cop_y, ft_norm, sin_th, cos_th, e_hf],
                dtype=np.float32,
            )
            fn_total += fn
            ft_total += ft_norm
            ehf_total += e_hf

        self._prev_shear = cur_shear
        mode = self._classify_mode(fn_total, ft_total, ehf_total)
        return TactileDescriptor(
            vector=desc,
            mode=mode,
            normal_force_total=fn_total,
            shear_force_total=ft_total,
            hf_energy_total=ehf_total,
        )

    def _classify_mode(self, fn_total: float, ft_total: float, ehf_total: float) -> ContactMode:
        if fn_total < self.free_force_thresh_n:
            return ContactMode.FREE
        if ehf_total > self.slip_hf_thresh:
            return ContactMode.SLIP_TRANSITION
        if fn_total < self.stable_force_thresh_n:
            return ContactMode.APPROACH
        if ft_total / max(fn_total, 1e-4) > 0.85:
            return ContactMode.SLIP_TRANSITION
        return ContactMode.STABLE_CONTACT
