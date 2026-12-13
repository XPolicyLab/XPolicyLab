"""Dual-pad 3-axis taxel tactile array synthesizer for physics simulation."""

from __future__ import annotations

import math

import numpy as np

from tvwla.schemas.robot import TactileFrame
from tvwla.sim.objects import SimObject


class TactileArraySimulator:
    """Synthesizes 2-pad x 16-taxel x 3-axis tactile frames + high-frequency slip energy."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        gx, gy = np.meshgrid(np.linspace(-0.75, 0.75, 4), np.linspace(-0.75, 0.75, 4))
        self.pad_coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)

    def synthesize(
        self,
        sim_time_s: float,
        obj: SimObject,
        p_tcp: np.ndarray,
        grasped: bool,
        fn_total: float,
        slip_rate: float,
    ) -> TactileFrame:
        n_tax = self.pad_coords.shape[0]
        pads = np.zeros((2, n_tax, 3), dtype=np.float32)

        rel = p_tcp - obj.position - obj.com_offset
        cop_x = float(np.clip(-rel[0] / 0.025, -0.7, 0.7))
        cop_y = float(np.clip(-rel[2] / 0.025, -0.7, 0.7))
        radius_sq = 0.25 + 0.35 * (1.0 - obj.stiffness)

        dist_sq = (self.pad_coords[:, 0] - cop_x) ** 2 + (self.pad_coords[:, 1] - cop_y) ** 2
        weights = np.exp(-dist_sq / max(radius_sq, 0.08))
        weights = weights / (float(np.sum(weights)) + 1e-6)

        fn_per_pad = 0.5 * fn_total
        shear_mag = 0.5 * (obj.mass_kg * 9.81 if grasped else 0.25 * fn_total)
        shear_angle = -0.5 * math.pi + 0.15 * slip_rate

        for pad_i in range(2):
            noise = self.rng.normal(0.0, 0.004, size=(n_tax, 3))
            pads[pad_i, :, 0] = shear_mag * math.cos(shear_angle) * weights + noise[:, 0]
            pads[pad_i, :, 1] = shear_mag * math.sin(shear_angle) * weights + noise[:, 1]
            pads[pad_i, :, 2] = np.maximum(0.0, fn_per_pad * weights + noise[:, 2])

        hf_vib = np.array(
            [
                max(0.0, 0.02 + 0.85 * slip_rate + float(self.rng.normal(0.0, 0.01))),
                max(0.0, 0.02 + 0.85 * slip_rate + float(self.rng.normal(0.0, 0.01))),
            ],
            dtype=np.float32,
        )
        return TactileFrame(
            timestamp_s=sim_time_s,
            pads=pads,
            pad_coords=self.pad_coords,
            hf_vibration=hf_vib,
        )
