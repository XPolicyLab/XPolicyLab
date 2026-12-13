"""Contact mechanics, shape grasp quality, Coulomb slip cone, and push-align physics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from tvwla.sim.objects import SimObject


@dataclass
class ContactState:
    grasped: bool = False
    slip_accum: float = 0.0


class ContactPhysicsModel:
    """Physically grounded dual-finger contact, capture, slip, and push dynamics."""

    MAX_GRIP_OPEN_M = 0.095

    def step(
        self,
        obj: SimObject,
        state: ContactState,
        p_tcp: np.ndarray,
        R_tcp: np.ndarray,
        grip_pos: float,
        force_cmd: float,
        dt_rt: float,
        injected_miss_grasp: bool = False,
        injected_overload_n: float = 0.0,
    ) -> Tuple[float, float]:
        """Advance contact physics; returns (total_normal_force_n, slip_rate)."""
        if injected_miss_grasp:
            state.grasped = False
            obj.position[2] = max(0.5 * obj.dims[2], obj.position[2] - 0.5 * dt_rt)
            return 0.0, 0.0

        rel = p_tcp - obj.position
        approach_vec = -R_tcp[:, 2]
        vertical_cos = float(np.clip(-approach_vec[2], -1.0, 1.0))
        tilt_from_vert_deg = math.degrees(math.acos(max(0.0, vertical_cos)))

        finger_axis = R_tcp[:, 1]
        cos_align = abs(float(np.dot(finger_axis[:2], obj.main_axis[:2])))
        eff_width = float(obj.dims[0] * cos_align + obj.dims[1] * (1.0 - cos_align))
        grip_width_m = grip_pos * self.MAX_GRIP_OPEN_M

        # Push interaction when closed fingers press laterally against tabletop object
        if not state.grasped and grip_pos < 0.25:
            dist_xy = float(np.linalg.norm(rel[:2]))
            if dist_xy < 0.55 * max(obj.dims[0], obj.dims[1]) + 0.02 and abs(rel[2]) < obj.dims[2] + 0.03:
                push_dir = obj.position[:2] - p_tcp[:2]
                norm_p = float(np.linalg.norm(push_dir))
                if norm_p > 1e-4:
                    obj.position[:2] += (push_dir / norm_p) * min(0.002, 0.12 * dt_rt)
                    obj.near_edge = False
                    obj.yaw_rad *= max(0.0, 1.0 - 1.5 * dt_rt)
                return 2.2 + 2.5 * force_cmd, 0.08

        xy_err = float(np.linalg.norm(rel[:2] - obj.com_offset[:2]))
        z_err = abs(float(rel[2]))
        in_envelope = xy_err < 0.038 + 0.25 * eff_width and z_err < 0.045 + 0.55 * obj.dims[2]
        q_geom = self._shape_grasp_quality(obj, tilt_from_vert_deg, xy_err, z_err, grip_width_m)

        penetration = eff_width - grip_width_m
        contact_active = in_envelope and (penetration > -0.004) and q_geom > 0.12

        if not contact_active:
            if state.grasped and (grip_pos > 0.72 or not in_envelope):
                state.grasped = False
            if not state.grasped:
                obj.position[2] = max(0.5 * obj.dims[2], obj.position[2] - 0.8 * dt_rt)
            return 0.0, 0.0

        k_contact = 120.0 + 260.0 * obj.stiffness
        fn_raw = max(0.0, penetration + 0.004) * k_contact * (0.45 + 1.25 * force_cmd) * q_geom
        fn_total = float(np.clip(fn_raw, 0.0, 26.0)) + injected_overload_n

        gravity_load = obj.mass_kg * 9.81
        peel_penalty = 1.0 + 18.0 * xy_err + (0.65 if obj.hard_case else 0.0)
        required_fn = (gravity_load * peel_penalty) / max(2.0 * obj.mu_friction * max(q_geom, 0.15), 0.08)

        is_lifting = p_tcp[2] > (0.5 * obj.dims[2] + 0.025)
        if fn_total >= 1.8 and q_geom >= 0.42 and grip_pos < 0.80:
            state.grasped = True

        slip_rate = 0.0
        if state.grasped:
            if grip_pos > 0.78:
                state.grasped = False
                return 0.3, 0.0
            if is_lifting and fn_total < required_fn:
                deficit = (required_fn - fn_total) / max(required_fn, 1.0)
                slip_rate = float(np.clip(0.35 + 1.4 * deficit, 0.0, 2.0))
                state.slip_accum += slip_rate * dt_rt
                obj.position[2] = max(0.5 * obj.dims[2], p_tcp[2] - 0.04 * state.slip_accum)
                if state.slip_accum > 0.24:
                    state.grasped = False
                    fn_total *= 0.12
            else:
                state.slip_accum = max(0.0, state.slip_accum - 0.6 * dt_rt)
                obj.position = p_tcp.copy()
                obj.position[2] = max(0.5 * obj.dims[2], obj.position[2])
        else:
            if fn_total > 0.5 and q_geom < 0.45:
                slip_rate = 0.65
            obj.position[2] = max(0.5 * obj.dims[2], obj.position[2] - 0.8 * dt_rt)

        return fn_total, slip_rate

    @staticmethod
    def _shape_grasp_quality(
        obj: SimObject,
        tilt_from_vert_deg: float,
        xy_err: float,
        z_err: float,
        grip_width_m: float,
    ) -> float:
        center_score = math.exp(-((xy_err / 0.032) ** 2)) * math.exp(-((z_err / 0.045) ** 2))
        if obj.shape_id == 4:
            if tilt_from_vert_deg < 8.0:
                return 0.22 * center_score
            angle_score = math.exp(-((abs(tilt_from_vert_deg - obj.dorsal_slope_deg) / 14.0) ** 2))
            return float(np.clip(angle_score * center_score, 0.0, 1.0))
        if obj.shape_id == 3:
            if grip_width_m > 0.034:
                return 0.10 * center_score
            return float(np.clip(0.95 * center_score, 0.0, 1.0))
        if obj.shape_id == 1 and obj.dims[2] > 0.13:
            return float(np.clip((0.96 if tilt_from_vert_deg >= 35.0 else 0.32) * center_score, 0.0, 1.0))
        angle_score = 1.0 if tilt_from_vert_deg < 45.0 else 0.75
        return float(np.clip(angle_score * center_score, 0.0, 1.0))
