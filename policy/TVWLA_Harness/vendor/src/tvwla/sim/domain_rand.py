"""v6.5 Domain Randomization for independent Mini-TWM + Residual PPO training.

Randomizes physical and control factors in an independent simulation environment (completely separate from
RoboDojo layouts) so the <1M tactile kernel experiences realistic slip, miss-grasp, collision bumps,
eccentricity, actuator delay, gripper tracking error, and variable operation speeds across embodiments:

  * friction coefficient, mass, and center-of-mass (CoM) offset
  * grasp eccentricity & initial object pose / tilt
  * gripper tracking bias/noise & discrete control action delay
  * transient slip, miss-grasp, collision bump, and tilt disturbances
  * varying motion speeds and per-phase trajectory durations
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from tvwla.schemas.ipc import SE3Waypoint
from tvwla.schemas.state_core import GraspObjectState
from tvwla.sim.objects import SimObject, make_standard_object

DisturbanceMode = Literal["none", "slip", "miss_grasp", "collision_bump", "tilt"]


@dataclass
class DomainRandomizationConfig:
    """Ranges and event probabilities for independent-env ORL training."""

    friction_scale_range: Tuple[float, float] = (0.35, 1.35)
    mass_scale_range: Tuple[float, float] = (0.55, 1.85)
    com_offset_xy_m: float = 0.016
    grasp_eccentricity_xy_m: float = 0.014
    init_pos_xy_m: Tuple[float, float] = (0.06, 0.09)
    init_yaw_rad: float = 0.75
    init_tilt_deg: float = 12.0
    gripper_bias_range: Tuple[float, float] = (-0.05, 0.06)
    gripper_noise_std: float = 0.012
    action_delay_ticks_range: Tuple[int, int] = (0, 6)  # 0..12 ms at 500 Hz
    speed_scale_range: Tuple[float, float] = (0.70, 1.45)
    phase_jitter_frac: float = 0.20
    # Disturbance mixture (guarantees rich positive slip & anomaly coverage for Mini-TWM + PPO)
    disturbance_probs: Dict[DisturbanceMode, float] = field(
        default_factory=lambda: {
            "none": 0.35,
            "slip": 0.35,
            "collision_bump": 0.12,
            "tilt": 0.10,
            "miss_grasp": 0.08,
        }
    )


@dataclass
class DomainRandomizationSample:
    """Concrete randomized physics & control disturbance profile for one episode."""

    object_kind: str
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    com_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    grasp_eccentricity_xy: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    tilt_deg_offset: float = 0.0
    gripper_bias: float = 0.0
    gripper_noise_std: float = 0.0
    action_delay_ticks: int = 0
    speed_scale: float = 1.0
    phase_scales: Dict[str, float] = field(default_factory=dict)
    disturbance_mode: DisturbanceMode = "none"
    disturbance_time_s: float = 1.25
    slip_boost: float = 0.85
    collision_bump_n: float = 7.5


class DomainRandomizer:
    """Samples diverse randomized tabletop episodes for cross-embodiment Mini-TWM / PPO training."""

    OBJECT_KINDS: Tuple[str, ...] = ("sphere", "cylinder", "box", "sheet", "irregular_mouse")

    def __init__(self, cfg: Optional[DomainRandomizationConfig] = None) -> None:
        self.cfg = cfg or DomainRandomizationConfig()

    def sample_episode(
        self,
        rng: np.random.Generator,
        kind: Optional[str] = None,
        force_disturbance: Optional[DisturbanceMode] = None,
    ) -> Tuple[SimObject, DomainRandomizationSample]:
        c = self.cfg
        obj_kind = kind or str(self.OBJECT_KINDS[int(rng.integers(0, len(self.OBJECT_KINDS)))])
        obj = make_standard_object(obj_kind, rng=rng, hard_case=False)

        # 1. Randomize initial pose, friction, mass, and CoM eccentricity
        obj.position[0] = float(0.42 + rng.uniform(-c.init_pos_xy_m[0], c.init_pos_xy_m[0]))
        obj.position[1] = float(rng.uniform(-c.init_pos_xy_m[1], c.init_pos_xy_m[1]))
        obj.yaw_rad = float(rng.uniform(-c.init_yaw_rad, c.init_yaw_rad))

        f_scale = float(rng.uniform(*c.friction_scale_range))
        m_scale = float(rng.uniform(*c.mass_scale_range))
        obj.friction_prior = float(np.clip(obj.friction_prior * f_scale, 0.08, 0.98))
        obj.weight_level = float(np.clip(obj.weight_level * m_scale, 0.05, 0.98))

        com_offset = np.array(
            [float(rng.uniform(-c.com_offset_xy_m, c.com_offset_xy_m)),
             float(rng.uniform(-c.com_offset_xy_m, c.com_offset_xy_m)),
             0.0],
            dtype=np.float64,
        )
        obj.com_offset = com_offset

        # 2. Disturbance mode selection
        if force_disturbance is not None:
            mode: DisturbanceMode = force_disturbance
        else:
            modes = list(c.disturbance_probs.keys())
            probs = np.array([max(0.0, float(c.disturbance_probs[m])) for m in modes], dtype=np.float64)
            probs = probs / max(float(probs.sum()), 1e-8)
            mode = modes[int(rng.choice(len(modes), p=probs))]

        tilt_off = 0.0
        if mode == "tilt":
            tilt_off = float(rng.uniform(5.0, c.init_tilt_deg))
            obj.dorsal_slope_deg = float(obj.dorsal_slope_deg + tilt_off)
        elif mode == "slip":
            # Make lifting marginal unless residual corrects contact force / grip / centering
            obj.friction_prior = float(min(obj.friction_prior, rng.uniform(0.12, 0.28)))
            obj.hard_case = True

        # 3. Grasp eccentricity, gripper tracking error, action delay, speed & phase duration scaling
        ecc = np.array(
            [float(rng.uniform(-c.grasp_eccentricity_xy_m, c.grasp_eccentricity_xy_m)),
             float(rng.uniform(-c.grasp_eccentricity_xy_m, c.grasp_eccentricity_xy_m))],
            dtype=np.float64,
        )
        delay_lo, delay_hi = c.action_delay_ticks_range
        delay = int(rng.integers(delay_lo, max(delay_lo + 1, delay_hi + 1)))
        speed = float(rng.uniform(*c.speed_scale_range))
        phase_scales = {
            ph: float(np.clip(1.0 + rng.uniform(-c.phase_jitter_frac, c.phase_jitter_frac), 0.65, 1.45))
            for ph in ("approach", "pregrasp", "grasp", "lift", "move", "release", "retract", "push")
        }

        sample = DomainRandomizationSample(
            object_kind=obj_kind,
            friction_scale=f_scale,
            mass_scale=m_scale,
            com_offset=com_offset,
            grasp_eccentricity_xy=ecc,
            tilt_deg_offset=tilt_off,
            gripper_bias=float(rng.uniform(*c.gripper_bias_range)),
            gripper_noise_std=float(rng.uniform(0.0, c.gripper_noise_std)),
            action_delay_ticks=delay,
            speed_scale=speed,
            phase_scales=phase_scales,
            disturbance_mode=mode,
            disturbance_time_s=float(rng.uniform(1.05, 1.45) / max(speed, 0.5)),
            slip_boost=float(rng.uniform(0.65, 1.25)),
            collision_bump_n=float(rng.uniform(5.0, 10.0)),
        )
        return obj, sample

    @staticmethod
    def apply_grasp_eccentricity(o_grasp: GraspObjectState, sample: DomainRandomizationSample) -> GraspObjectState:
        """Perturb perceived grasp target slightly off-center to train slip / eccentricity recovery."""
        p = list(o_grasp.p_obj)
        p[0] += float(sample.grasp_eccentricity_xy[0])
        p[1] += float(sample.grasp_eccentricity_xy[1])
        return o_grasp.model_copy(update={"p_obj": p})

    @staticmethod
    def randomize_waypoints(
        waypoints: List[SE3Waypoint], sample: DomainRandomizationSample
    ) -> List[SE3Waypoint]:
        """Scale overall trajectory speed and per-phase durations without changing geometry."""
        if not waypoints:
            return []
        wps = sorted(waypoints, key=lambda w: w.t_sec)
        out: List[SE3Waypoint] = [wps[0]]
        t_acc = wps[0].t_sec
        inv_speed = 1.0 / max(sample.speed_scale, 0.25)
        for prev, cur in zip(wps[:-1], wps[1:]):
            dt = max(cur.t_sec - prev.t_sec, 1e-3)
            p_scale = sample.phase_scales.get(cur.phase, 1.0)
            t_acc += dt * inv_speed * p_scale
            out.append(
                SE3Waypoint(
                    t_sec=t_acc,
                    position=cur.position.copy(),
                    rotation=cur.rotation.copy(),
                    grip_width=cur.grip_width,
                    nominal_force=cur.nominal_force,
                    phase=cur.phase,
                    check_contact=cur.check_contact,
                    check_arrival=cur.check_arrival,
                )
            )
        return out
