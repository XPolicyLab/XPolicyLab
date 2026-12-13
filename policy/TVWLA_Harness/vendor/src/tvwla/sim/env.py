"""Physics-tactile tabletop simulator implementing RobotInterface."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional, Protocol

import numpy as np

from tvwla.embodiment.harness_base import HarnessBase
from tvwla.schemas.robot import ControlOutput, RobotFeedback
from tvwla.sim.camera import CameraModel, SceneRenderer
from tvwla.sim.contact_physics import ContactPhysicsModel, ContactState
from tvwla.sim.domain_rand import DomainRandomizationSample
from tvwla.sim.objects import SimObject, make_standard_object
from tvwla.sim.tactile_sensor import TactileArraySimulator


class RobotInterface(Protocol):
    """Hardware-agnostic interface satisfied by both PhysicsTactileSim and real drivers."""

    @property
    def harness(self) -> HarnessBase: ...

    @property
    def camera(self) -> CameraModel: ...

    def get_feedback(self) -> RobotFeedback: ...

    def apply_control(self, cmd: ControlOutput, dt_rt: float) -> RobotFeedback: ...

    def observe_tcp_in_camera(self, noise_std_m: float = 0.0003) -> np.ndarray: ...

    def capture_rgb(self) -> np.ndarray: ...

    def move_to_joints_blocking(self, q_target: np.ndarray) -> None: ...


class PhysicsTactileSim:
    """URDF-driven articulated robot composing ContactPhysicsModel and TactileArraySimulator."""

    def __init__(
        self,
        harness: HarnessBase,
        target_object: Optional[SimObject] = None,
        seed: int = 42,
        scene_objects: Optional[List[SimObject]] = None,
    ) -> None:
        self._harness = harness
        self._camera = CameraModel()
        self._renderer = SceneRenderer()
        self.rng = np.random.default_rng(seed)
        self._contact_model = ContactPhysicsModel()
        self._tactile_sim = TactileArraySimulator(self.rng)
        self._contact_state = ContactState()

        if scene_objects:
            self.objects: List[SimObject] = list(scene_objects)
            self.obj: SimObject = self.objects[0]
        else:
            self.obj = target_object or make_standard_object("box", rng=self.rng)
            self.objects = [self.obj]
        self.sim_time_s: float = 0.0
        self.q = harness.home_q.copy()
        self.dq = np.zeros(harness.dof, dtype=np.float64)
        self.tau = np.zeros(harness.dof, dtype=np.float64)
        self.grip_pos: float = 1.0
        self.grip_vel: float = 0.0
        self.force_cmd: float = 0.2
        self.estop: bool = False
        self.injected_miss_grasp: bool = False
        self.injected_timeout: bool = False
        self.injected_overload_n: float = 0.0
        # v6.5 optional domain randomization profile (None = deterministic baseline behavior)
        self.dr_sample: Optional[DomainRandomizationSample] = None
        self._cmd_delay_queue: Deque[ControlOutput] = deque()
        self._last_tactile = self._tactile_sim.synthesize(0.0, self.obj, np.zeros(3), False, 0.0, 0.0)
        self.reset(scene_objects=self.objects)

    @property
    def harness(self) -> HarnessBase:
        return self._harness

    @property
    def camera(self) -> CameraModel:
        return self._camera

    @property
    def grasped(self) -> bool:
        return self._contact_state.grasped

    @grasped.setter
    def grasped(self, value: bool) -> None:
        self._contact_state.grasped = bool(value)

    def reset(
        self,
        obj: Optional[SimObject] = None,
        dr_sample: Optional[DomainRandomizationSample] = None,
        scene_objects: Optional[List[SimObject]] = None,
    ) -> RobotFeedback:
        if scene_objects is not None and len(scene_objects) > 0:
            self.objects = list(scene_objects)
            self.obj = self.objects[0]
        elif obj is not None:
            self.obj = obj
            self.objects = [self.obj]
        # P2-04: Always assign dr_sample unconditionally so plain reset() clears prior episode randomization!
        self.dr_sample = dr_sample
        self.sim_time_s = 0.0
        self.q = self._harness.home_q.copy()
        self.dq = np.zeros(self._harness.dof, dtype=np.float64)
        self.tau = np.zeros(self._harness.dof, dtype=np.float64)
        self.grip_pos = 1.0
        self.grip_vel = 0.0
        self.force_cmd = 0.2
        self.estop = False
        self._contact_state = ContactState()
        self._cmd_delay_queue.clear()
        p_tcp, _ = self._harness.fk(self.q)
        self._last_tactile = self._tactile_sim.synthesize(0.0, self.obj, p_tcp, False, 0.0, 0.0)
        return self.get_feedback()

    def move_to_joints_blocking(self, q_target: np.ndarray) -> None:
        self.q = np.clip(np.asarray(q_target, dtype=np.float64), self._harness.q_lower, self._harness.q_upper)
        self.dq = np.zeros(self._harness.dof, dtype=np.float64)
        self.sim_time_s += 0.02

    def observe_tcp_in_camera(self, noise_std_m: float = 0.0003) -> np.ndarray:
        p_tcp, _ = self._harness.fk(self.q)
        return self._camera.base_to_cam_true(p_tcp, noise_std_m=noise_std_m)

    def capture_rgb(self) -> np.ndarray:
        p_tcp, _ = self._harness.fk(self.q)
        return self._renderer.render(self._camera, self.obj, p_tcp)

    def capture_wrist_rgb(self) -> np.ndarray:
        p_tcp, R_tcp = self._harness.fk(self.q)
        return self._renderer.render_wrist(p_tcp, R_tcp, self.objects)

    def get_feedback(self) -> RobotFeedback:
        ts = self.sim_time_s - 0.5 if self.injected_timeout else self.sim_time_s
        return RobotFeedback(
            timestamp_s=ts,
            q=self.q.copy(),
            dq=self.dq.copy(),
            tau=self.tau.copy(),
            grip_pos=float(self.grip_pos),
            grip_vel=float(self.grip_vel),
            tactile=self._last_tactile,
            estop=self.estop,
            object_lifted=bool(self.grasped and self.obj.position[2] > 0.5 * self.obj.dims[2] + 0.045),
            object_height_m=float(self.obj.position[2]),
            extra={"sim_time_s": self.sim_time_s, "object_pos": self.obj.position.copy()},
        )

    def apply_control(self, cmd: ControlOutput, dt_rt: float) -> RobotFeedback:
        self.sim_time_s += dt_rt
        dr = self.dr_sample
        eff_cmd = cmd
        if dr is not None and dr.action_delay_ticks > 0:
            self._cmd_delay_queue.append(cmd)
            if len(self._cmd_delay_queue) > dr.action_delay_ticks:
                eff_cmd = self._cmd_delay_queue.popleft()
            else:
                eff_cmd = ControlOutput(
                    q_des=self.q.copy(),
                    dq_des=np.zeros_like(self.dq),
                    grip_des=float(self.grip_pos),
                    force_des=float(self.force_cmd),
                )

        if not self.estop:
            self.dq = eff_cmd.dq_des.copy()
            self.q = np.clip(self.q + self.dq * dt_rt, self._harness.q_lower, self._harness.q_upper)
            prev_grip = self.grip_pos
            grip_target = eff_cmd.grip_des
            if dr is not None:
                grip_target = float(
                    np.clip(
                        grip_target + dr.gripper_bias + self.rng.normal(0.0, dr.gripper_noise_std),
                        0.0,
                        1.0,
                    )
                )
            grip_step = np.clip(grip_target - self.grip_pos, -1.8 * dt_rt, 1.8 * dt_rt)
            self.grip_pos = float(np.clip(self.grip_pos + grip_step, 0.0, 1.0))
            self.grip_vel = (self.grip_pos - prev_grip) / max(dt_rt, 1e-5)
            self.force_cmd = float(np.clip(eff_cmd.force_des, 0.0, 1.0))

        miss_flag = self.injected_miss_grasp or (dr is not None and dr.disturbance_mode == "miss_grasp")
        overload_n = self.injected_overload_n
        if dr is not None and dr.disturbance_mode == "collision_bump":
            if dr.disturbance_time_s <= self.sim_time_s <= dr.disturbance_time_s + 0.08:
                overload_n += dr.collision_bump_n

        p_tcp, R_tcp, J = self._harness.fk_and_jacobian(self.q)
        fn_total, slip_rate = self._contact_model.step(
            obj=self.obj,
            state=self._contact_state,
            p_tcp=p_tcp,
            R_tcp=R_tcp,
            grip_pos=self.grip_pos,
            force_cmd=self.force_cmd,
            dt_rt=dt_rt,
            injected_miss_grasp=miss_flag,
            injected_overload_n=overload_n,
        )
        if dr is not None and dr.disturbance_mode == "slip" and self.grasped:
            if dr.disturbance_time_s <= self.sim_time_s <= dr.disturbance_time_s + 0.18:
                # Transient slip disturbance: drops effective friction / injects realistic slip rate
                slip_rate = max(slip_rate, float(dr.slip_boost))
                fn_total = max(0.8, fn_total * 0.72)

        self._last_tactile = self._tactile_sim.synthesize(
            self.sim_time_s, self.obj, p_tcp, self.grasped, fn_total, slip_rate
        )

        payload_kg = self.obj.mass_kg if self.grasped else 0.0
        wrench_ext = np.array([0.0, 0.0, -(0.2 + payload_kg) * 9.81, 0.0, 0.0, 0.0])
        self.tau = -(J.T @ wrench_ext) + 0.8 * self.dq
        return self.get_feedback()
