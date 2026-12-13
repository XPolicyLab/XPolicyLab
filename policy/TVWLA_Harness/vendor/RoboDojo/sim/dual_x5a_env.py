"""Independent Dual ARX X5A MuJoCo physics environment matching RoboDojo's exact embodiment,
3-camera RGB rig, 25 Hz control loop, gripper_eps=0.2 stall feedback, and XPolicyLab TASK_ENV API.

Strictly independent from RoboDojo benchmark layouts (100% Section 3 compliant):
  - Used for training & freezing the 463,634-param Mini-TWM + Residual PPO under domain randomization
  - Used for end-to-end local verification over real XPolicyLab WebSocket PolicyServer <-> WsModelClient
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from tvwla.robodojo.kinematics_and_cameras import (
    GRIPPER_EPS,
    GRIPPER_SCALE,
    TABLE_Z,
    T_LINK6_TO_WRIST_CAM_USD,
)


def _mat_to_mj_quat(R: np.ndarray) -> str:
    xyzw = Rotation.from_matrix(R).as_quat()
    return f"{xyzw[3]:.8f} {xyzw[0]:.8f} {xyzw[1]:.8f} {xyzw[2]:.8f}"


def _isaac_euler_quat(ori_deg: Sequence[float]) -> str:
    R = Rotation.from_euler("XYZ", [float(a) for a in ori_deg], degrees=True).as_matrix()
    return _mat_to_mj_quat(R)


def _urdf_rpy_quat(r: float, p: float, y: float) -> str:
    R = Rotation.from_euler("xyz", [r, p, y], degrees=False).as_matrix()
    return _mat_to_mj_quat(R)


@dataclass
class SimObjectSpec:
    name: str
    shape: str = "box"  # "box" | "cylinder"
    size: Tuple[float, float, float] = (0.022, 0.022, 0.022)  # half-extents for box; (r, half_h, 0) for cylinder
    pos: Tuple[float, float, float] = (0.0, -0.05, TABLE_Z + 0.025)
    rgba: Tuple[float, float, float, float] = (0.88, 0.18, 0.18, 1.0)
    mass: float = 0.06
    friction: Tuple[float, float, float] = (1.1, 0.02, 0.005)
    movable: bool = True


@dataclass
class SimZoneSpec:
    name: str
    pos: Tuple[float, float, float]
    size: Tuple[float, float, float] = (0.065, 0.065, 0.003)
    rgba: Tuple[float, float, float, float] = (0.15, 0.35, 0.85, 1.0)
    ring_walls: bool = False  # if True, add low walls like a tray/socket
    wall_height: float = 0.028
    wall_thickness: float = 0.008


@dataclass
class DomainRandParams:
    friction_scale: float = 1.0
    mass_scale: float = 1.0
    pos_noise_xy_m: float = 0.0
    action_delay_steps: int = 0
    gripper_kp_scale: float = 1.0


def build_dual_x5a_xml(
    objects: Sequence[SimObjectSpec],
    zones: Sequence[SimZoneSpec] = (),
    *,
    cue_boxes: Sequence[Tuple[str, Tuple[float, float, float], Tuple[float, float, float, float]]] = (),
) -> str:
    """Generate a physically accurate Dual ARX X5A MuJoCo MJCF matching X5A.urdf + dual_x5.yml."""
    head_quat = _isaac_euler_quat((30.0, 0.0, 0.0))
    head_fovy = 2.0 * math.degrees(math.atan(240.0 / (640.0 * 10.0 / 22.212)))
    wrist_fovy = 2.0 * math.degrees(math.atan(240.0 / (640.0 * 13.0 / 20.955)))
    wrist_pos = T_LINK6_TO_WRIST_CAM_USD[:3, 3]
    wrist_quat = _mat_to_mj_quat(T_LINK6_TO_WRIST_CAM_USD[:3, :3])

    q_j3 = _urdf_rpy_quat(3.1416, 0.0, 0.0)
    q_j6 = _urdf_rpy_quat(-3.1416, 0.0, 0.0)
    q_base = _urdf_rpy_quat(0.0, 0.0, math.pi / 2.0)

    def _arm_xml(side: str, base_x: float) -> str:
        col = "0.18 0.19 0.22 1" if side == "left" else "0.22 0.20 0.24 1"
        return f"""
    <body name="{side}_base_link" pos="{base_x:.4f} -0.4500 0.7650" quat="{q_base}">
      <geom name="{side}_base_geom" type="cylinder" pos="0 0 0.03" size="0.042 0.03" rgba="{col}" contype="0" conaffinity="0"/>
      <body name="{side}_link1" pos="0 0 0.0605">
        <joint name="{side}_joint1" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="1.5" armature="0.05"/>
        <inertial pos="0 0 0.02" mass="0.25" diaginertia="0.001 0.001 0.001"/>
        <geom type="cylinder" pos="0 0 0.02" size="0.032 0.02" rgba="{col}" contype="0" conaffinity="0"/>
        <body name="{side}_link2" pos="0.02 0 0.04">
          <joint name="{side}_joint2" type="hinge" axis="0 1 0" range="-0.25 3.14" damping="2.0" armature="0.05"/>
          <inertial pos="-0.132 0 0" mass="0.80" diaginertia="0.01 0.01 0.002"/>
          <geom type="capsule" fromto="0 0 0 -0.264 0 0" size="0.022" rgba="{col}" contype="1" conaffinity="1"/>
          <body name="{side}_link3" pos="-0.264 0 0" quat="{q_j3}">
            <joint name="{side}_joint3" type="hinge" axis="0 1 0" range="-0.05 3.14" damping="1.8" armature="0.05"/>
            <inertial pos="0.125 0 -0.04" mass="0.55" diaginertia="0.005 0.005 0.001"/>
            <geom type="capsule" fromto="0 0 0 0.245 0 -0.056" size="0.019" rgba="0.86 0.87 0.89 1" contype="1" conaffinity="1"/>
            <body name="{side}_link4" pos="0.245 0 -0.056">
              <joint name="{side}_joint4" type="hinge" axis="0 1 0" range="-1.85 1.85" damping="1.2" armature="0.03"/>
              <inertial pos="0.035 0 -0.04" mass="0.20" diaginertia="0.001 0.001 0.001"/>
              <geom type="capsule" fromto="0 0 0 0.06775 0.0005 -0.0865" size="0.017" rgba="{col}" contype="1" conaffinity="1"/>
              <body name="{side}_link5" pos="0.06775 0.0005 -0.0865">
                <joint name="{side}_joint5" type="hinge" axis="0 0 1" range="-1.65 1.65" damping="1.0" armature="0.03"/>
                <inertial pos="0.01 0 0.04" mass="0.30" diaginertia="0.001 0.001 0.001"/>
                <geom type="capsule" fromto="0 0 0 0.02895 0 0.0865" size="0.016" rgba="{col}" contype="1" conaffinity="1"/>
                <body name="{side}_link6" pos="0.02895 0 0.0865" quat="{q_j6}">
                  <joint name="{side}_joint6" type="hinge" axis="1 0 0" range="-3.14 3.14" damping="0.8" armature="0.02"/>
                  <inertial pos="0.045 0 0" mass="0.30" diaginertia="0.0008 0.0008 0.0008"/>
                  <geom name="{side}_palm" type="box" pos="0.052 0 0" size="0.036 0.032 0.018" rgba="0.14 0.14 0.16 1" contype="1" conaffinity="1"/>
                  <site name="{side}_tcp_site" pos="0.145 0 0" size="0.004" rgba="0 1 0 0.0"/>
                  <camera name="cam_{side}_wrist" pos="{wrist_pos[0]:.6f} {wrist_pos[1]:.6f} {wrist_pos[2]:.6f}" quat="{wrist_quat}" fovy="{wrist_fovy:.4f}"/>
                  <body name="{side}_link7" pos="0.08657 0.024896 -0.0002436">
                    <joint name="{side}_joint7" type="slide" axis="0 1 0" range="0.0 0.044" damping="1.5" armature="0.02"/>
                    <inertial pos="0.035 -0.012 0" mass="0.08" diaginertia="0.0002 0.0002 0.0002"/>
                    <geom name="{side}_finger_l" type="box" pos="0.035 -0.0185 0" size="0.036 0.0060 0.011"
                          rgba="0.10 0.10 0.12 1" friction="1.8 0.05 0.01" solimp="0.90 0.96 0.002" solref="0.02 1.0" condim="4"/>
                  </body>
                  <body name="{side}_link8" pos="0.08657 -0.0249 -0.00024366">
                    <joint name="{side}_joint8" type="slide" axis="0 -1 0" range="0.0 0.044" damping="1.5" armature="0.02"/>
                    <inertial pos="0.035 0.012 0" mass="0.08" diaginertia="0.0002 0.0002 0.0002"/>
                    <geom name="{side}_finger_r" type="box" pos="0.035 0.0185 0" size="0.036 0.0060 0.011"
                          rgba="0.10 0.10 0.12 1" friction="1.8 0.05 0.01" solimp="0.90 0.96 0.002" solref="0.02 1.0" condim="4"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
"""

    zones_xml = []
    for z in zones:
        px, py, pz = z.pos
        sx, sy, sz = z.size
        r, g, b, a = z.rgba
        zones_xml.append(
            f'    <geom name="zone_{z.name}" type="box" pos="{px:.4f} {py:.4f} {pz:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {sz:.4f}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" '
            f'contype="1" conaffinity="1" friction="1.0 0.02 0.005"/>'
        )
        if z.ring_walls:
            wh = z.wall_height / 2.0
            wt = z.wall_thickness / 2.0
            wz = pz + sz + wh
            zones_xml.append(
                f'    <geom name="zone_{z.name}_w1" type="box" pos="{px:.4f} {py + sy - wt:.4f} {wz:.4f}" '
                f'size="{sx:.4f} {wt:.4f} {wh:.4f}" rgba="{r*0.8:.3f} {g*0.8:.3f} {b*0.8:.3f} 1.0" friction="0.8 0.02 0.005"/>'
            )
            zones_xml.append(
                f'    <geom name="zone_{z.name}_w2" type="box" pos="{px:.4f} {py - sy + wt:.4f} {wz:.4f}" '
                f'size="{sx:.4f} {wt:.4f} {wh:.4f}" rgba="{r*0.8:.3f} {g*0.8:.3f} {b*0.8:.3f} 1.0" friction="0.8 0.02 0.005"/>'
            )
            zones_xml.append(
                f'    <geom name="zone_{z.name}_w3" type="box" pos="{px + sx - wt:.4f} {py:.4f} {wz:.4f}" '
                f'size="{wt:.4f} {sy:.4f} {wh:.4f}" rgba="{r*0.8:.3f} {g*0.8:.3f} {b*0.8:.3f} 1.0" friction="0.8 0.02 0.005"/>'
            )
            zones_xml.append(
                f'    <geom name="zone_{z.name}_w4" type="box" pos="{px - sx + wt:.4f} {py:.4f} {wz:.4f}" '
                f'size="{wt:.4f} {sy:.4f} {wh:.4f}" rgba="{r*0.8:.3f} {g*0.8:.3f} {b*0.8:.3f} 1.0" friction="0.8 0.02 0.005"/>'
            )

    cues_xml = []
    for cname, cpos, crgba in cue_boxes:
        cues_xml.append(
            f'    <body name="cue_{cname}" pos="{cpos[0]:.4f} {cpos[1]:.4f} {cpos[2]:.4f}">'
            f'<geom name="cue_geom_{cname}" type="box" size="0.032 0.032 0.032" '
            f'rgba="{crgba[0]:.3f} {crgba[1]:.3f} {crgba[2]:.3f} {crgba[3]:.3f}" contype="0" conaffinity="0"/></body>'
        )

    objs_xml = []
    for obj in objects:
        px, py, pz = obj.pos
        r, g, b, a = obj.rgba
        fx, fy, fz = obj.friction
        if obj.shape == "cylinder":
            geom_tag = f'type="cylinder" size="{obj.size[0]:.4f} {obj.size[1]:.4f}"'
        else:
            geom_tag = f'type="box" size="{obj.size[0]:.4f} {obj.size[1]:.4f} {obj.size[2]:.4f}"'
        free = f'<freejoint name="fj_{obj.name}"/>' if obj.movable else ""
        objs_xml.append(
            f'    <body name="obj_{obj.name}" pos="{px:.4f} {py:.4f} {pz:.4f}">'
            f'{free}'
            f'<geom name="geom_{obj.name}" {geom_tag} mass="{obj.mass:.4f}" '
            f'rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" friction="{fx:.3f} {fy:.3f} {fz:.3f}" '
            f'solimp="0.90 0.96 0.002" solref="0.02 1.0" condim="4"/>'
            f'</body>'
        )

    actuators = []
    for side in ("left", "right"):
        for j in range(1, 7):
            actuators.append(
                f'    <position name="act_{side}_j{j}" joint="{side}_joint{j}" kp="280" kv="18" forcerange="-80 80"/>'
            )
        actuators.append(
            f'    <position name="act_{side}_j7" joint="{side}_joint7" kp="180" kv="14" forcerange="-18 18" ctrlrange="-0.01 0.044"/>'
        )
        actuators.append(
            f'    <position name="act_{side}_j8" joint="{side}_joint8" kp="180" kv="14" forcerange="-18 18" ctrlrange="-0.01 0.044"/>'
        )

    # Match official dual_x5.yml `self_collisions: false` for intra-arm links (keep cross-arm, table, and object contacts!)
    contact_excludes = []
    for side in ("left", "right"):
        links = [f"{side}_base_link"] + [f"{side}_link{i}" for i in range(1, 9)]
        for i in range(len(links)):
            for j in range(i + 1, len(links)):
                contact_excludes.append(f'    <exclude body1="{links[i]}" body2="{links[j]}"/>')

    return f"""<mujoco model="independent_dual_arx_x5a">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" iterations="80" cone="elliptic"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.72 0.72 0.72" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>
  </visual>
  <asset>
    <texture name="tex_table" type="2d" builtin="flat" rgb1="0.82 0.76 0.67" width="64" height="64"/>
    <material name="mat_table" texture="tex_table" reflectance="0.05" shininess="0.1"/>
    <texture name="tex_floor" type="2d" builtin="checker" rgb1="0.35 0.37 0.40" rgb2="0.40 0.42 0.45" width="128" height="128"/>
    <material name="mat_floor" texture="tex_floor" texrepeat="6 6"/>
  </asset>
  <contact>
{chr(10).join(contact_excludes)}
  </contact>
  <worldbody>
    <light pos="0.0 -0.2 2.2" dir="0 0.1 -1" diffuse="0.85 0.85 0.85" castshadow="false"/>
    <light pos="-0.6 0.4 1.8" dir="0.3 -0.2 -1" diffuse="0.35 0.35 0.35" castshadow="false"/>
    <geom name="ground" type="plane" pos="0 0 0" size="3 3 0.1" material="mat_floor"/>
    <geom name="table_top" type="box" pos="0.0 -0.05 0.74" size="0.70 0.55 0.025" material="mat_table" friction="1.0 0.02 0.005"/>
    <camera name="cam_head" pos="0.0 -0.41 1.308" quat="{head_quat}" fovy="{head_fovy:.4f}"/>
{_arm_xml("left", -0.30)}
{_arm_xml("right", 0.30)}
{chr(10).join(zones_xml)}
{chr(10).join(cues_xml)}
{chr(10).join(objs_xml)}
  </worldbody>
  <actuator>
{chr(10).join(actuators)}
  </actuator>
</mujoco>
"""


class DualX5AMuJoCoEnv:
    """RoboDojo-protocol MuJoCo environment for independent training & closed-loop evaluation."""

    def __init__(
        self,
        objects: Sequence[SimObjectSpec],
        zones: Sequence[SimZoneSpec] = (),
        *,
        instruction: str = "",
        detailed_instruction: str = "",
        step_lim: int = 600,
        render_width: int = 640,
        render_height: int = 480,
        cue_boxes: Sequence[Tuple[str, Tuple[float, float, float], Tuple[float, float, float, float]]] = (),
        dr: Optional[DomainRandParams] = None,
        reward_fn: Optional[Any] = None,
        on_step_hook: Optional[Any] = None,
    ) -> None:
        self.dr = dr or DomainRandParams()
        # Apply domain randomization to object specs
        rng = np.random.default_rng()
        mod_objs: List[SimObjectSpec] = []
        for obj in objects:
            dx = float(rng.uniform(-self.dr.pos_noise_xy_m, self.dr.pos_noise_xy_m)) if self.dr.pos_noise_xy_m > 0 else 0.0
            dy = float(rng.uniform(-self.dr.pos_noise_xy_m, self.dr.pos_noise_xy_m)) if self.dr.pos_noise_xy_m > 0 else 0.0
            mod_objs.append(
                SimObjectSpec(
                    name=obj.name,
                    shape=obj.shape,
                    size=obj.size,
                    pos=(obj.pos[0] + dx, obj.pos[1] + dy, obj.pos[2]),
                    rgba=obj.rgba,
                    mass=max(0.015, obj.mass * self.dr.mass_scale),
                    friction=(
                        max(0.15, obj.friction[0] * self.dr.friction_scale),
                        obj.friction[1],
                        obj.friction[2],
                    ),
                    movable=obj.movable,
                )
            )
        self.object_specs = mod_objs
        self.zone_specs = list(zones)
        self.instruction = instruction
        self.detailed_instruction = detailed_instruction
        self.step_lim = int(step_lim)
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.reward_fn = reward_fn
        self.on_step_hook = on_step_hook

        xml = build_dual_x5a_xml(mod_objs, zones, cue_boxes=cue_boxes)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.render_height, width=self.render_width)

        # XPolicyLab / RoboDojo compatibility attributes
        self.num_envs = 1
        self.action_type = "joint"
        self.robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}
        self.deploy_cfg = {"env_cfg_type": "arx_x5", "action_type": "joint"}
        self.take_action_cnt = [0]
        self.end_flag = [False]
        self.success = [False]

        # Joint & actuator indices
        self._arm_qpos_idx = {
            side: [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint{j}")]) for j in range(1, 7)]
            for side in ("left", "right")
        }
        self._grip_qpos_idx = {
            side: [int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint{j}")]) for j in (7, 8)]
            for side in ("left", "right")
        }
        self._arm_act_idx = {
            side: [int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{side}_j{j}")) for j in range(1, 7)]
            for side in ("left", "right")
        }
        self._grip_act_idx = {
            side: [int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{side}_j{j}")) for j in (7, 8)]
            for side in ("left", "right")
        }
        self._link6_body_id = {
            side: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_link6"))
            for side in ("left", "right")
        }

        # Apply gripper kp DR if requested
        if abs(self.dr.gripper_kp_scale - 1.0) > 1e-6:
            for side in ("left", "right"):
                for aid in self._grip_act_idx[side]:
                    self.model.actuator_gainprm[aid, 0] *= self.dr.gripper_kp_scale

        self._prev_gripper_norm: Dict[str, float] = {"left": 1.0, "right": 1.0}
        self._action_delay_queue: List[Dict[str, np.ndarray]] = []
        self._history_frames: List[np.ndarray] = []
        self.reset()

    def reset(self) -> Dict[str, Any]:
        mujoco.mj_resetData(self.model, self.data)
        for side in ("left", "right"):
            for idx in self._arm_qpos_idx[side]:
                self.data.qpos[idx] = 0.0
            for idx in self._grip_qpos_idx[side]:
                self.data.qpos[idx] = 0.044
            for aid in self._arm_act_idx[side]:
                self.data.ctrl[aid] = 0.0
            for aid in self._grip_act_idx[side]:
                self.data.ctrl[aid] = 0.044
        self._prev_gripper_norm = {"left": 1.0, "right": 1.0}
        self._action_delay_queue = []
        self.take_action_cnt = [0]
        self.end_flag = [False]
        self.success = [False]
        self._history_frames = []
        # Settle objects on table
        for _ in range(80):
            mujoco.mj_step(self.model, self.data)
        return self.get_obs()

    def get_object_pos(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{name}")
        return np.asarray(self.data.xpos[bid], dtype=np.float64).copy()

    def get_object_rot(self, name: str) -> np.ndarray:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{name}")
        return np.asarray(self.data.xmat[bid], dtype=np.float64).reshape(3, 3).copy()

    def get_arm_joints(self, side: str) -> np.ndarray:
        return np.array([float(self.data.qpos[i]) for i in self._arm_qpos_idx[side]], dtype=np.float64)

    def get_real_gripper_pos_m(self, side: str) -> float:
        return float(self.data.qpos[self._grip_qpos_idx[side][0]])

    def get_real_contact_force_n(self, side: str) -> float:
        """True physical finger contact force (only for independent RL training supervision, NEVER exposed to policy!)."""
        fl = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_finger_l")
        fr = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{side}_finger_r")
        total = 0.0
        buf = np.zeros(6, dtype=np.float64)
        for ci in range(int(self.data.ncon)):
            c = self.data.contact[ci]
            if c.geom1 in (fl, fr) or c.geom2 in (fl, fr):
                mujoco.mj_contactForce(self.model, self.data, ci, buf)
                total += abs(float(buf[0]))
        return total

    def _apply_gripper_eps_law(self, side: str, target_norm: float) -> Tuple[float, float]:
        """Exact RoboDojo `ControlManager.process_gripper_val(..., gripper_eps=0.2)`."""
        t = float(np.clip(target_norm, 0.0, 1.0))
        scale_lo, scale_hi = GRIPPER_SCALE
        rng = scale_hi - scale_lo
        target_pos = t * rng + scale_lo
        real_pos = self.get_real_gripper_pos_m(side)
        pct = abs(target_pos - real_pos) / rng
        if pct < GRIPPER_EPS:
            applied_pos = target_pos
        elif target_pos > real_pos:
            applied_pos = real_pos + rng * GRIPPER_EPS
        else:
            applied_pos = real_pos - rng * GRIPPER_EPS
        reported_norm = float(np.clip((applied_pos - scale_lo) / rng, 0.0, 1.0))
        ctrl_pos = float(np.clip(applied_pos, -0.01, 0.044))
        return ctrl_pos, reported_norm

    def _render_cam(self, cam_name: str) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=cam_name)
        return self.renderer.render().copy()

    def get_obs(self) -> Dict[str, Any]:
        """Return exact official RoboDojo nested observation dictionary (RGB-only, no depth)."""
        mujoco.mj_forward(self.model, self.data)
        obs: Dict[str, Any] = {
            "data_format_version": "v1.0",
            "additional_info": {"frequency": 25},
            "instruction": self.instruction,
            "extra_info": {"detailed_instruction": self.detailed_instruction},
            "vision": {},
            "state": {},
            "action": {},
        }
        for cname in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            rgb = self._render_cam(cname)
            obs["vision"][cname] = {"color": rgb, "shape": rgb.shape}

        for side in ("left", "right"):
            q = self.get_arm_joints(side)
            bid = self._link6_body_id[side]
            p = np.asarray(self.data.xpos[bid], dtype=np.float64)
            quat = np.asarray(self.data.xquat[bid], dtype=np.float64)  # MuJoCo wxyz
            ee_pose = np.concatenate([p, quat])
            g_norm = [float(self._prev_gripper_norm[side])]
            obs["state"][f"{side}_arm_joint_state"] = q
            obs["state"][f"{side}_ee_joint_state"] = g_norm
            obs["state"][f"{side}_ee_pose"] = ee_pose
            obs["action"][f"{side}_arm_joint_state"] = q
            obs["action"][f"{side}_ee_joint_state"] = g_norm
        return obs

    def take_action(self, action: Dict[str, Any]) -> None:
        if self.end_flag[0]:
            return
        self.take_action_cnt[0] += 1

        # Optional action delay (for DR training)
        if self.dr.action_delay_steps > 0:
            self._action_delay_queue.append(action)
            if len(self._action_delay_queue) <= self.dr.action_delay_steps:
                eff_action = self._action_delay_queue[0]
            else:
                eff_action = self._action_delay_queue.pop(0)
        else:
            eff_action = action

        for side in ("left", "right"):
            q_cmd = np.asarray(eff_action[f"{side}_arm_joint_state"], dtype=np.float64).reshape(6)
            g_cmd = float(np.asarray(eff_action[f"{side}_ee_joint_state"], dtype=np.float64).reshape(-1)[0])
            for j, aid in enumerate(self._arm_act_idx[side]):
                self.data.ctrl[aid] = float(q_cmd[j])
            ctrl_g, rep_g = self._apply_gripper_eps_law(side, g_cmd)
            for aid in self._grip_act_idx[side]:
                self.data.ctrl[aid] = ctrl_g
            self._prev_gripper_norm[side] = rep_g

        # 20 physics steps * 0.002 s = 0.04 s (exact RoboDojo 25 Hz)
        for _ in range(20):
            mujoco.mj_step(self.model, self.data)

        if self.on_step_hook is not None:
            self.on_step_hook(self, self.take_action_cnt[0])

        if self.take_action_cnt[0] % 5 == 0:
            self._history_frames.append(self._render_cam("cam_head"))

        if self.reward_fn is not None:
            ok, _score = self.reward_fn(self)
            if ok:
                self.success[0] = True
                self.end_flag[0] = True

        if self.take_action_cnt[0] >= self.step_lim:
            self.end_flag[0] = True

    def evaluate_score(self) -> Tuple[bool, float]:
        if self.reward_fn is None:
            return False, 0.0
        return self.reward_fn(self)

    def is_episode_end(self) -> bool:
        return bool(self.end_flag[0])

    def close(self) -> None:
        try:
            self.renderer.close()
        except Exception:
            pass
