"""Policy-side IK for the RoboDojo ARX X5 (joint actions).

The model predicts absolute EE poses. With ``robodojo.policy_ik.enabled`` the simulator adapter solves IK here
and sends joint targets (``action_type: joint``) instead of letting the simulator's cuRobo IK pick among
equivalent solutions, which can flip arm configurations between steps.

``mode: range`` limits joints to a fixed joint-range box,
moves at most ``max_step`` rad per control step from the measured joints, and lifts the target (base-frame +z)
when the command would collide. ``mode: global`` keeps the full joint limits and picks the converged solution
nearest the measured joints. Collision checking mirrors the simulator's cuRobo rule: self-collision spheres
from ``curobo.yml`` plus the table plane (top at ``table_top_z`` in the environment frame).
"""

from pathlib import Path
import json

import numpy as np

from .robodojo_geometry import BASE_POSITIONS, transform

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "configs/robots/x5"
DEFAULTS = {"enabled": False, "mode": "range", "collision": True, "max_step": 0.2, "max_jump": None,
            "urdf": None, "collision_yml": None, "table_top_z": 0.74, "box": None}


def policy_ik_settings(config):
    """Validate ``robodojo.policy_ik`` and fill defaults."""
    config = dict(config or {})
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown policy_ik option(s): {sorted(unknown)}")
    settings = {**DEFAULTS, **config}
    for key in ("enabled", "collision"):
        if type(settings[key]) is not bool:
            raise ValueError(f"policy_ik.{key} must be a boolean")
    if settings["mode"] not in ("range", "global"):
        raise ValueError("policy_ik.mode must be range or global")
    for key in ("max_step", "table_top_z"):
        if isinstance(settings[key], bool) or not isinstance(settings[key], (int, float)):
            raise ValueError(f"policy_ik.{key} must be a number")
    if settings["max_step"] <= 0:
        raise ValueError("policy_ik.max_step must be positive")
    if settings["max_jump"] is not None and (isinstance(settings["max_jump"], bool)
                                             or not isinstance(settings["max_jump"], (int, float))
                                             or settings["max_jump"] <= 0):
        raise ValueError("policy_ik.max_jump must be null or a positive number")
    box = settings["box"]
    if box is not None:
        if isinstance(box, str):
            box = json.loads(Path(box).read_text())
        if not isinstance(box, dict) or set(box) != {"lower", "upper"} or any(len(box[k]) != 6 for k in box):
            raise ValueError("policy_ik.box must be a JSON path or {lower: [6], upper: [6]}")
        settings["box"] = {k: [float(v) for v in box[k]] for k in ("lower", "upper")}
    for key, name in (("urdf", "X5A.urdf"), ("collision_yml", "curobo.yml")):
        settings[key] = str(Path(settings[key]).expanduser()) if settings[key] else str(ASSETS / name)
    return settings


class PolicyIK:
    """EE action dicts (environment frame) -> joint action dicts, per environment."""

    def __init__(self, config):
        from .x5_ik import X5Collision, X5Kinematics

        self.settings = settings = policy_ik_settings(config)
        self.kinematics = X5Kinematics(settings["urdf"])
        self.collision = None
        if settings["collision"]:
            heights = {float(BASE_POSITIONS[s][2]) for s in ("left", "right")}
            if len(heights) != 1:
                raise ValueError("policy_ik: left/right base heights differ")
            self.collision = X5Collision(self.kinematics, settings["collision_yml"], settings["urdf"],
                                         settings["table_top_z"] - heights.pop())
        self.mode = settings["mode"]
        self.max_step = float(settings["max_step"])
        self.max_jump = settings["max_jump"]
        if self.mode == "range":
            box = settings["box"]
            if box:
                self.kinematics.set_box(box["lower"], box["upper"])
            else:
                self.kinematics.set_box()
        self.reset()

    def reset(self):
        self.commands = {}

    @staticmethod
    def base_target(world_pose, arm):
        """Environment-frame EE pose (float32 from the action path) -> arm base frame, float64."""
        world = np.asarray(world_pose, dtype=np.float64).copy()
        world[3:7] /= np.linalg.norm(world[3:7])
        return transform(world[None], arm, to_world=False)[0]

    def convert(self, env, chunk, measured):
        """``measured``: {"left": q[6], "right": q[6]} from obs state *_arm_joint_state."""
        reference = {side: np.asarray(measured[side], dtype=np.float64).reshape(-1)[:6] for side in ("left", "right")}
        result = []
        for action in chunk:
            joint = {}
            for side in ("left", "right"):
                target = self.base_target(action[f"{side}_ee_pose"], side)
                previous = self.commands.get((env, side))
                if self.mode == "range":
                    q, _ = self.kinematics.solve_range(target, reference[side], max_step=self.max_step,
                                                      collision=self.collision)
                else:
                    q, _ = self.kinematics.solve(target, reference[side], q_prev=previous, collision=self.collision,
                                                 max_jump=self.max_jump)
                if q is None:
                    q = previous if previous is not None else reference[side]
                q = np.asarray(q, dtype=np.float64)
                self.commands[(env, side)] = q
                reference[side] = q
                joint[f"{side}_arm_joint_state"] = q.astype(np.float32)
                joint[f"{side}_ee_joint_state"] = action[f"{side}_ee_joint_state"]
            result.append(joint)
        return result
