from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from .eef import matrix_to_pose9, pose9_to_matrix, pose_error
from .eef_io import official_eef_actions, simulator_eef_state
from .eef_frame_diagnostics import EEFFrameRecorder
from .history import CausalHeadHistory

CAMERAS = {
    "head": ("cam_head", "cam_high"),
    "left_wrist": ("cam_left_wrist",),
    "right_wrist": ("cam_right_wrist",),
}


def camera_images(obs):
    result = {}
    for role, names in CAMERAS.items():
        present = [name for name in names if name in obs["vision"]]
        if len(present) != 1:
            raise ValueError(f"require exactly one camera for {role}, found {present}")
        entry = obs["vision"][present[0]]
        frame = np.asarray(entry["color"])
        if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise ValueError(
                f"{role}: require decoded HWC uint8 RGB, received {frame.shape}/{frame.dtype}"
            )
        result[role] = frame.copy()
    return result


@dataclass(frozen=True)
class RoboDojoInputs:
    current_images: dict
    instruction: str
    normalized_absolute_eef: np.ndarray
    head_history: dict
    contract_sha256: str
    stats_sha256: str
    step: int


class RoboDojoIO:
    """Calibrate each arm once per reset, then validate the fixed world transform."""

    def __init__(self, normalizer, fk, env_cfg_type, data):
        from XPolicyLab.utils.process_data import get_robot_action_dim_info, pack_robot_state

        self.robot_info = get_robot_action_dim_info(env_cfg_type)
        if tuple(self.robot_info["arm_dim"]) != (6, 6) or tuple(self.robot_info["ee_dim"]) != (1, 1):
            raise ValueError("Expected two six-axis arms with one gripper each")
        self.pack = pack_robot_state
        self.normalizer = normalizer
        self.contract = normalizer.contract
        self.absolute_eef_fk = fk
        if self.contract.urdf_sha256 != fk.sha256:
            raise ValueError("Inconsistent EEF calibration")
        self.history_config = dict(
            slots=data.history_slots, stride=data.history_stride,
            source_fps=self.contract.source_fps, sampling=data.head_history_sampling,
        )
        self.histories, self.latest, self.anchors = {}, {}, {}
        self.world_from_base = {}
        self.frame_recorder = EEFFrameRecorder()

    def reset(self, *, evaluation_id, env_idx):
        key = evaluation_id, env_idx
        for cache in (self.histories, self.latest, self.anchors, self.world_from_base):
            cache.pop(key, None)
        self.frame_recorder.reset(key)

    def inputs(self, *, evaluation_id, env_indices):
        return [self.latest[evaluation_id, i] for i in env_indices]

    def observe(self, obs, *, evaluation_id, env_idx, step):
        if not isinstance(evaluation_id, str) or not evaluation_id.strip():
            raise ValueError("evaluation_id must be explicit")
        key = (evaluation_id, env_idx)
        images = camera_images(obs)
        instruction = obs.get("instruction")
        if instruction is None:
            instructions = obs.get("instructions")
            if isinstance(instructions, (list, tuple)) and len(instructions) == 1:
                instruction = instructions[0]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("a nonempty observation instruction is required")

        state = np.asarray(self.pack(obs, "joint", self.robot_info), dtype=np.float32)
        if state.shape != (14,) or not np.isfinite(state).all():
            raise ValueError("Expected a finite X5 joint observation")
        if key not in self.histories:
            self.histories[key] = CausalHeadHistory(**self.history_config)
        history = self.histories[key]
        history.observe(step, images["head"])
        joints = np.concatenate([
            np.r_[obs["state"][f"{side}_arm_joint_state"], obs["state"][f"{side}_ee_joint_state"]]
            for side in ("left", "right")
        ])
        inputs = RoboDojoInputs(
            images, instruction, self.normalizer.encode(self.absolute_eef_fk.convert(joints)),
            history.sample(), self.contract.sha256, self.normalizer.sha256, step,
        )
        self.anchors[key] = simulator_eef_state(obs)
        world = self.anchors[key]
        bases = []
        for side, off in (("right", 0), ("left", 10)):
            local = self.absolute_eef_fk.forward(obs["state"][side + "_arm_joint_state"])
            bases.append(pose9_to_matrix(world[off : off + 9]) @ np.linalg.inv(local))
        bases = np.stack(bases)
        self.frame_recorder.observe(key, step, obs, bases)
        if key not in self.world_from_base:
            self.world_from_base[key] = bases
        else:
            position, angle = pose_error(bases, self.world_from_base[key])
            if np.max(position) > 0.0005 or np.max(angle) > 0.1:
                raise self.frame_recorder.mismatch(
                    key,
                    step,
                    bases,
                    self.world_from_base[key],
                    position,
                    angle,
                    self.normalizer,
                    self.absolute_eef_fk,
                )
        self.latest[key] = inputs
        return inputs

    def decode_actions(
        self, normalized, *, contract_sha256, stats_sha256, execute_horizon, evaluation_id, env_idx
    ):
        if contract_sha256 != self.contract.sha256 or stats_sha256 != self.normalizer.sha256:
            raise ValueError("absolute EEF prediction/checkpoint contract mismatch")
        value = self.contract.validate_vector(normalized)
        horizon = self.contract.horizon
        if (
            value.shape != (horizon, 20)
            or type(execute_horizon) is not int
            or (not 1 <= execute_horizon <= horizon)
        ):
            raise ValueError(f"absolute EEF execution requires H{horizon}/S1")
        key = (evaluation_id, env_idx)
        if key not in self.world_from_base:
            raise ValueError("absolute EEF prediction has no calibrated arm bases")
        physical = self.normalizer.decode(value[:execute_horizon]).astype(np.float64)
        for arm, off in enumerate((0, 10)):
            physical[:, off : off + 9] = matrix_to_pose9(
                self.world_from_base[key][arm] @ pose9_to_matrix(physical[:, off : off + 9])
            )
        return official_eef_actions(physical)
