"""XPolicyLab adapter for deterministic RGB and proprioception policies."""
import logging
import os
import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from ...core.observation import restrict_public_observation
from .coap.context import Context
from .coap.policy import task_program

class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        self.task = model_cfg.get("task_name") or os.environ.get("COAP_TASK")
        robot = model_cfg.get("env_cfg_type") or "arx_x5"
        if robot != "arx_x5":
            raise ValueError("This implementation currently supports arx_x5")
        self.robot_action_dim_info = get_robot_action_dim_info(robot)
        if len(self.robot_action_dim_info["arm_dim"]) != 2:
            raise ValueError("Expected a dual-arm robot")
        self.numeric_ik = os.environ.get("COAP_NUMERIC_IK", "0") == "1"
        self.reset()
        if self.task == 'organize_table' and os.environ.get('COAP_PUBLIC_RGB_MODELS'):
            from .coap.tasks.containers_vision import _learned_pack_service
            _learned_pack_service()

    def reset(self):
        self.ctx = None
        self.program = None
        self.completed = False
        self.recovery = None
        self.failed = False

    def update_obs(self, obs):
        observation = restrict_public_observation(obs)
        if self.ctx is None:
            self.ctx = Context(observation, self.task, numerical_ik=self.numeric_ik)
            self.ctx.stage = "initial"
            self.program = task_program(self.task)(self.ctx)
        else:
            self.ctx.update_obs(observation)

    def get_action(self):
        if self.ctx is None:
            raise RuntimeError("Call update_obs before get_action")
        try:
            if self.recovery is not None:
                action = next(self.recovery)
            else:
                action = self.ctx.hold_action() if self.completed or self.failed else next(self.program)
        except StopIteration:
            self.recovery = None
            if not self.failed:
                self.completed = True
            action = self.ctx.hold_action()
        except Exception:
            logging.getLogger(__name__).exception(
                "organize_table failed at step %s (%s)", self.ctx.steps, self.ctx.stage
            )
            self.failed = True
            self.program = None
            self.ctx.stage = "error_return_home"
            self.ctx.memory["phase"] = "error_return_home"
            self.recovery = self.ctx.home(duration=25)
            action = next(self.recovery)
        self.ctx.stage = self.ctx.memory.get("phase", getattr(self.ctx, "stage", ""))
        joint = "left_arm_joint_state" in action
        arm_suffix = "arm_joint_state" if joint else "ee_pose"
        expected = {f"{arm}_{suffix}" for arm in ("left", "right") for suffix in (arm_suffix, "ee_joint_state")}
        if set(action) != expected:
            raise ValueError(f"Invalid action keys: {sorted(action)}")
        for key, value in action.items():
            array = np.asarray(value, dtype=float)
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite action {key}")
        for idx, arm in enumerate(("left", "right")):
            dimension = self.robot_action_dim_info["arm_dim"][idx] if joint else 7
            if np.asarray(action[f"{arm}_{arm_suffix}"]).shape != (dimension,):
                raise ValueError(f"Invalid {arm} action shape")
            if np.asarray(action[f"{arm}_ee_joint_state"]).shape != (self.robot_action_dim_info["ee_dim"][idx],):
                raise ValueError(f"Invalid {arm} gripper shape")
        return [action]

    def update_obs_batch(self, obs_list):
        if len(obs_list) != 1:
            raise ValueError("Use one simulator environment per worker")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise ValueError("Use one simulator environment per worker")
        return [self.get_action()]
