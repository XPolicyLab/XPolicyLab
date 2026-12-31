"""XPolicyLab adapter for GigaBrain-0.8-WAM on RoboDojo (dual ARX X5, joint actions).

The policy predicts absolute end-effector chunks from a history of camera frames (episode-first frame plus
eight recent frames at stride 25), the proprioceptive state and the instruction. Serving per control step:

    obs (decoded camera arrays, EE poses, grippers, arm joints)
        -> EEF20 state in each arm's base frame
        -> GigaBrain-0.8-WAM (one 32-step chunk per replan, one action per control step)
        -> contact latch on the gripper commands (measured gripper widths of the same step)
        -> policy-side IK (joint-range limits, <= 0.2 rad per step, self/table collision check)
        -> {left,right}_arm_joint_state + {left,right}_ee_joint_state

Images arrive decoded by the XPolicyLab transport; this file never decodes image bytes. All model code lives in
the vendored inference code in ``source/`` (``gwp_root``); this adapter only resolves paths and forwards the protocol.
"""

from __future__ import annotations

import sys
from pathlib import Path

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info

POLICY_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = POLICY_DIR / "checkpoints"
DEFAULT_GWP_ROOT = POLICY_DIR / "source"
DEFAULT_DEPLOY_CONFIG = "configs/robodojo_eval.yaml"


def _none_like(value) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"})


def _gwp_root(value) -> Path:
    root = DEFAULT_GWP_ROOT if _none_like(value) else Path(str(value)).expanduser()
    if not (root / "src/world_action_model/models/robodojo_adapter.py").is_file():
        raise FileNotFoundError(f"GigaBrain-0.8-WAM inference code not found under gwp_root: {root}")
    source = str(root / "src")
    if source in sys.path:
        sys.path.remove(source)
    sys.path.insert(0, source)
    return root


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        cfg = dict(model_cfg)
        action_type = cfg.get("action_type") or "joint"
        if action_type not in ("joint", "ee"):
            raise ValueError(f"action_type must be joint (policy-side IK) or ee, got {action_type!r}")
        dims = get_robot_action_dim_info(cfg.get("env_cfg_type") or "arx_x5")
        if list(dims.get("arm_dim") or []) != [6, 6] or list(dims.get("ee_dim") or []) != [1, 1]:
            raise ValueError(f"GigaBrain-0.8-WAM supports the dual ARX X5 (arx_x5) only, got {dims!r}")
        root = _gwp_root(cfg.get("gwp_root"))
        checkpoint = resolve_checkpoint_root(cfg, CHECKPOINTS_DIR, policy_dir=POLICY_DIR,
                                             explicit_keys=("ckpt_dir", "checkpoint_path", "ckpt_path", "model_dir"),
                                             must_exist=True)
        if not (checkpoint / "config.yaml").is_file():
            raise FileNotFoundError(f"checkpoint dir has no config.yaml: {checkpoint}")
        deploy = cfg.get("deploy_config")
        deploy = root / DEFAULT_DEPLOY_CONFIG if _none_like(deploy) else Path(str(deploy)).expanduser()
        from world_action_model.models.robodojo_adapter import RoboDojoModel

        self.model = RoboDojoModel(dict(ckpt_dir=str(checkpoint), deploy_config=str(deploy),
                                        task_name=cfg.get("task_name") or "", action_type=action_type,
                                        env_cfg_type="arx_x5", device=cfg.get("device") or "cuda:0"))
        print(f"[GigaBrain_08_WAM] checkpoint {checkpoint} | deploy {deploy} | action_type {action_type} | "
              f"policy IK {'on' if self.model.ik is not None else 'off'}", flush=True)

    def reset(self):
        self.model.reset()

    def update_obs(self, obs):
        self.model.update_obs(obs)

    def update_obs_batch(self, obs_list):
        self.model.update_obs_batch(obs_list)

    def get_action(self):
        return self.model.get_action()

    def get_action_batch(self, env_idx_list=None):
        return self.model.get_action_batch(env_idx_list)
