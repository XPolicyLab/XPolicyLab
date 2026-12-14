"""XPolicyLab adapter for RoboActualizer (frozen V-JEPA 2.1 ViT-L + DiT-S joint flow-matching policy).

The policy conditions on a z0 clip: the current frame plus the frames 4, 8 and 12 control steps earlier, so it needs
the observation of *every* step. XPolicyLab's standard loop (deploy.py) calls ``update_obs`` before every action, which
is exactly that history. ``get_action`` predicts a 32-step chunk of absolute joint targets and returns the first
``replan_steps`` (24) of them.
"""

import sys
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import (
    get_batch_size,
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)

POLICY_DIR = Path(__file__).resolve().parent
RA_ROOT = POLICY_DIR / "RoboActualizer"          # vendored RoboActualizer code (src/, configs/, experiments/robotwin/)
CHECKPOINTS_DIR = POLICY_DIR / "checkpoints"

# XPolicyLab camera name -> RoboTwin camera name used by the upstream adapter / training data.
_CAMERAS = {"cam_head": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}


def _is_true(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return value is not None and str(value).strip().lower() in {"1", "true", "yes", "y"}


def _is_none_like(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"})


def _instruction(obs: dict, fallback: str) -> str:
    value = obs.get("instruction", obs.get("instructions"))
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if value is None:
        return fallback
    if hasattr(value, "item"):
        value = value.item()
    text = str(value).strip()
    return text or fallback


def _find_weights(ckpt_root: Path) -> Path:
    """A .pt file, or the latest step_*.pt in the directory (or its checkpoints/weights/)."""
    if ckpt_root.is_file():
        return ckpt_root
    for d in (ckpt_root, ckpt_root / "checkpoints" / "weights"):
        found = sorted(d.glob("step_*.pt"))
        if found:
            return found[-1]
    raise FileNotFoundError(f"No step_*.pt under {ckpt_root}")


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        self.action_type = str(self.model_cfg["action_type"])
        self.env_cfg_type = self.model_cfg["env_cfg_type"]
        if self.action_type != "joint":
            raise ValueError(f"RoboActualizer predicts absolute joint targets; action_type must be 'joint', got {self.action_type!r}")
        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        try:  # RoboTwin env_cfg (e.g. aloha_agilex.yml) has no config.sim block; only batch eval needs this default
            self.batch_size = get_batch_size(self.env_cfg_type)
        except (KeyError, TypeError):
            self.batch_size = 1
        self.replan_steps = int(self.model_cfg.get("replan_steps") or 24)
        self.num_inference_steps = int(self.model_cfg.get("num_inference_steps") or 10)
        self.text_cfg_scale = float(self.model_cfg.get("text_cfg_scale") or 1.0)
        self.default_instruction = str(self.model_cfg.get("default_instruction") or "follow the instruction")
        self.allow_dummy_policy = _is_true(self.model_cfg.get("allow_dummy_policy", False))

        self.policy = None
        self.last_obs = None
        self.last_instruction = self.default_instruction
        self._batch: dict[int, dict] = {}

        if self.allow_dummy_policy:
            print("[RoboActualizer] allow_dummy_policy=true: no checkpoint is loaded (debug flow only).")
            return

        ckpt_root = resolve_checkpoint_root(self.model_cfg, CHECKPOINTS_DIR, policy_dir=POLICY_DIR)
        weights = _find_weights(Path(ckpt_root))
        stats = self.model_cfg.get("dataset_stats_path")
        stats = Path(weights).parent / "dataset_stats.json" if _is_none_like(stats) else Path(str(stats)).expanduser()
        if not stats.is_file():
            raise FileNotFoundError(f"dataset_stats.json not found: {stats} (keep it next to the checkpoint)")

        for path in (str(RA_ROOT), str(RA_ROOT / "src")):
            if path not in sys.path:
                sys.path.insert(0, path)
        from experiments.robotwin.fastwam_policy.deploy_policy import get_model

        upstream_args = {
            "sim_cfg_path": str(RA_ROOT / "configs" / str(self.model_cfg.get("sim_cfg_name") or "eval_robotwin_dits_clean_ashift1.yaml")),
            "sim_task": self.model_cfg.get("sim_task") or "robotwin_dits_clean_ep15_ashift1",
            "ckpt_setting": str(Path(weights).resolve()),
            "dataset_stats_path": str(stats.resolve()),
            # Policy noise seed; the env seed is owned by the simulator client.
            "seed": int(self.model_cfg.get("policy_seed") or 42),
            "device": str(self.model_cfg.get("device") or "cuda"),
            "mixed_precision": str(self.model_cfg.get("mixed_precision") or "no"),
            "replan_steps": self.replan_steps,
            "num_inference_steps": self.num_inference_steps,
            "text_cfg_scale": self.text_cfg_scale,
            "skip_get_obs_within_replan": False,   # dense per-step history, as XPolicyLab's loop provides
        }
        print(f"[RoboActualizer] checkpoint={weights} stats={stats} sim_task={upstream_args['sim_task']}")
        self.policy = get_model(upstream_args)
        self.adapter = self.policy.adapter

    # ------------------------------------------------------------------ observations
    def _to_robotwin_obs(self, obs: dict) -> dict:
        vision = obs["vision"]
        return {
            "observation": {rt: {"rgb": np.asarray(vision[xpl]["color"])} for xpl, rt in _CAMERAS.items()},
            "joint_action": {
                "vector": pack_robot_state(obs, self.action_type, self.robot_action_dim_info,
                                           source_type="obs", state_type="state").astype(np.float32)
            },
        }

    def update_obs(self, obs):
        self.last_obs = self._to_robotwin_obs(obs)
        self.last_instruction = _instruction(obs, self.default_instruction)
        if self.policy is not None:
            self.adapter.update_history(self.last_obs)

    def update_obs_batch(self, obs_list):
        if not obs_list:
            raise ValueError("update_obs_batch received an empty observation list.")
        for obs in obs_list:
            env_idx = int(obs["env_idx"])
            slot = self._batch.setdefault(env_idx, {"history": deque(maxlen=self._history_len())})
            slot["obs"] = self._to_robotwin_obs(obs)
            slot["instruction"] = _instruction(obs, self.default_instruction)
            if self.policy is not None:
                self.adapter.frame_buffer = slot["history"]   # per-env frame history
                self.adapter.update_history(slot["obs"])

    def _history_len(self) -> int:
        if self.policy is None:
            return 1
        return (self.adapter.clip_len - 1) * self.adapter.frame_interval + 1

    # ------------------------------------------------------------------ actions
    def _zero_chunk(self):
        dim = sum(self.robot_action_dim_info["arm_dim"]) + sum(self.robot_action_dim_info["ee_dim"])
        return np.zeros((self.replan_steps, dim), dtype=np.float32)

    def _infer(self, obs, instruction):
        if self.policy is None:
            chunk = self._zero_chunk()
        else:
            if obs is None:
                raise ValueError("No observation is available. Call update_obs() before get_action().")
            pred = self.adapter.infer_action(instruction=instruction, observation=obs,
                                             num_inference_steps=self.num_inference_steps,
                                             text_cfg_scale=self.text_cfg_scale)
            chunk = np.asarray(self.adapter.denormalize_action(pred["action"])[0], dtype=np.float32)
            chunk = chunk[: self.replan_steps]
        return unpack_robot_state(chunk, self.action_type, self.robot_action_dim_info, source_type="obs")

    def get_action(self):
        return self._infer(self.last_obs, self.last_instruction)

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = sorted(self._batch)[: self.batch_size]
        out = []
        for env_idx in env_idx_list:
            slot = self._batch[int(env_idx)]
            if self.policy is not None:
                self.adapter.frame_buffer = slot["history"]
            out.append(self._infer(slot["obs"], slot["instruction"]))
        return out

    def reset(self):
        self.last_obs = None
        self.last_instruction = self.default_instruction
        self._batch.clear()
        if self.policy is not None:
            self.policy.reset()
            self.adapter.frame_buffer = deque(maxlen=self._history_len())
