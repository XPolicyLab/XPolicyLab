from pathlib import Path

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import DEFAULT_EXPLICIT_KEYS, resolve_checkpoint_root
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    get_robot_state_schema,
    unpack_robot_state,
)

from .observations import History
from .runtime import Policy


def checkpoint_root(model_cfg, base):
    if model_cfg.get("ckpt_name") == "MoraVLA" and not any(
        str(model_cfg.get(key) or "").strip() for key in DEFAULT_EXPLICIT_KEYS
    ):
        model_cfg = dict(model_cfg, checkpoint_path=str(base / "checkpoints" / "MoraVLA"))
    return resolve_checkpoint_root(model_cfg, base / "checkpoints", policy_dir=base, include_seed=False)


def checked_slots(values):
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in values):
        raise ValueError("Expected nonnegative integer environment indices")
    slots = list(map(int, values))
    if not slots or len(set(slots)) != len(slots):
        raise ValueError("Expected a nonempty list of distinct slots")
    return slots


class Model(ModelTemplate):
    def __init__(self, model_cfg):
        super().__init__()
        if (model_cfg["bench_name"], model_cfg["env_cfg_type"], model_cfg["action_type"]) != (
            "RoboDojo",
            "arx_x5",
            "joint",
        ):
            raise ValueError("MoraVLA requires RoboDojo / arx_x5 / joint")
        if str(model_cfg["seed"]) not in {"0", "1", "2"}:
            raise ValueError("Expected evaluation seed 0, 1 or 2")
        self.seed = int(model_cfg["seed"])
        self.dimensions = get_robot_action_dim_info(model_cfg["env_cfg_type"])
        self.schema = get_robot_state_schema("joint", self.dimensions)
        base = Path(__file__).resolve().parent
        root = checkpoint_root(model_cfg, base)
        self.model = Policy(root)
        self.streams = {}
        self.reset()

    def reset(self):
        self.history = {}
        self.pending = {}
        self.last_batch = []

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self.last_batch = []
        default = 0 if len(obs_list) == 1 else None
        slots = checked_slots([obs.get("env_idx", default) for obs in obs_list])
        records = [History.prepare(obs, self.schema) for obs in obs_list]
        for slot, record in zip(slots, records, strict=True):
            if slot not in self.history:
                self.history[slot] = History(self.schema)
            self.history[slot].append(record)
        self.last_batch = slots

    def get_action(self):
        if len(self.last_batch) != 1:
            raise ValueError("get_action requires a single observation")
        return self.get_action_batch()[0]

    @torch.inference_mode()
    def get_action_batch(self, env_idx_list=None):
        slots = checked_slots(self.last_batch if env_idx_list is None else list(env_idx_list))
        if any(i not in self.last_batch for i in slots):
            raise ValueError("Expected a nonempty subset of the latest observations")
        chunks = []
        for slot in slots:
            history = self.history[slot]
            if slot not in self.pending or self.pending[slot][0] != history.step:
                if slot not in self.streams:
                    self.streams[slot] = torch.Generator(device="cpu").manual_seed(self.seed + 3 * slot)
                actions = self.model.predict(history, self.streams[slot])
                if actions.shape != (50, sum(self.schema.values())) or not np.isfinite(actions).all():
                    raise ValueError("Invalid MoraVLA joint trajectory")
                chunk = unpack_robot_state(actions[:20].copy(), "joint", self.dimensions)
                for row in chunk:
                    for side in ("left", "right"):
                        np.clip(row[f"{side}_ee_joint_state"], 0.0, 1.0, out=row[f"{side}_ee_joint_state"])
                self.pending[slot] = (history.step, chunk)
            chunks.append(self.pending[slot][1])
        return chunks
