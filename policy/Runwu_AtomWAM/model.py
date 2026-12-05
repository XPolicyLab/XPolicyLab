"""XPolicyLab adapter for Runwu-AtomWAM."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import (
    DEFAULT_EXPLICIT_KEYS,
    candidate_checkpoint_roots,
    ckpt_name_is_path,
)
from XPolicyLab.utils.process_data import (
    get_batch_size,
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)
from runwu_atomwam import RunwuAtomWAMPolicy

logger = logging.getLogger(__name__)

PLUGIN_DIR = Path(__file__).resolve().parent
CAMERA_ALIASES = (
    ("cam_head", "cam_high", "head_camera"),
    ("cam_left_wrist", "cam_hand_left", "left_camera"),
    ("cam_right_wrist", "cam_hand_right", "right_camera"),
)


def _is_none_like(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in {"", "none", "null"})


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _decode_text(value: Any, fallback: str = "") -> str:
    if value is None:
        return fallback
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    elif isinstance(value, np.ndarray):
        value = value.item() if value.ndim == 0 else value.tobytes()
        if isinstance(value, bytes):
            value = value.decode("utf-8", "replace")
    text = str(value).strip().strip("\x00").strip()
    return text or fallback


def _extract_rgb(vision: dict[str, Any], aliases: tuple[str, ...]) -> np.ndarray:
    """Read already-decoded HWC uint8 RGB arrays supplied by the policy server."""
    image = None
    for key in aliases:
        cam = vision.get(key)
        if cam is None:
            continue
        image = cam.get("color", cam.get("rgb", cam.get("colors"))) if isinstance(cam, dict) else cam
        if image is not None:
            break
    if image is None:
        raise KeyError(f"None of {aliases} present in obs['vision'] (keys: {sorted(vision)})")
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim != 3 or arr.shape[-1] not in (3, 4):
        raise ValueError(f"Camera {aliases[0]} gave unsupported array shape {arr.shape}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr.astype(np.uint8))


def _resolve_asset_path(value: Any, env_var: str, fallback_rel: str) -> Path:
    raw = os.environ.get(env_var) or (None if _is_none_like(value) else str(value).strip()) or fallback_rel
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = (PLUGIN_DIR / path).resolve()
    return path


def _resolve_wam_checkpoint(model_cfg: dict[str, Any]) -> Path:
    """Resolve WAM checkpoint directory via XPolicyLab checkpoint_resolver with exclusive explicit paths."""
    candidates = candidate_checkpoint_roots(
        dict(model_cfg),
        PLUGIN_DIR / "checkpoints",
        policy_dir=PLUGIN_DIR,
    )
    has_explicit = any(not _is_none_like(model_cfg.get(k)) for k in DEFAULT_EXPLICIT_KEYS)
    ckpt_name = None if _is_none_like(model_cfg.get("ckpt_name")) else str(model_cfg["ckpt_name"]).strip()
    is_explicit_path = has_explicit or (ckpt_name is not None and ckpt_name_is_path(ckpt_name))

    checked: list[Path] = []
    for root in candidates:
        directory = root.parent if root.is_file() else root
        for sub in (directory, directory / "wam"):
            checked.append(sub)
            if (sub / "awomo_config.json").is_file() and (sub / "model.pt").is_file():
                return sub.resolve()

    if is_explicit_path:
        raise FileNotFoundError(
            "Explicit Runwu-AtomWAM checkpoint path is missing required files (model.pt, awomo_config.json): "
            + ", ".join(str(p) for p in checked)
        )

    default_dir = _resolve_asset_path(model_cfg.get("wam_checkpoint_dir"), "RUNWU_WAM_CHECKPOINT", "weights/wam")
    for sub in (default_dir, default_dir / "wam"):
        checked.append(sub)
        if (sub / "awomo_config.json").is_file() and (sub / "model.pt").is_file():
            return sub.resolve()

    raise FileNotFoundError(
        "Could not resolve Runwu-AtomWAM checkpoint (requires model.pt, awomo_config.json, dataset_stats.json). "
        "Checked: " + ", ".join(str(p) for p in checked)
    )


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        self.model_cfg = dict(model_cfg)
        self.action_type = str(model_cfg.get("action_type") or "joint")
        if self.action_type != "joint":
            raise ValueError(f"Runwu_AtomWAM supports action_type='joint' only, got {self.action_type!r}")
        self.env_cfg_type = str(model_cfg["env_cfg_type"])

        self.robot_info = get_robot_action_dim_info(self.env_cfg_type)
        self.batch_size = get_batch_size(self.env_cfg_type)
        self.action_dim = sum(self.robot_info["arm_dim"]) + sum(self.robot_info["ee_dim"])
        if len(self.robot_info["arm_dim"]) != len(self.robot_info["ee_dim"]):
            raise ValueError("Arm and EE action dimensions must match")

        self.replan_steps = int(model_cfg.get("replan_steps") or 8)
        self.num_inference_steps = int(model_cfg.get("num_inference_steps") or 10)
        self.shift = float(model_cfg.get("shift") or 5.0)
        self.planner_interval = int(model_cfg.get("planner_interval") or 24)
        self.refresh_every_calls = max(1, int(round(float(self.planner_interval) / float(self.replan_steps))))
        self.planner_confirm_k = int(model_cfg.get("planner_confirm_k") or 2)
        self.seed = int(model_cfg.get("seed") or 0)
        self.input_color_order = str(model_cfg.get("input_color_order") or "rgb").lower()
        self.default_instruction = str(model_cfg.get("default_instruction") or "")

        ckpt_dir = _resolve_wam_checkpoint(model_cfg)
        qwen_dir = _resolve_asset_path(model_cfg.get("qwen_vl_path"), "RUNWU_QWEN_VL_PATH", "weights/Qwen3-VL-4B-Instruct")
        vae_dir = _resolve_asset_path(model_cfg.get("vae_path"), "RUNWU_VAE_PATH", "weights/FLUX.2-klein-base-4B/vae")
        planner_url = os.environ.get("RUNWU_PLANNER_URL") or (
            None if _is_none_like(model_cfg.get("planner_url")) else str(model_cfg["planner_url"]).strip()
        )
        telemetry_jsonl = os.environ.get("RUNWU_TELEMETRY_JSONL") or (
            None if _is_none_like(model_cfg.get("telemetry_jsonl")) else str(model_cfg["telemetry_jsonl"]).strip()
        )

        self.policy = RunwuAtomWAMPolicy(
            ckpt_dir,
            qwen_path=qwen_dir,
            vae_path=vae_dir,
            planner_url=planner_url,
            planner_timeout_s=float(model_cfg.get("planner_timeout_s") or 60.0),
            refresh_every_calls=self.refresh_every_calls,
            switch_confirm_k=self.planner_confirm_k,
            device=str(model_cfg.get("device") or "cuda"),
            seed=self.seed,
            num_inference_steps=self.num_inference_steps,
            shift=self.shift,
            noise_schedule=str(model_cfg.get("noise_schedule") or "official_per_step"),
            input_color_order=self.input_color_order,
            verify_checksums=_as_bool(model_cfg.get("verify_checksums"), False),
            telemetry_jsonl=telemetry_jsonl,
        )
        if not 0 < self.replan_steps <= self.policy.horizon:
            raise ValueError(f"replan_steps={self.replan_steps} must lie in [1, {self.policy.horizon}]")

        self._episodes: dict[int, Any] = {}
        self._instructions: dict[int, str] = {}
        self._latest_env_ids: list[int] = []
        logger.info(
            "Runwu_AtomWAM ready | ckpt=%s | planner_url=%s | steps=%d shift=%.1f replan=%d interval=%d confirm_k=%d color=%s seed=%d",
            ckpt_dir,
            planner_url,
            self.num_inference_steps,
            self.shift,
            self.replan_steps,
            self.planner_interval,
            self.planner_confirm_k,
            self.input_color_order,
            self.seed,
        )

    def reset(self, env_idx: int | None = None) -> None:
        if env_idx is None:
            self.policy.flush_telemetry(release_flushed=True)
            self._episodes.clear()
            self._instructions.clear()
            self._latest_env_ids = []
        else:
            key = int(env_idx)
            self._episodes.pop(key, None)
            self._instructions.pop(key, None)
            self._latest_env_ids = [i for i in self._latest_env_ids if i != key]

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        ids = [int(obs.get("env_idx", i)) for i, obs in enumerate(obs_list)]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate environment indices in observation batch")
        self._latest_env_ids = ids
        for idx, obs in zip(ids, obs_list):
            episode = self._episodes.get(idx)
            if episode is None:
                episode = self.policy.new_episode()
                self._episodes[idx] = episode
            frames = [_extract_rgb(obs["vision"], aliases) for aliases in CAMERA_ALIASES]
            state = np.asarray(
                pack_robot_state(obs, self.action_type, self.robot_info, source_type="obs"),
                dtype=np.float32,
            )
            if state.shape != (self.action_dim,) or not np.isfinite(state).all():
                raise ValueError(f"Expected finite {self.action_dim}-D robot joint state, got {state.shape}")
            self.policy.push(episode, frames, state)
            instruction = _decode_text(
                obs.get("instruction", obs.get("instructions", obs.get("task_instruction"))),
                self.default_instruction,
            )
            if instruction:
                self._instructions[idx] = instruction

    def get_action(self) -> list[dict[str, np.ndarray]]:
        if not self._latest_env_ids:
            raise RuntimeError("Call update_obs before requesting actions")
        return self.get_action_batch([self._latest_env_ids[0]])[0]

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        indices = self._latest_env_ids if env_idx_list is None else [int(i) for i in env_idx_list]
        if not indices:
            return []
        if len(set(indices)) != len(indices):
            raise ValueError("Duplicate environment indices in action request")
        out: list[list[dict[str, np.ndarray]]] = []
        for idx in indices:
            episode = self._episodes.get(idx)
            if episode is None:
                raise RuntimeError(f"No observation buffered for env_idx={idx}; call update_obs first")
            instruction = self._instructions.get(idx) or self.default_instruction
            if not instruction:
                raise ValueError(f"Observation for env_idx={idx} has no task instruction")
            full_chunk = self.policy.act(episode, instruction)
            executed = full_chunk[: self.replan_steps]
            if executed.shape != (self.replan_steps, self.action_dim) or not np.isfinite(executed).all():
                raise FloatingPointError(f"Invalid physical action chunk shape={executed.shape}")
            out.append(
                [
                    unpack_robot_state(
                        np.asarray(step_action, dtype=np.float32),
                        self.action_type,
                        self.robot_info,
                        source_type="obs",
                    )
                    for step_action in executed
                ]
            )
        return out
