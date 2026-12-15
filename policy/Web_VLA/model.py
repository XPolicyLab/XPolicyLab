"""Official XPolicyLab Model adapter for Web-VLA (`WebVLAPaliGemma`)."""
from __future__ import annotations

import os
from pathlib import Path
import random
import sys
from typing import Any

import cv2
import numpy as np
import torch

_POLICY_DIR = Path(__file__).resolve().parent
_IMPORT_ROOT = Path(__file__).resolve().parents[3]
if str(_IMPORT_ROOT) not in sys.path:
    sys.path.insert(0, str(_IMPORT_ROOT))

from XPolicyLab.model_template import ModelTemplate  # noqa: E402
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root  # noqa: E402
from XPolicyLab.utils.process_data import (  # noqa: E402
    get_batch_size,
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)

# Permutations between canonical XPolicyLab/RoboTwin [left6, left_grip, right6, right_grip]
# and WebVLAPaliGemma compact slot order [left6, right6, left_grip, right_grip].
_ENV_TO_MODEL_QPOS = np.asarray([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13], dtype=np.int64)
_MODEL_TO_ENV_QPOS = np.asarray([0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13], dtype=np.int64)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_model_seed(model_cfg: dict[str, Any]) -> int:
    """Resolve diffusion sampling seed: explicit override, else 45 for Clean and 44 for Randomized."""
    env_seed = os.environ.get("WEBVLA_MODEL_SEED", "").strip()
    if env_seed:
        return int(env_seed)
    cfg_seed = model_cfg.get("model_seed")
    if cfg_seed is not None and str(cfg_seed).strip().lower() not in {"", "null", "none", "auto"}:
        return int(cfg_seed)

    seed_clean = int(model_cfg.get("model_seed_clean") or 45)
    seed_rand = int(model_cfg.get("model_seed_randomized") or 44)

    hints: list[str] = []
    for k in ("task_config", "bench_name", "ckpt_name"):
        val = model_cfg.get(k)
        if val:
            hints.append(str(val).lower())
    for env_k in ("WEBVLA_TASK_CONFIG", "ROBOTWIN_TASK_CONFIG"):
        val = os.environ.get(env_k, "").strip()
        if val:
            hints.append(val.lower())
    args_file = os.environ.get("ROBOTWIN_EVAL_ARGS_FILE", "").strip()
    if args_file and Path(args_file).is_file():
        try:
            hints.append(Path(args_file).read_text(encoding="utf-8", errors="ignore").lower())
        except OSError:
            pass

    joined = " ".join(hints)
    if "demo_randomized" in joined or "randomized" in joined:
        return seed_rand
    return seed_clean


def _locate_webvla_root(model_cfg: dict[str, Any]) -> Path:
    import importlib.util

    editable_root = None
    spec = importlib.util.find_spec("starVLA")
    if spec is not None and spec.origin:
        editable_root = Path(spec.origin).resolve().parents[1]

    candidates = [
        model_cfg.get("webvla_repo_root"),
        os.environ.get("WEBVLA_REPO_ROOT"),
        _POLICY_DIR / "source_webvla",
        _POLICY_DIR.parents[2],
        editable_root,
    ]
    for cand in candidates:
        if cand:
            p = Path(str(cand)).expanduser().resolve()
            if (p / "starVLA").is_dir() and (p / "web_vla").is_dir():
                return p
    raise FileNotFoundError(
        "Could not locate Web-VLA source root (`starVLA/` + `web_vla/`). "
        "Run `pip install -e . --no-deps` in `webvla-robotwin`, set `WEBVLA_REPO_ROOT`, "
        "or place source at `policy/Web_VLA/source_webvla`."
    )


def _resolve_ckpt_pt(model_cfg: dict[str, Any], webvla_root: Path) -> Path:
    explicit_file = model_cfg.get("checkpoint_file") or os.environ.get("WEBVLA_CHECKPOINT_FILE")
    if explicit_file and str(explicit_file) not in ("null", "None", ""):
        p = Path(str(explicit_file)).expanduser().resolve()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Explicit checkpoint_file does not exist: {p}")

    ckpt_name = str(model_cfg.get("ckpt_name") or "sft_after")
    is_explicit_path = ("/" in ckpt_name) or ckpt_name.startswith((".", "~"))
    try:
        ckpt_root = resolve_checkpoint_root(model_cfg, _POLICY_DIR / "checkpoints")
    except FileNotFoundError:
        if is_explicit_path:
            raise
        ckpt_root = None

    search_roots = []
    if ckpt_root is not None:
        search_roots.append(Path(ckpt_root))
    if not is_explicit_path:
        search_roots.extend([
            _POLICY_DIR / "checkpoints" / ckpt_name,
            _POLICY_DIR / "weights" / ckpt_name,
            webvla_root / "weights" / ckpt_name,
        ])
    for root in search_roots:
        if root.is_file() and root.suffix in {".pt", ".safetensors"}:
            return root.resolve()
        for sub in ("checkpoints/pytorch_model.pt", "final_model/pytorch_model.pt", "checkpoints/steps_90000_pytorch_model.pt", "pytorch_model.pt"):
            cand = root / sub
            if cand.is_file():
                return cand.resolve()
    raise FileNotFoundError(
        f"Could not find checkpoint `.pt` under {search_roots}. "
        "Run `bash download_weights.sh` first or pass `ckpt_name` / `checkpoint_file`."
    )


def _to_uint8_rgb(arr: Any) -> np.ndarray:
    # Server already decoded image buffers to RGB arrays; copy read-only views safely.
    image = np.array(arr, copy=True)
    if image.ndim != 3:
        raise ValueError(f"Expected 3D image array, got shape {image.shape}")
    if image.shape[0] in (1, 3) and image.shape[-1] not in (1, 3):
        image = np.transpose(image, (1, 2, 0))
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    if image.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel RGB array, got shape {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        image = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = image.astype(np.uint8)
    return image


def _extract_rgb_camera(observation: dict[str, Any], candidates: tuple[str, ...]) -> np.ndarray:
    vision = observation.get("vision", {})
    for name in candidates:
        if name not in vision:
            continue
        cam = vision[name]
        if isinstance(cam, dict):
            for k in ("color", "rgb", "colors"):
                if k in cam:
                    return _to_uint8_rgb(cam[k])
        else:
            return _to_uint8_rgb(cam)
    # Fallback for debug environments with synthetic single-camera names
    if vision:
        first_cam = next(iter(vision.values()))
        if isinstance(first_cam, dict):
            for k in ("color", "rgb", "colors"):
                if k in first_cam:
                    return _to_uint8_rgb(first_cam[k])
        return _to_uint8_rgb(first_cam)
    raise KeyError(f"Missing camera {candidates} in observation vision keys {list(vision.keys())}")


class Model(ModelTemplate):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        self.model_cfg = dict(model_cfg)
        self.action_type = str(self.model_cfg.get("action_type") or "joint")
        if self.action_type != "joint":
            raise ValueError(f"Web-VLA supports action_type='joint', got {self.action_type!r}")

        self.env_cfg_type = self.model_cfg.get("env_cfg_type")
        if not self.env_cfg_type:
            raise ValueError("env_cfg_type is required.")

        self.robot_action_dim_info = get_robot_action_dim_info(self.env_cfg_type)
        self.batch_size = get_batch_size(self.env_cfg_type) if self.model_cfg.get("eval_batch") else 1
        self.action_dim = sum(self.robot_action_dim_info["arm_dim"]) + sum(self.robot_action_dim_info["ee_dim"])
        if self.action_dim != 14:
            raise ValueError(f"Web-VLA dual-arm checkpoint expects 14-DoF joint space (aloha_agilex / arx_x5), got {self.action_dim}")

        self.webvla_root = _locate_webvla_root(self.model_cfg)
        if str(self.webvla_root) not in sys.path:
            sys.path.insert(0, str(self.webvla_root))

        from starVLA.utils.checkpoint_metadata import read_mode_config
        from starVLA.utils.robotwin_hetero import ACTION_SLOTS, STATE_SLOTS

        self._action_slots = ACTION_SLOTS
        self._state_slots = STATE_SLOTS
        self.ckpt_path = _resolve_ckpt_pt(self.model_cfg, self.webvla_root)
        self.vla_cfg, norm_stats = read_mode_config(self.ckpt_path)

        stats_key = next(iter(norm_stats.keys()))
        block = norm_stats[stats_key]
        act_stats = block.get("abs", {}).get("action") if "abs" in block else block["action"]
        st_stats = block["state"]

        self.state_mean = np.asarray(st_stats["mean"], dtype=np.float32)
        self.state_std = np.asarray(st_stats["std"], dtype=np.float32)
        self.action_mean = np.asarray(act_stats["mean"], dtype=np.float32)
        self.action_std = np.asarray(act_stats["std"], dtype=np.float32)
        self.action_mask = np.asarray(act_stats.get("mask", [True] * 12 + [False, False]), dtype=bool)

        self.action_chunk_size = int(self.vla_cfg["framework"]["action_model"]["future_action_window_size"]) + 1
        self.execute_horizon = int(self.model_cfg.get("execute_horizon") or 16)
        self.num_ddim_steps = int(self.model_cfg.get("num_ddim_steps") or 20)
        self.cfg_scale = float(self.model_cfg.get("cfg_scale") if self.model_cfg.get("cfg_scale") is not None else 1.0)
        self.model_seed = _resolve_model_seed(self.model_cfg)
        self.image_size = (224, 224)
        _seed_everything(self.model_seed)

        # Support low-memory structural smoke verification on CPU-only CI/devboxes without GPU
        self._dry_run = os.environ.get("WEBVLA_DRY_RUN_NO_WEIGHTS", "0") == "1"
        if self._dry_run:
            from starVLA.model.framework.VLM4A.WebVLAPaliGemma import _read_torch_checkpoint_key_shapes

            key_shapes = _read_torch_checkpoint_key_shapes(self.ckpt_path)
            if not key_shapes or len(key_shapes) < 100:
                raise RuntimeError(f"Checkpoint header verification failed for {self.ckpt_path}")
            self.vla = None
            self.device = torch.device("cpu")
            print(f"[Web-VLA] Dry-run verified {len(key_shapes)} tensors in {self.ckpt_path}")
        else:
            from starVLA.model.framework.base_framework import baseframework

            self.vla = baseframework.from_pretrained(str(self.ckpt_path))
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if bool(self.model_cfg.get("use_bf16", True)) and self.device.type == "cuda":
                self.vla = self.vla.to(device=self.device, dtype=torch.bfloat16)
            else:
                self.vla = self.vla.to(device=self.device)
            self.vla.eval()

        self.obs_by_env: dict[int, dict[str, Any]] = {}
        self._latest_env_idx_list: list[int] = [0]

    def _prepare_example(self, observation: dict[str, Any]) -> dict[str, Any]:
        imgs = [
            _extract_rgb_camera(observation, ("cam_head", "head_camera", "cam_high")),
            _extract_rgb_camera(observation, ("cam_left_wrist", "left_camera")),
            _extract_rgb_camera(observation, ("cam_right_wrist", "right_camera")),
        ]
        imgs = [cv2.resize(im, self.image_size, interpolation=cv2.INTER_AREA) for im in imgs]

        instruction = observation.get("instruction")
        if instruction in (None, ""):
            instruction = observation.get("instructions", "")
        if isinstance(instruction, (list, tuple)):
            instruction = instruction[0] if instruction else ""
        if not instruction:
            instruction = str(self.model_cfg.get("task_name") or "").replace("_", " ")

        env_qpos = pack_robot_state(
            observation,
            self.action_type,
            self.robot_action_dim_info,
            source_type="obs",
        ).astype(np.float32).reshape(-1)
        model_qpos = env_qpos[_ENV_TO_MODEL_QPOS]

        norm_qpos = model_qpos.copy()
        cont = self.action_mask & (self.state_std > 0)
        norm_qpos[cont] = (model_qpos[cont] - self.state_mean[cont]) / self.state_std[cont]

        packed_state = np.zeros((212,), dtype=np.float32)
        packed_state[self._state_slots] = norm_qpos
        state_mask = np.zeros((212,), dtype=bool)
        state_mask[self._state_slots] = True
        action_mask = np.zeros((self.action_chunk_size, 192), dtype=bool)
        action_mask[:, self._action_slots] = True

        return {
            "lang": str(instruction),
            "image": imgs,
            "state": packed_state[None, :],
            "state_mask": state_mask,
            "action_mask": action_mask,
            "fov": np.asarray([1.0, 1.0], dtype=np.float32),
            "raw_env_qpos": env_qpos,
        }

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        self._latest_env_idx_list = []
        for idx, obs in enumerate(obs_list):
            env_idx = int(obs.get("env_idx", idx))
            self._latest_env_idx_list.append(env_idx)
            self.obs_by_env[env_idx] = self._prepare_example(obs)

    def _predict_env_chunk(self, example: dict[str, Any]) -> list[dict[str, np.ndarray]]:
        if self._dry_run:
            norm_192 = np.zeros((self.action_chunk_size, 192), dtype=np.float32)
        else:
            with torch.inference_mode():
                out = self.vla.predict_action(
                    examples=[example],
                    use_ddim=True,
                    num_ddim_steps=self.num_ddim_steps,
                    cfg_scale=self.cfg_scale,
                )
            norm_192 = np.asarray(out["normalized_actions"][0], dtype=np.float32)

        norm_14 = norm_192[: self.execute_horizon, self._action_slots]
        raw_model_14 = np.where(
            self.action_mask,
            norm_14 * self.action_std + self.action_mean,
            (norm_14 > 0.49).astype(np.float32),
        )
        raw_env_14 = raw_model_14[:, _MODEL_TO_ENV_QPOS]
        return [
            unpack_robot_state(
                step_vec.astype(np.float32),
                self.action_type,
                self.robot_action_dim_info,
                source_type="obs",
            )
            for step_vec in raw_env_14
        ]

    def get_action(self) -> list[dict[str, np.ndarray]]:
        env_idx = self._latest_env_idx_list[0]
        return self._predict_env_chunk(self.obs_by_env[env_idx])

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        indices = env_idx_list if env_idx_list is not None else self._latest_env_idx_list
        if not indices:
            indices = list(range(self.batch_size))
        results = []
        for env_idx in indices:
            ex = self.obs_by_env.get(int(env_idx))
            if ex is None and self.obs_by_env:
                ex = next(iter(self.obs_by_env.values()))
            if ex is None:
                raise RuntimeError("update_obs / update_obs_batch must be called before get_action_batch")
            results.append(self._predict_env_chunk(ex))
        return results

    def reset(self) -> None:
        self.obs_by_env.clear()
        self._latest_env_idx_list = [0]
