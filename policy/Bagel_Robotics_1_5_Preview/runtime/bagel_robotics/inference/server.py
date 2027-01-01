"""RoboDojo / XPolicyLab deployment runtime: asset verification, deterministic backend, WebSocket episode loop, and Model adapter."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

import numpy as np

from bagel_robotics.episode import (
    SKIP_VISION_FIELD,
    client_id_from,
    eval_one_episode,
    fast_exact_enabled,
    observation_history_from,
    skips_vision,
)
from bagel_robotics.inference.temporal_ensemble import TemporalEnsemble

RESOURCES_DIR = Path(__file__).resolve().parent.parent / "resources"
BUNDLE_ENV_ALIASES = ("BAGEL_BUNDLE",)
WAN_ENV_ALIASES = ("BAGEL_WAN_ROOT",)
OVERRIDABLE_KEYS = {"replan_steps", "num_inference_steps", "sigma_shift", "temporal_ensemble"}

FIXED_SETTINGS: dict[str, Any] = {
    "bench_name": "RoboDojo",
    "env_cfg_type": "arx_x5",
    "action_type": "ee",
    "protocol": "ws",
    "eval_batch": False,
    "mixed_precision": "bf16",
    "action_horizon": 32,
    "replan_steps": 16,
    "num_inference_steps": 10,
    "sigma_shift": 1.0,
    "deployment_adapter": "robodojo_ee16",
    "temporal_ensemble": {
        "enabled": True,
        "new_weight": 0.9,
        "old_weight": 0.1,
    },
}


def load_manifest(path: str | Path | None = None) -> dict[str, Any]:
    """Load the pinned Bagel-Robotics-1.5-Preview manifest or an exported bundle's `artifact_manifest.json`."""
    raw = json.loads(Path(path or (RESOURCES_DIR / "artifacts.json")).read_text(encoding="utf-8"))
    if "files" not in raw and isinstance(raw.get("inference"), dict):
        return dict(raw["inference"])
    return raw


MANIFEST = load_manifest()


def file_digest(path: str | Path, algorithm: str = "sha256", git_blob: bool = False) -> str:
    path = Path(path)
    digest = hashlib.new(algorithm)
    if git_blob:
        digest.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle(
    bundle: str | Path,
    *,
    full_hash: bool = True,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify a checkpoint bundle against an explicit manifest, its bundled `artifact_manifest.json`, or `MANIFEST`."""
    bundle = Path(bundle).expanduser().resolve()
    if manifest is None:
        local_manifest = bundle / "artifact_manifest.json"
        manifest = load_manifest(local_manifest) if local_manifest.is_file() else MANIFEST
    for name, expected in manifest["files"].items():
        path = bundle / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint artifact: {path}")
        if path.stat().st_size != expected["size"]:
            raise ValueError(f"Checkpoint size mismatch: {name}")
        if full_hash or name not in {"action.pt", "video.pt"}:
            if file_digest(path) != expected["sha256"]:
                raise ValueError(f"Checkpoint SHA-256 mismatch: {name}")
    receipt = json.loads((bundle / "COMPLETE.json").read_text(encoding="utf-8"))
    if receipt.get("identity") != manifest["checkpoint_identity"] or receipt.get("update") != manifest["update"]:
        raise ValueError("Checkpoint identity does not match the configured model")
    architecture = json.loads((bundle / "compact_architecture.json").read_text(encoding="utf-8"))
    video_params = int(manifest.get("video_parameters", MANIFEST["video_parameters"]))
    if architecture.get("schema") != "vpp2-compact-channels-v1" or architecture.get("parameters") != video_params:
        raise ValueError("Unexpected compact architecture")
    return {
        "checkpoint_identity": receipt["identity"],
        "update": manifest["update"],
        "files": len(manifest["files"]),
        "full_hash": full_hash,
    }


def verify_wan(
    wan_root: str | Path,
    *,
    full_hash: bool = True,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    wan_spec = (manifest or {}).get("wan") or MANIFEST["wan"]
    wan_root = Path(wan_root).expanduser().resolve()
    prefix = "checkpoints/Wan2.1-I2V-14B-480P/"
    for entry in wan_spec["files"]:
        path = wan_root / entry["rfilename"].removeprefix(prefix)
        if not path.is_file():
            raise FileNotFoundError(f"Missing encoder asset: {path}")
        if path.stat().st_size != entry["size"]:
            raise ValueError(f"Encoder asset size mismatch: {path.name}")
        if full_hash:
            lfs = entry.get("lfs")
            actual = file_digest(path, "sha256" if lfs else "sha1", git_blob=not bool(lfs))
            expected = lfs["sha256"] if lfs else entry["blobId"]
            if actual != expected:
                raise ValueError(f"Encoder asset checksum mismatch: {path.name}")
    return {
        "repo": wan_spec["repo"],
        "revision": wan_spec["revision"],
        "files": len(wan_spec["files"]),
        "full_hash": full_hash,
    }


def configure_backend(seed: int) -> dict[str, Any]:
    """Enforce deterministic cuBLAS, cuDNN, and PyTorch RNG state on the policy server."""
    if os.environ.get("PYTHONHASHSEED") != "1":
        raise RuntimeError("Launch Python with PYTHONHASHSEED=1 (see setup_eval_policy_server.sh)")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("Launch Python with CUBLAS_WORKSPACE_CONFIG=:4096:8")
    import torch

    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=False)
    return {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def validate_settings(model_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(model_cfg)
    for key, expected in FIXED_SETTINGS.items():
        if key in OVERRIDABLE_KEYS:
            cfg.setdefault(key, expected)
            continue
        actual = cfg.get(key, expected)
        if actual != expected:
            raise ValueError(f"Policy requires {key}={expected!r}; got {actual!r}")
        cfg[key] = expected
    replan_steps = int(cfg.get("replan_steps", 16))
    if replan_steps < 1 or 32 % replan_steps != 0:
        raise ValueError(f"replan_steps must divide 32, got {replan_steps}")
    cfg["replan_steps"] = replan_steps
    cfg["num_inference_steps"] = int(cfg.get("num_inference_steps", 10))
    cfg["sigma_shift"] = float(cfg.get("sigma_shift", 1.0))
    cfg["normalize_chunk0_quat"] = bool(cfg.get("normalize_chunk0_quat", False))
    cfg["sharp_gripper"] = bool(cfg.get("sharp_gripper", False))
    cfg["clip_condition_mode"] = str(cfg.get("clip_condition_mode", "anchor")).strip().lower()
    cfg["clip_current_weight"] = float(cfg.get("clip_current_weight", 0.0))
    seed = cfg.get("seed", 1)
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer supplied by the evaluator")
    cfg["seed"] = seed
    cfg.setdefault("ckpt_name", "default")
    cfg.setdefault("video_parameters", MANIFEST["video_parameters"])
    return cfg


def prepare_model_config(model_cfg: dict[str, Any], policy_dir: str | Path | None = None) -> dict[str, Any]:
    from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root

    policy_dir = Path(policy_dir or Path.cwd())
    cfg = validate_settings(model_cfg)
    explicit = next((os.environ[name] for name in BUNDLE_ENV_ALIASES if os.environ.get(name)), None) or cfg.get(
        "bundle_path"
    )
    lookup = dict(cfg)
    if explicit:
        lookup["model_path"] = explicit
    bundle = Path(resolve_checkpoint_root(lookup, policy_dir / "checkpoints", policy_dir=policy_dir)).resolve()
    if cfg.get("artifact_manifest"):
        manifest_path = Path(str(cfg["artifact_manifest"])).expanduser()
        if not manifest_path.is_absolute():
            manifest_path = policy_dir / manifest_path
        manifest = load_manifest(manifest_path)
    elif (bundle / "artifact_manifest.json").is_file():
        manifest = load_manifest(bundle / "artifact_manifest.json")
    elif (policy_dir / "artifact_manifest.json").is_file():
        manifest = load_manifest(policy_dir / "artifact_manifest.json")
    else:
        manifest = MANIFEST
    wan_root = next((os.environ[name] for name in WAN_ENV_ALIASES if os.environ.get(name)), None) or cfg.get(
        "wan_model_dir"
    )
    if not wan_root:
        wan_root = policy_dir / "checkpoints/Wan2.1-I2V-14B-480P"
    verification = {
        "checkpoint": verify_bundle(bundle, manifest=manifest),
        "encoders": verify_wan(wan_root, manifest=manifest),
    }
    print("[Bagel-Robotics] " + json.dumps(verification), flush=True)
    cfg.update(
        checkpoint_path=str(bundle / "action.pt"),
        video_checkpoint_path=str(bundle / "video.pt"),
        dataset_stats_path=str(bundle / "dataset_stats.json"),
        wan_model_dir=str(Path(wan_root).expanduser().resolve()),
        video_parameters=int(manifest.get("video_parameters", MANIFEST["video_parameters"])),
    )
    return cfg


# ---------------------------------------------------------------------------
# Server-side XPolicyLab Model (`model.py` entrypoint)
# ---------------------------------------------------------------------------
def _is_none_like(value: Any) -> bool:
    if value is None:
        return True
    return isinstance(value, str) and value.strip().lower() in {"", "none", "null"}


def _standardize_rgb(image: np.ndarray, *, resize: bool = True) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Expected HWC image with 3 channels, got {image.shape}")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if resize and image.shape[:2] != (240, 320):
        import cv2

        image = cv2.resize(image, (320, 240), interpolation=cv2.INTER_AREA)
    if resize and image.shape != (240, 320, 3):
        raise ValueError(f"Expected standardized RGB shape (240, 320, 3), got {image.shape}")
    return image


def _get_instruction(obs: dict[str, Any], fallback: str) -> str:
    value = obs.get("task_instruction")
    if value is None:
        value = obs.get("instruction", obs.get("instructions"))
    if isinstance(value, (list, tuple)):
        return str(value[0]) if value else fallback
    if value is None:
        return fallback
    if hasattr(value, "item"):
        value = value.item()
    text = str(value).strip()
    return text if text else fallback


try:
    from XPolicyLab.model_template import ModelTemplate as _BaseModelTemplate
except ImportError:  # Allows importing `bagel_robotics.inference.server` outside XPolicyLab environments
    _BaseModelTemplate = object  # type: ignore[misc,assignment]


class Model(_BaseModelTemplate):
    """XPolicyLab policy server wrapper with per-client virtual environment isolation and TemporalEnsemble."""

    def __init__(self, model_cfg: dict[str, Any], policy_dir: str | Path | None = None):
        from XPolicyLab.utils.process_data import get_robot_action_dim_info
        from bagel_robotics.inference.policy import get_model

        self.model_cfg = prepare_model_config(model_cfg, policy_dir or Path.cwd())
        self.backend_settings = configure_backend(self.model_cfg["seed"])
        info = get_robot_action_dim_info(self.model_cfg["env_cfg_type"])
        if len(info["arm_dim"]) != 2 or list(info["ee_dim"]) != [1, 1]:
            raise ValueError("The checkpoint requires two arms and one gripper value per arm")
        self.robot_action_dim_info = info
        self.action_dim = sum(7 + int(d) for d in info["ee_dim"])
        if self.action_dim != 16:
            raise ValueError("Checkpoint action width differs from the registered robot")
        self.action_type = self.model_cfg["action_type"]
        if (
            self.action_type != "ee"
            or self.model_cfg.get("deployment_adapter", "robodojo_ee16") != "robodojo_ee16"
        ):
            raise ValueError("This adapter only supports RoboDojo EE16")
        self.env_cfg_type = self.model_cfg["env_cfg_type"]
        self.action_horizon = 1
        self.replan_steps = int(self.model_cfg.get("replan_steps") or 16)
        self.default_instruction = str(
            self.model_cfg.get("default_instruction")
            or self.model_cfg.get("prompt")
            or "follow the instruction"
        )
        self.deployment_adapter = (
            str(self.model_cfg.get("deployment_adapter") or "robodojo_ee16").strip().lower()
        )
        self.last_obs = None
        self.last_instruction = self.default_instruction
        self.model = None
        self._request_context: dict[str, Any] = {}
        self._virtual_env_ids: dict[Any, int] = {}
        self._next_virtual_env_id = 0
        self._client_last_use: dict[Any, int] = {}
        self._client_use_counter = 0
        self._max_retained_clients = int(self.model_cfg.get("max_retained_clients") or 64)
        self._last_infer_step: dict[int, int] = {}
        self.history_guard_duplicates = 0
        self.history_guard_mismatches = 0
        self._active_client: Any = None
        self._seen_client_ids = False
        self._last_obs_by_client: dict[Any, Any] = {}
        self._last_instruction_by_client: dict[Any, str] = {}
        self._last_virtual_by_client: dict[Any, int] = {}
        self._infer_count_by_virtual: dict[int, int] = {}
        self._ensemble_by_virtual: dict[int, TemporalEnsemble] = {}
        self._last_ensemble = None

        checkpoint_path = self.model_cfg.get("checkpoint_path") or self.model_cfg.get("ckpt_setting")
        dataset_stats_path = self.model_cfg.get("dataset_stats_path")
        if _is_none_like(checkpoint_path):
            raise FileNotFoundError("Set checkpoint_path or ckpt_setting to deploy Bagel Robotics policy.")
        if _is_none_like(dataset_stats_path):
            raise FileNotFoundError("Set dataset_stats_path to deploy Bagel Robotics policy.")

        upstream_cfg = dict(self.model_cfg)
        upstream_cfg["ckpt_setting"] = str(Path(checkpoint_path).expanduser().resolve())
        upstream_cfg["dataset_stats_path"] = str(Path(dataset_stats_path).expanduser().resolve())
        self.model = get_model(upstream_cfg)
        video = self.model.model.video_expert
        if sum(p.numel() for p in video.parameters()) != self.model_cfg["video_parameters"]:
            raise ValueError("Loaded video expert does not match the configured compact architecture")
        if any("mask_logits" in name for name, _ in video.named_parameters()):
            raise ValueError("Unexpected mask parameters in the inference model")
        self.action_horizon = int(self.model.action_horizon)
        self.replan_steps = int(self.model.replan_steps)
        if self.action_horizon != 32 or 32 % self.replan_steps != 0:
            raise ValueError(
                f"Expected horizon 32 divisible by replan_steps, got ({self.action_horizon}, {self.replan_steps})"
            )
        te_cfg = dict(self.model_cfg.get("temporal_ensemble") or {"enabled": True})
        if not te_cfg.get("enabled", True):
            raise ValueError("Temporal ensemble must remain enabled")
        self._ensemble_kwargs = {
            "horizon": self.action_horizon,
            "replan_steps": self.replan_steps,
            "mode": te_cfg.get("mode", "two_chunk"),
            "new_weight": float(te_cfg.get("new_weight", 0.9)),
            "old_weight": float(te_cfg.get("old_weight", 0.1)),
            "decay": float(te_cfg.get("decay", 1.3862943611198906)),
            "normalize_chunk0_quat": bool(self.model_cfg.get("normalize_chunk0_quat", False)),
            "sharp_gripper": bool(self.model_cfg.get("sharp_gripper", False)),
        }
        print(
            "[Bagel-Robotics] policy_name="
            + str(self.model_cfg.get("policy_name"))
            + " shift="
            + str(self.model.sigma_shift)
            + " steps="
            + str(self.model.num_inference_steps)
            + " replan="
            + str(self.replan_steps)
            + " clip_mode="
            + str(self.model.clip_condition_mode)
            + " clip_w="
            + str(self.model.clip_current_weight)
            + f" fast_exact={fast_exact_enabled()}"
            + " ensemble="
            + str(self._ensemble_kwargs),
            flush=True,
        )

    @staticmethod
    def _pack_robodojo_ee16_state(obs: dict[str, Any]) -> np.ndarray:
        state = obs["state"]
        parts = []
        for side in ("left", "right"):
            pose = np.asarray(state[f"{side}_ee_pose"], dtype=np.float32).reshape(7)
            gripper = np.asarray(state[f"{side}_ee_joint_state"], dtype=np.float32).reshape(1)
            parts.extend((pose, gripper))
        packed = np.concatenate(parts, axis=0)
        if packed.shape != (16,):
            raise ValueError(f"Expected RoboDojo EE state [16], got {packed.shape}")
        return packed

    @staticmethod
    def _unpack_robodojo_ee16_actions(actions: np.ndarray) -> list[dict[str, np.ndarray]]:
        packed = np.asarray(actions, dtype=np.float32)
        if packed.ndim == 1:
            packed = packed[None, :]
        if packed.ndim != 2 or packed.shape[1] != 16:
            raise ValueError(f"Expected RoboDojo EE actions [T,16], got {packed.shape}")
        return [
            {
                "left_ee_pose": action[0:7],
                "left_ee_joint_state": action[7:8],
                "right_ee_pose": action[8:15],
                "right_ee_joint_state": action[15:16],
            }
            for action in packed
        ]

    def _encode_observation(self, obs: dict[str, Any]) -> dict[str, Any]:
        if skips_vision(obs):
            return {
                "env_idx": self._virtual_env_idx(int(obs.get("env_idx", 0))),
                SKIP_VISION_FIELD: True,
                "observation": None,
                "joint_action": {"vector": self._pack_robodojo_ee16_state(obs)},
            }
        vision = obs["vision"]
        return {
            "env_idx": self._virtual_env_idx(int(obs.get("env_idx", 0))),
            "observation": {
                "head_camera": {"rgb": _standardize_rgb(vision["cam_head"]["color"], resize=False)},
                "left_camera": {"rgb": _standardize_rgb(vision["cam_left_wrist"]["color"], resize=False)},
                "right_camera": {"rgb": _standardize_rgb(vision["cam_right_wrist"]["color"], resize=False)},
            },
            "joint_action": {"vector": self._pack_robodojo_ee16_state(obs)},
        }

    def _bind_client(self, obs: Any) -> None:
        client_id = client_id_from(obs) if isinstance(obs, dict) else None
        if client_id is None:
            self._active_client = None
            return
        self._seen_client_ids = True
        self._active_client = ("client", str(client_id))

    def _client_key(self) -> Any:
        if getattr(self, "_active_client", None) is not None:
            return self._active_client
        context = getattr(self, "_request_context", None) or {}
        return (context.get("evaluation_id"), context.get("trial_id"))

    def _forget_virtual(self, virtual: int) -> None:
        self._last_infer_step.pop(virtual, None)
        self._infer_count_by_virtual.pop(virtual, None)
        self._ensemble_by_virtual.pop(virtual, None)
        self._last_ensemble = None
        if self.model is not None and hasattr(self.model, "reset_env"):
            self.model.reset_env(virtual)

    def _virtual_env_idx(self, env_idx: int) -> int:
        client = self._client_key()
        self._client_use_counter += 1
        self._client_last_use[client] = self._client_use_counter
        key = (client, int(env_idx))
        virtual = self._virtual_env_ids.get(key)
        if virtual is None:
            virtual = self._next_virtual_env_id
            self._next_virtual_env_id += 1
            self._virtual_env_ids[key] = virtual
            self._evict_stale_clients()
        return virtual

    def _evict_stale_clients(self) -> None:
        clients = {key[0] for key in self._virtual_env_ids}
        excess = len(clients) - self._max_retained_clients
        if excess <= 0:
            return
        current = self._client_key()
        stale = sorted(
            (c for c in clients if c != current), key=lambda c: self._client_last_use.get(c, 0)
        )[:excess]
        for client in stale:
            for key in [k for k in self._virtual_env_ids if k[0] == client]:
                self._forget_virtual(self._virtual_env_ids.pop(key))
            self._client_last_use.pop(client, None)
            self._last_obs_by_client.pop(client, None)
            self._last_instruction_by_client.pop(client, None)
            self._last_virtual_by_client.pop(client, None)

    def set_request_context(self, context: dict[str, Any] | None) -> None:
        self._request_context = dict(context or {})
        if self.model is not None and hasattr(self.model, "set_request_context"):
            self.model.set_request_context(self._request_context)

    def _remember(self, encoded: dict[str, Any], raw_obs: dict[str, Any]) -> None:
        client = self._client_key()
        self.last_obs = encoded
        self.last_instruction = _get_instruction(raw_obs, self.default_instruction)
        self._last_obs_by_client[client] = self.last_obs
        self._last_instruction_by_client[client] = self.last_instruction
        self._last_virtual_by_client[client] = encoded["env_idx"]

    def update_obs(self, obs: dict[str, Any]) -> None:
        self._bind_client(obs)
        observation_history = observation_history_from(obs)
        if observation_history:
            step = (self._request_context or {}).get("step")
            virtual = self._virtual_env_idx(int(obs.get("env_idx", 0)))
            if step is not None:
                last = self._last_infer_step.get(virtual)
                if last is not None and int(step) <= last:
                    self.history_guard_duplicates += 1
                    print(
                        f"[Bagel-Robotics][history-guard] duplicate infer step={step} "
                        f"last={last} client={self._client_key()} "
                        f"total_duplicates={self.history_guard_duplicates}",
                        flush=True,
                    )
                    current = observation_history[-1]
                    self._remember(self._encode_observation(current), current)
                    self._infer_count_by_virtual[virtual] = max(
                        0, self._infer_count_by_virtual.get(virtual, 0) - 1
                    )
                    return
                self._last_infer_step[virtual] = int(step)
            valid_history = [h for h in observation_history if isinstance(h, dict)]
            encoded_list = []
            for history_obs in valid_history:
                encoded = self._encode_observation(history_obs)
                self._remember(encoded, history_obs)
                encoded_list.append(encoded)
            if self.model is not None:
                if hasattr(self.model, "observe_batch"):
                    self.model.observe_batch(encoded_list)
                elif hasattr(self.model, "observe"):
                    for h_idx, encoded in enumerate(encoded_list):
                        self.model.observe(encoded, need_gpu_latest=(h_idx == len(encoded_list) - 1))
            return
        encoded = self._encode_observation(obs)
        self._remember(encoded, obs)
        if self.model is not None and hasattr(self.model, "observe"):
            self.model.observe(encoded)

    def _check_history_alignment(self, virtual: int) -> None:
        count = self._infer_count_by_virtual.get(virtual, 0)
        self._infer_count_by_virtual[virtual] = count + 1
        model = self.model
        if model is None or not getattr(model, "history_condition_frames", 0):
            return
        recorded = getattr(model, "_history_step_by_env", {}).get(virtual)
        expected = int(self.replan_steps) * count
        if recorded != expected:
            self.history_guard_mismatches += 1
            print(
                f"[Bagel-Robotics][history-guard] MISMATCH inference={count} "
                f"recorded_obs_step={recorded} expected={expected} client={self._client_key()} "
                f"total_mismatches={self.history_guard_mismatches}",
                flush=True,
            )

    def _infer_actions(self, obs: dict[str, Any] | None, instruction: str) -> list[dict[str, np.ndarray]]:
        if obs is None:
            raise ValueError("No observation is available. Call update_obs() before get_action().")
        action_chunk = self.model._infer_action_chunk(obs, instruction)
        action_chunk = np.asarray(action_chunk, dtype=np.float32)
        if action_chunk.ndim == 1:
            action_chunk = action_chunk[None, :]
        virtual = int(obs["env_idx"])
        ensemble = self._ensemble_by_virtual.setdefault(virtual, TemporalEnsemble(**self._ensemble_kwargs))
        action_chunk = ensemble.apply(action_chunk)
        self._last_ensemble = ensemble.last_info
        return self._unpack_robodojo_ee16_actions(action_chunk)

    def get_action(self, obs: dict[str, Any] | None = None) -> list[dict[str, np.ndarray]]:
        if isinstance(obs, dict) and observation_history_from(obs):
            self.update_obs(obs)
        self._bind_client(obs)
        client = self._client_key()
        last_obs = self._last_obs_by_client.get(client, self.last_obs)
        instruction = self._last_instruction_by_client.get(client, self.last_instruction)
        virtual = self._last_virtual_by_client.get(client)
        if virtual is not None:
            self._check_history_alignment(virtual)
        return self._infer_actions(last_obs, instruction)

    def _reset_client_state(self, client: Any) -> None:
        for key in [k for k in self._virtual_env_ids if k[0] == client]:
            self._forget_virtual(self._virtual_env_ids.pop(key))
        self._last_obs_by_client.pop(client, None)
        self._last_instruction_by_client.pop(client, None)
        self._last_virtual_by_client.pop(client, None)

    def reset_client(self, obs: Any = None) -> None:
        self._bind_client(obs)
        client = self._client_key()
        self.last_obs = None
        self.last_instruction = self.default_instruction
        if self.model is not None and hasattr(self.model, "reset_env"):
            self._reset_client_state(client)
        elif self.model is not None:
            self.model.reset()

    def reset(self) -> None:
        self._active_client = None
        self._request_context = {}
        self._seen_client_ids = False
        self._next_virtual_env_id = 0
        self._client_use_counter = 0
        self.last_obs = None
        self.last_instruction = self.default_instruction
        for state in (
            self._virtual_env_ids,
            self._client_last_use,
            self._last_infer_step,
            self._infer_count_by_virtual,
            self._ensemble_by_virtual,
            self._last_obs_by_client,
            self._last_instruction_by_client,
            self._last_virtual_by_client,
        ):
            state.clear()
        self._last_ensemble = None
        self.history_guard_duplicates = 0
        self.history_guard_mismatches = 0
        if self.model is not None:
            self.model.reset()

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise NotImplementedError("The released compact policy is qualified for one environment per instance")
        self.update_obs(obs_list[0])

    def get_action_batch(self, env_idx_list: list[int] | None = None) -> list[list[dict[str, np.ndarray]]]:
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise NotImplementedError("The released compact policy is qualified for one environment per instance")
        return [self.get_action()]
