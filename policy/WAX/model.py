from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import (
    get_robot_action_dim_info,
    pack_robot_state,
    unpack_robot_state,
)

from .checkpoint_identity import MANIFEST_SHA256, assert_checkpoint_manifest
from .robodojo_client_contract import (
    RAW_OBSERVATION_SCHEMA,
    build_raw_observation,
)

_CUR_DIR = Path(__file__).resolve().parent
_RUNTIME = _CUR_DIR / "runtime"
DEFAULT_UNNORM_KEY = "robodojo_arx_x5"


def resolve_artifact(cfg):
    config = dict(cfg)
    explicit = os.environ.get("WAX_CHECKPOINT")
    if explicit:
        config["model_path"] = explicit
    artifact = resolve_checkpoint_root(config, _CUR_DIR / "checkpoints", policy_dir=_CUR_DIR)
    assert_checkpoint_manifest(artifact)
    return artifact

class Model(ModelTemplate):
    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        self.action_type = self.model_cfg.get("action_type")
        if (self.model_cfg.get("bench_name"), self.model_cfg.get("env_cfg_type"), self.action_type) != (
            "RoboDojo", "arx_x5", "joint",
        ):
            raise ValueError("WAX supports RoboDojo / arx_x5 / joint")
        self.robot_action_dim_info = get_robot_action_dim_info(self.model_cfg["env_cfg_type"])
        self.action_dim = sum(self.robot_action_dim_info["arm_dim"]) + sum(self.robot_action_dim_info["ee_dim"])
        resolve_artifact(self.model_cfg)
        if str(_RUNTIME) not in sys.path:
            sys.path.insert(0, str(_RUNTIME))

        from wax.server.tools.websocket_policy_client import WebsocketClientPolicy
        from wax.observation.camera_geometry import AspectPadResize
        from wax.utils.video_memory import VideoMemoryConfig

        self.client = WebsocketClientPolicy(
            os.environ.get("WAX_BACKEND_HOST", "127.0.0.1"),
            int(os.environ.get("WAX_BACKEND_PORT", "5694")),
        )
        self.transform = AspectPadResize()
        self.memory_config = VideoMemoryConfig(num_history_frames=20, stride=30, source_fps=30)
        self.memory_by_env = {}
        server_meta = self.client.get_server_metadata()
        if server_meta.get("server_preprocessing") is not True:
            raise ValueError("RoboDojo raw observations require server_preprocessing=true")
        if server_meta.get("raw_observation_schema") != RAW_OBSERVATION_SCHEMA:
            raise ValueError(
                "RoboDojo raw observation schema mismatch: "
                f"expected {RAW_OBSERVATION_SCHEMA!r}, got {server_meta.get('raw_observation_schema')!r}"
            )
        if server_meta.get("proprio_enabled") is False:
            raise ValueError("RoboDojo raw observations always include state, but server proprioception is disabled")

        if server_meta.get("checkpoint_manifest_sha256") != MANIFEST_SHA256:
            raise ValueError("WAX backend is serving a different checkpoint")
        if server_meta.get("action_num_inference_steps") != 20 or server_meta.get("action_chunk_size") != 32:
            raise ValueError("WAX requires 20 denoising steps and 32-step chunks")
        memory = server_meta.get("video_memory", {})
        for key in ("num_history_frames", "stride", "source_fps"):
            if memory.get(key) != getattr(self.memory_config, key):
                raise ValueError(f"WAX backend video memory mismatch: {key}")
        self.execute_horizon = 32
        self.unnorm_key = DEFAULT_UNNORM_KEY

        self.obs_by_env: dict[int, dict[str, Any]] = {}
        self.previous_world_to_camera_by_env: dict[int, dict[str, np.ndarray]] = {}
        self.action_chunks_by_env: dict[int, np.ndarray] = {}
        self.cursor_by_env: dict[int, int] = {}
        self._latest_env_idx_list = [0]

        print(
            f"[wax] connected to WAX server, action_dim={self.action_dim}, "
            f"execute_horizon={self.execute_horizon}, "
            f"raw_schema={RAW_OBSERVATION_SCHEMA}, action_order=xpolicy, metadata={server_meta}"
        )

    def _convert_obs(self, observation: dict[str, Any]) -> dict[str, Any]:
        state = pack_robot_state(
            observation,
            self.action_type,
            self.robot_action_dim_info,
            source_type="obs",
        )
        converted_obs = build_raw_observation(
            observation,
            state=state,
            fallback_instruction=str(self.model_cfg.get("task_name", "")),
        )
        origin = np.asarray(observation["env_origin"], dtype=np.float32)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("RoboDojo requires one finite environment-origin vector")
        converted_obs["env_origin"] = np.ascontiguousarray(origin)
        return converted_obs

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        from wax.utils.video_memory import VideoMemoryBuffer

        self._latest_env_idx_list = []
        for obs in obs_list:
            env_idx = int(obs.get("env_idx", 0))
            self._latest_env_idx_list.append(env_idx)
            converted_obs = self._convert_obs(obs)
            camera_observations = converted_obs["camera_observations"]
            step = int(obs["memory_control_step"])
            memory = self.memory_by_env.setdefault(env_idx, VideoMemoryBuffer(self.memory_config))
            if not memory.frames or memory.frames[-1][0] != step:
                views = [
                    self.transform.transform(camera_observations[role]["image"], np.eye(3))
                    for role in ("left_wrist", "right_wrist", "head")
                ]
                memory.add(step, np.stack(views))
            converted_obs.update(memory.sample(step))
            current_world_to_camera = {
                camera_name: np.asarray(camera["T_world2cam"]).copy()
                for camera_name, camera in camera_observations.items()
            }
            previous_world_to_camera = self.previous_world_to_camera_by_env.get(env_idx)
            if previous_world_to_camera is not None:
                if previous_world_to_camera.keys() != current_world_to_camera.keys():
                    raise ValueError(
                        "camera set changed between observations: "
                        f"previous={sorted(previous_world_to_camera)}, "
                        f"current={sorted(current_world_to_camera)}"
                    )
                for camera_name, world_to_camera in previous_world_to_camera.items():
                    camera_observations[camera_name]["T_world2cam"] = world_to_camera
            self.previous_world_to_camera_by_env[env_idx] = current_world_to_camera
            self.obs_by_env[env_idx] = converted_obs

    def _infer_chunks(self, env_idx_list: list[int]) -> None:
        missing_envs = [env_idx for env_idx in env_idx_list if env_idx not in self.obs_by_env]
        if missing_envs:
            raise AssertionError(
                f"update_obs must be called before get_action for envs={missing_envs}"
            )

        vla_input = {
            "examples": [self.obs_by_env[env_idx] for env_idx in env_idx_list],
            "unnorm_key": self.unnorm_key,
        }
        response = self.client.predict_action(vla_input)
        if not response.get("ok", False):
            raise RuntimeError(f"WAX inference failed: {response.get('error', response)}")
        chunks = np.asarray(response["data"]["actions"], dtype=np.float32)
        if chunks.ndim != 3:
            raise ValueError(
                f"expected batched action chunks [B, T, {self.action_dim}], got {chunks.shape}"
            )
        if chunks.shape[0] != len(env_idx_list):
            raise ValueError(
                f"expected {len(env_idx_list)} action chunks, got {chunks.shape[0]}"
            )
        if chunks.shape[-1] != self.action_dim:
            raise ValueError(
                f"expected action dim {self.action_dim}, got {chunks.shape[-1]}"
            )
        if chunks.shape[1] < self.execute_horizon:
            raise ValueError(
                f"action chunk length {chunks.shape[1]} is shorter than "
                f"execute_horizon={self.execute_horizon}"
            )
        if not np.isfinite(chunks).all():
            raise ValueError("action chunks contain NaN or infinity")

        for env_idx, chunk in zip(env_idx_list, chunks, strict=True):
            self.action_chunks_by_env[env_idx] = chunk
            self.cursor_by_env[env_idx] = 0

    def _consume_action_vectors(self, env_idx: int) -> np.ndarray:
        chunk = self.action_chunks_by_env.get(env_idx)
        cursor = self.cursor_by_env.get(env_idx, self.execute_horizon)
        if chunk is None or cursor >= self.execute_horizon:
            raise AssertionError(f"action chunk for env_idx={env_idx} was not refreshed")

        actions = np.asarray(chunk[cursor : self.execute_horizon], dtype=np.float32)
        self.cursor_by_env[env_idx] = self.execute_horizon
        return actions

    def get_action(self):
        return self.get_action_batch(env_idx_list=[self._latest_env_idx_list[0]])[0]

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is None:
            env_idx_list = self._latest_env_idx_list
        env_idx_list = [int(env_idx) for env_idx in env_idx_list]
        envs_needing_chunk = [
            env_idx
            for env_idx in env_idx_list
            if self.action_chunks_by_env.get(env_idx) is None
            or self.cursor_by_env.get(env_idx, self.execute_horizon) >= self.execute_horizon
        ]
        if envs_needing_chunk:
            self._infer_chunks(envs_needing_chunk)
        action_vectors_by_env = [self._consume_action_vectors(env_idx) for env_idx in env_idx_list]
        chunk_lengths = {len(action_vectors) for action_vectors in action_vectors_by_env}
        if len(chunk_lengths) != 1:
            raise ValueError(f"active environments have mismatched action chunk lengths: {sorted(chunk_lengths)}")
        return [
            [
                unpack_robot_state(
                    action_vector,
                    self.action_type,
                    self.robot_action_dim_info,
                    source_type="obs",
                )
                for action_vector in action_vectors
            ]
            for action_vectors in action_vectors_by_env
        ]

    def reset(self):
        self.memory_by_env.clear()
        self.obs_by_env.clear()
        self.previous_world_to_camera_by_env.clear()
        self.action_chunks_by_env.clear()
        self.cursor_by_env.clear()
        self._latest_env_idx_list = [0]
