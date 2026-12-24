"""XPolicyLab websocket model entry point for a single environment."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from threading import Lock, Thread
from typing import Any
from uuid import UUID, uuid4

from longmech.agent.config import AgentConfig
from longmech.protocol import EpisodeFinished
from longmech.protocol.robodojo.xpolicylab_bridge import ActionBridge
from longmech.protocol.robodojo.xpolicylab_robodojo_rgb import (
    make_segmenter,
    run_debug,
    run_episode,
)
from longmech.runtime.freeze import FreezeVerificationError, validate_deployment_freeze

_LOG = logging.getLogger(__name__)

try:
    from XPolicyLab.model_template import ModelTemplate
except ImportError:  # Standalone unit tests run without an XPolicyLab checkout.
    class ModelTemplate:  # type: ignore[no-redef]
        """Minimal fallback matching XPolicyLab.model_template.ModelTemplate."""


class Model(ModelTemplate):
    def __init__(self, deploy_cfg: Mapping[str, Any]) -> None:
        if deploy_cfg.get("num_envs", 1) != 1:
            raise ValueError("LongMech requires num_envs == 1")
        if deploy_cfg.get("action_type", "joint") != "joint":
            raise ValueError("LongMech requires joint actions")
        if deploy_cfg.get("protocol", "ws") != "ws":
            raise ValueError("LongMech requires the websocket protocol")
        self._config = AgentConfig.from_deployment(deploy_cfg)
        self._debug = os.environ.get("EVAL_ENV_TYPE", "").lower() == "debug"
        freeze_cfg = deploy_cfg.get("freeze")
        is_submission = (
            isinstance(freeze_cfg, Mapping) and freeze_cfg.get("profile_role") == "submission"
        )
        require_freeze_env = os.environ.get("LONGMECH_REQUIRE_FREEZE")
        require_freeze = require_freeze_env == "1" or (
            require_freeze_env != "0" and is_submission and not self._debug
        )
        if require_freeze:
            remote = bool(os.environ.get("LONGMECH_SAM3_URL"))
            manifest = validate_deployment_freeze(
                deploy_cfg,
                require_locked=True,
                check_checkpoint_file=not remote,
                base_dir=Path(__file__).resolve().parent,
            )
            declared = AgentConfig.from_deployment({"agent": deploy_cfg["agent"]})
            if self._debug or self._config != declared:
                raise FreezeVerificationError(
                    "debug mode or agent overrides conflict with the freeze"
                )
            if manifest.model_snapshot is None:
                raise FreezeVerificationError("the deployment has no resolved model snapshot")
            self._config = replace(self._config, model=manifest.model_snapshot)
            self._segmenter = make_segmenter(
                checkpoint=manifest.sam3_checkpoint_path,
                sha256=manifest.sam3_checkpoint_sha256,
            )
        else:
            self._segmenter = None if self._debug else make_segmenter()
        self._port = ActionBridge()
        self._episode_id = uuid4()
        self._worker: Thread | None = None
        self._episode_lock = Lock()

    def reset(self) -> None:
        with self._episode_lock:
            self._close_current()
            if self._worker is not None and self._worker.is_alive():
                raise RuntimeError(
                    f"previous episode worker {self._episode_id} is still running"
                )
            # The next observation constructs a new backend, robot and custody ledger.
            self._port = ActionBridge()
            self._episode_id = uuid4()
            self._worker = None

    def update_obs(self, obs: dict[str, Any]) -> None:
        with self._episode_lock:
            try:
                self._port.update_obs(obs)
            except EpisodeFinished:
                # The host can close the port while the evaluator is applying an action.
                return
            if self._worker is None:
                self._worker = Thread(
                    target=self._run, args=(self._port, self._episode_id),
                    name="longmech-episode", daemon=True,
                )
                self._worker.start()

    def get_action(self) -> list[dict[str, list[float]]] | None:
        return self._port.get_action()

    def update_obs_batch(self, obs_list: list[dict[str, Any]]) -> None:
        if len(obs_list) != 1:
            raise ValueError("LongMech requires num_envs == 1")
        self.update_obs(obs_list[0])

    def get_action_batch(
        self, env_idx_list: list[int] | None = None
    ) -> list[list[dict[str, list[float]]] | None]:
        if env_idx_list is not None and len(env_idx_list) != 1:
            raise ValueError("LongMech requires num_envs == 1")
        return [self.get_action()]

    def close_episode(self) -> str | None:
        with self._episode_lock:
            self._close_current()
            if self._worker is not None and not self._worker.is_alive() and not self._debug:
                return str(self._episode_id)
            return None

    def _close_current(self) -> None:
        self._port.close()
        if self._worker is not None:
            # Give the child and MCP server time to stop and publish the audit record.
            self._worker.join(timeout=30)
            if self._worker.is_alive():
                _LOG.error("episode worker %s did not stop before timeout", self._episode_id)

    def _run(self, port: ActionBridge, episode_id: UUID) -> None:
        try:
            if self._debug:
                run_debug(port)
            else:
                result = run_episode(port, self._config, self._segmenter, episode_id=episode_id)
                _LOG.info(
                    "episode stopped (%s, %d turns, %d calls, spine=%s, refine=%s)",
                    result.reason,
                    result.turns,
                    result.calls,
                    self._config.spine_policy,
                    self._config.enable_refinement,
                )
        except EpisodeFinished:
            pass
        except Exception:
            _LOG.exception("episode worker failed")
        finally:
            port.close()
