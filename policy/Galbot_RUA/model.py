"""XPolicyLab policy server adapter for Galbot-RUA."""
from __future__ import annotations

from concurrent.futures import Future
import os
from pathlib import Path
import sys
import threading
from typing import Any
from uuid import uuid4

_POLICY_DIR = Path(__file__).resolve().parent
for _path in (_POLICY_DIR, _POLICY_DIR.parents[2] if len(_POLICY_DIR.parents) >= 3 else _POLICY_DIR.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
from XPolicyLab.model_template import ModelTemplate

from galbot_rua.config import defaults
from galbot_rua.driver import OfficialDemoRequiredError, SocketArmClient, run_direct_episode
from galbot_rua.model_client import DirectResponsesClient
from galbot_rua.runtime.hosts.robodojo_native import NativeBackend, NativeToolkit
from galbot_rua.runtime.hosts.sam3_local import LocalSam3
from galbot_rua.runtime.hosts.xpolicylab_bridge import Bridge, BridgeEnv
from galbot_rua.runtime.prompt import api_reference
from galbot_rua.runtime.robodojo_xpl_rgb import RobodojoOfficialColourRobot
from galbot_rua.runtime.submission.cells import launch_cells


def _hold(obs: dict[str, Any]) -> dict[str, np.ndarray]:
    state = obs.get("state") or {}
    return {
        key: np.asarray(value, dtype=np.float32)
        for key, value in state.items()
        if key.endswith(("arm_joint_state", "ee_joint_state"))
    }


class Model(ModelTemplate):
    """Single-episode XPolicyLab policy model backed by Galbot-RUA."""

    def __init__(self, model_cfg: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.cfg = dict(model_cfg or {})
        action_type = self.cfg.get("action_type")
        if action_type not in (None, "joint"):
            raise ValueError(f"Galbot-RUA requires action_type='joint', got {action_type!r}")
        env_cfg_type = self.cfg.get("env_cfg_type")
        if env_cfg_type not in (None, "arx_x5"):
            raise ValueError(f"Galbot-RUA requires env_cfg_type='arx_x5', got {env_cfg_type!r}")

        self.poll_s = float(self.cfg.get("poll_s") or 20.0)
        self.run_root = Path(os.environ.get("GALBOT_RUN_DIR", "outputs/galbot_rua")).resolve()
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"

        self._lock = threading.Lock()
        self._sam: LocalSam3 | None = None
        self.bridge = Bridge(poll_s=self.poll_s)
        self._episode: threading.Thread | None = None
        self._outcome: Future[None] = Future()
        self._seen: dict[str, Any] = {}
        self._require_official_demo = bool(
            self.cfg.get(
                "require_official_demo",
                defaults().get("official_demo", {}).get("required", True),
            )
        )
        if not self.debug:
            self._resolve_official_demo_root()

    def _resolve_official_demo_root(self) -> Path | None:
        default_demo_dir = _POLICY_DIR / "official_demos"
        raw = (
            os.environ.get("GALBOT_OFFICIAL_DEMO_ROOT")
            or self.cfg.get("official_demo_root")
            or (str(default_demo_dir) if default_demo_dir.is_dir() else None)
        )
        if not raw:
            if self._require_official_demo:
                raise OfficialDemoRequiredError(
                    "Official demonstrations are required before evaluation can start: "
                    "set GALBOT_OFFICIAL_DEMO_ROOT, configure official_demo_root, or place "
                    f"demonstrations under {default_demo_dir}."
                )
            return None
        resolved = Path(str(raw)).expanduser().resolve()
        if self._require_official_demo and (not resolved.is_dir() or not (resolved / "data").is_dir()):
            raise OfficialDemoRequiredError(
                "Official demonstrations are required before evaluation can start: "
                f"expected an existing dataset directory containing data/ at {resolved}."
            )
        return resolved

    def _get_sam(self) -> LocalSam3 | None:
        explicit = (
            os.environ.get("GALBOT_SAM_CHECKPOINT")
            or os.environ.get("SAM3_CHECKPOINT_PATH")
            or self.cfg.get("sam_checkpoint")
        )
        if explicit:
            ckpt_path = Path(str(explicit)).expanduser().resolve()
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Configured SAM checkpoint not found: {ckpt_path}")
            ckpt: str | None = str(ckpt_path)
        else:
            default_ckpt = _POLICY_DIR / "checkpoints" / "sam3.1_multiplex.pt"
            fallback_ckpt = _POLICY_DIR / "checkpoints" / "sam3.pt"
            ckpt = (
                str(default_ckpt) if default_ckpt.is_file()
                else (str(fallback_ckpt) if fallback_ckpt.is_file() else None)
            )
        if not ckpt:
            raise FileNotFoundError(
                "SAM 3.1 checkpoint not found: set GALBOT_SAM_CHECKPOINT or download "
                f"{default_ckpt} via `bash download_assets.sh`."
            )
        with self._lock:
            if self._sam is None:
                self._sam = LocalSam3(checkpoint=ckpt)
            return self._sam

    def reset(self) -> None:
        if self.debug:
            self._seen = {}
            return
        self.bridge.abandon()
        self.bridge = Bridge(poll_s=self.poll_s)
        self._episode = None
        self._outcome = Future()
        self.bridge.reset()

    def update_obs(self, obs: dict[str, Any]) -> None:
        if self.debug:
            self._seen = obs
            return
        first = self._episode is None
        self.bridge.update_obs(obs)
        if first:
            self._episode = threading.Thread(
                target=self._drive_episode,
                args=(self.bridge, self._outcome),
                name="galbot-rua-episode",
                daemon=True,
            )
            self._episode.start()

    def get_action(self) -> list[dict[str, Any]]:
        if self.debug:
            return [_hold(self._seen)]
        action = self.bridge.get_action()
        if action == []:
            self._outcome.result()
        return action

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        if not self.debug:
            self.bridge.episode_end(result)
            if self._episode is not None:
                self._episode.join(timeout=30.0)
                self._episode = None
        return True

    def update_obs_batch(self, obs_list: Any) -> None:
        raise NotImplementedError("Galbot-RUA runs with eval_batch: false")

    def get_action_batch(self, env_idx_list: Any = None) -> Any:
        raise NotImplementedError("Galbot-RUA runs with eval_batch: false")

    def _drive_episode(self, bridge: Bridge, outcome: Future[None]) -> None:
        """Keep each worker's outcome tied to its episode, including across resets."""
        try:
            self._run_episode(bridge)
        except Exception as exc:
            outcome.set_exception(exc)
        else:
            outcome.set_result(None)
        finally:
            bridge.finish()

    def _run_episode(self, bridge: Bridge) -> None:
        ep_root = self.run_root / f"ep_{uuid4().hex[:12]}"
        ep_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        out_dir = ep_root / "policy_logs"
        out_dir.mkdir(mode=0o700, exist_ok=True)
        sandbox_root = ep_root / "sandbox"
        sandbox_root.mkdir(mode=0o700, exist_ok=True)
        stderr_path = out_dir / "python-worker-stderr.txt"

        cfg = defaults()
        model_name = os.environ.get("GALBOT_MODEL") or self.cfg.get("model") or cfg["model"]
        effort = os.environ.get("GALBOT_REASONING_EFFORT") or cfg["reasoning_effort"]
        demo_root = self._resolve_official_demo_root()

        env = BridgeEnv(bridge)
        obs0 = env.get_obs()
        instruction = str(obs0.get("instruction") or "").strip()
        toolkit = NativeToolkit(env, sam3_client=self._get_sam(), out_dir=out_dir)
        backend = NativeBackend(toolkit)
        tool_ref = api_reference(RobodojoOfficialColourRobot, primitives="no-vla")
        model_client = DirectResponsesClient(
            model=str(model_name),
            reasoning_effort=str(effort),
            base_url=os.environ.get("OPENAI_BASE_URL"),
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
        with launch_cells(sandbox_root, backend, stderr=stderr_path) as cells:
            arm = SocketArmClient(cells.connection)

            def execute_tool(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
                if bridge.over is not None:
                    return {"terminal": True}, []
                result, images = arm.call_tool(name, args)
                # The official client can end the episode on the last action of a cell.
                if bridge.over is not None:
                    result["terminal"] = True
                return result, images

            run_direct_episode(
                tool_reference_body=tool_ref,
                official_instruction=instruction,
                execute_tool=execute_tool,
                arm_tool_specs=arm.get_specs(),
                model_client=model_client,
                evidence_dir=out_dir,
                task_name=None,
                official_demo_root=demo_root,
                require_official_demo=self._require_official_demo,
            )
