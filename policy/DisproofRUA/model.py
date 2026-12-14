"""XPolicyLab policy-server entry for one Disproof RUA agent session per episode."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
import shutil
import socket
from tempfile import TemporaryDirectory
from threading import Thread
from time import monotonic
from uuid import uuid4

import yaml
from XPolicyLab.model_template import ModelTemplate

from adapter.robodojo import official
from disproof_rua.runner import RunResult, run
from disproof_rua.settings import Settings, load_settings


class _Trial:
    """Hand actions and observations between XPolicyLab and the device process."""

    def __init__(self, settings: Settings, output_root: Path, hardware: dict,
                 instruction: str, snapshot: dict) -> None:
        self.first = {"instruction": instruction, "snapshot": snapshot}
        self.result: Future[RunResult] = Future()
        self.peer: Connection | None = None
        self.awaiting_feedback = False
        self.directory = TemporaryDirectory(prefix="disproof-rua-xpl-", dir="/tmp")
        root = Path(self.directory.name)
        # The isolated Actor must reach its own directory, not list this parent.
        root.chmod(0o711)
        address = root / "device.sock"
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self.listener.bind(str(address))
            address.chmod(0o600)
            self.listener.listen(1)
            self.listener.settimeout(.2)
            self.session_id = uuid4().hex
            case = {"id": self.session_id, "benchmark": "robodojo", "instruction": instruction}
            settings = replace(
                settings, adapter_path=Path(official.__file__),
                adapter_config={**hardware, "episode_socket": str(address),
                                "native_trace": str(root / "actor" / "official_actions.jsonl")},
                max_actions=None, max_requests=None, case_timeout_s=None,
                private_paths=(*settings.private_paths, output_root, address),
            )
            self.worker = Thread(target=self._run,
                                 args=(case, root / "actor", settings, output_root / self.session_id),
                                 name="disproof-rua-robodojo", daemon=True)
            self.worker.start()
        except BaseException:
            self.listener.close()
            self.directory.cleanup()
            raise

    def _run(self, case: dict, workspace: Path, settings: Settings, archive: Path) -> None:
        try:
            result = run(case, workspace, settings=settings)
            shutil.move(str(workspace), archive)
        except BaseException as exc:
            self.result.set_exception(exc)
        else:
            self.result.set_result(result)

    def _actor_finished(self) -> bool:
        if not self.result.done():
            return False
        result = self.result.result()
        episode = result.episode
        if (episode is not None and episode.error is None and episode.model_declared_done
                and not result.error and result.codex_status in ("completed", "interrupted")):
            return True
        raise RuntimeError(result.error or "Disproof RUA ended before the official evaluator ended the episode")

    def take_action(self, timeout_s: float = 10.) -> list[dict] | None:
        """Return one action, an empty list for completion, or None while pending."""
        if self.awaiting_feedback:
            raise RuntimeError("Official action needs its next observation before another action")
        deadline = monotonic() + timeout_s
        while self.peer is None:
            if self._actor_finished():
                return []
            if monotonic() >= deadline:
                return None
            try:
                stream, _ = self.listener.accept()
            except TimeoutError:
                continue
            self.peer = Connection(stream.detach())
            self.peer.send(self.first)
            self.first = {}
        while True:
            if self._actor_finished():
                return []
            remaining = deadline - monotonic()
            if remaining <= 0:
                return None
            if self.peer.poll(min(.2, remaining)):
                break
        try:
            action = self.peer.recv()
        except EOFError as exc:
            self.worker.join(timeout=2.)
            if self._actor_finished():
                return []
            raise RuntimeError("Disproof RUA device service closed before the official episode ended") from exc
        self.awaiting_feedback = True
        return [action]

    def supply_feedback(self, snapshot: dict) -> None:
        if self.peer is None or not self.awaiting_feedback:
            raise RuntimeError("Received official feedback without a pending Disproof RUA action")
        self.peer.send(snapshot)
        self.awaiting_feedback = False

    def close(self) -> None:
        try:
            if self.peer is not None and not self.peer.closed:
                if self.awaiting_feedback:
                    try:
                        self.peer.send(None)
                    except (EOFError, OSError):
                        pass
                self.peer.close()
        finally:
            self.listener.close()
        self.worker.join(timeout=20.)
        if self.worker.is_alive():
            raise RuntimeError("Previous Disproof RUA session has not stopped. Refusing to start another.")
        self.directory.cleanup()


class Model(ModelTemplate):
    """Standard XPolicyLab reset/update_obs/get_action callbacks."""

    def __init__(self, model_cfg: dict) -> None:
        action_type = model_cfg.get("action_type")
        if (action_type not in ("ee", "joint") or model_cfg.get("env_cfg_type") != "arx_x5"
                or model_cfg.get("eval_batch", False)):
            raise ValueError("Disproof RUA RoboDojo requires arx_x5, ee or joint, and one environment per policy server")
        self.settings = load_settings(Path(model_cfg["disproof_rua_settings"]))
        urdf = Path(model_cfg["x5_urdf"]).expanduser().resolve(strict=True)
        x5_config = yaml.safe_load(urdf.with_name("robot_config.yml").read_text())
        self.hardware = {"x5_urdf": str(urdf), "gripper_scale": x5_config["gripper_scale"],
                         "gripper_sign": x5_config["gripper_move"]["sign"], "action_type": action_type}
        for key in ("segmentation_endpoint", "reconstruction_endpoint"):
            if model_cfg.get(key):
                self.hardware[key] = model_cfg[key]
        if model_cfg.get("reconstruction_endpoint") and not model_cfg.get("segmentation_endpoint"):
            raise ValueError("Reconstruction requires the segmentation service")
        if action_type == "joint":
            if not model_cfg.get("x5_mounts") or not model_cfg.get("curobo_python"):
                raise ValueError("Joint control requires the public two-arm X5 mounts and a cuRobo runtime")
            mounts = yaml.safe_load(Path(model_cfg["x5_mounts"]).expanduser().read_text())
            self.hardware.update(x5_mounts=mounts["robots"], x5_robot_config=x5_config,
                                 curobo_python=str(Path(model_cfg["curobo_python"]).expanduser().absolute()),
                                 curobo_device=model_cfg.get("curobo_device") or "cuda:0")
            if model_cfg.get("fixed_fixture"):
                table = yaml.safe_load(Path(model_cfg["fixed_fixture"]).expanduser().read_text())["Table"]
                w, x, y, z = table["default_ori"]
                self.hardware["fixed_obstacles"] = [{"position": table["default_pos"],
                    "quaternion": [x, y, z, w], "extent": table["scale"]}]
            if model_cfg.get("grasp_model_endpoint"):
                if not model_cfg.get("grasp_geometry_path"):
                    raise ValueError("GraspGenX requires calibrated geometry for both X5 grippers")
                self.hardware.update(grasp_model_endpoint=model_cfg["grasp_model_endpoint"],
                                     grasp_geometry_path=model_cfg["grasp_geometry_path"])
        self.output_root = Path(model_cfg["disproof_rua_output"]).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.trial: _Trial | None = None

    def update_obs(self, obs: dict) -> None:
        if self.trial is None:
            instruction = official.detailed_instruction(obs)
            self.trial = _Trial(self.settings, self.output_root, self.hardware,
                                instruction, official.public_snapshot(obs))
        else:
            self.trial.supply_feedback(official.public_snapshot(obs))

    def get_action(self) -> list[dict] | None:
        if self.trial is None:
            raise RuntimeError("Official RoboDojo observation is required before asking for an action")
        return self.trial.take_action()

    def reset(self) -> None:
        if self.trial is not None:
            self.trial.close()
            self.trial = None

    def on_trial_end(self, result=None) -> dict | None:
        # XPolicyLab may supply evaluation metadata here. Never forward it.
        session_id = self.trial.session_id if self.trial is not None else None
        self.reset()
        return {"session_id": session_id} if session_id else None
