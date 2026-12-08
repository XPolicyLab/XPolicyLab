"""MateBot bridge policy.

The tested agent is opencc/MateBot using general tools (CodeAct, Bash, file
reads/writes). This adapter is therefore *not* a policy: it is a rendezvous.

The bridge publishes guarded observations (three RGB JPEGs, state and
calibration) to ``$MATEBOT_BRIDGE_DIR`` and waits for external control chunks.
The Codex skill client can request a whole chunk per planning checkpoint.
The original interface publishes an observation and returns one action per step.

Nothing here computes motion. All planning, geometry and arithmetic happen on
the agent side, with general tools only. Scoring/rubric fields are stripped
(C0) exactly as in ``Opencc_Agent`` so the agent never sees grading data.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.policy.Opencc_Agent.runtime.dims import resolve_action_dims, state_schema
from XPolicyLab.policy.Opencc_Agent.runtime.guard import sanitize_observation

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


class Model(ModelTemplate):
    """Filesystem rendezvous between the simulator client and an opencc agent."""

    def __init__(self, model_cfg):
        super().__init__()
        cfg = dict(model_cfg or {})
        env_cfg_type = cfg.get("env_cfg_type") or "arx_x5"
        self.robot_config = env_cfg_type
        self.action_type = cfg.get("action_type") or "joint"
        self.dims, _batch, self.dim_source = resolve_action_dims(env_cfg_type, cfg)
        self.schema = state_schema(self.action_type, self.dims)
        self.mode = cfg.get("mode") or "C0"
        self.wait_s = float(os.environ.get("MATEBOT_WAIT_S", cfg.get("wait_s", 900)))
        self.poll_s = float(os.environ.get("MATEBOT_POLL_S", 0.05))
        driver = os.environ.get("MATEBOT_DRIVER", cfg.get("driver", "bridge"))
        self.skill_driver = driver == "codex-skill"
        self.astra = driver == "astra"
        bridge = os.environ.get("MATEBOT_BRIDGE_DIR")
        if self.astra and not bridge:
            self.root = Path(tempfile.mkdtemp(prefix="matebot-astra-"))
        else:
            self.root = Path(bridge or (_REPO_ROOT / "runs" / "matebot" / "current")).resolve()
        (self.root / "obs").mkdir(parents=True, exist_ok=True)

        self.cli = None
        if self.astra:
            from .astra import AstraPlanner
            if env_cfg_type != "arx_x5" or self.action_type != "joint":
                raise ValueError("MateBot Astra requires ARX X5 joint control")
            self.cli = AstraPlanner(self.root)
        elif driver not in ("bridge", "codex-skill"):
            raise ValueError(f"Unsupported MateBot driver: {driver}")

        self._queue: list[dict[str, np.ndarray]] = []
        self._actions_token = None
        self._ingest_error = None
        self._hold: dict[str, np.ndarray] | None = None
        self._episode = 0
        self._step = 0
        self._dispatched = 0
        self._batches_seen = 0
        self._wrote_obs = False
        self._write_status("init")

    # ------------------------------------------------------------------ obs
    def update_obs(self, obs):
        if not isinstance(obs, dict):
            raise ValueError("observation must be a dict")
        guarded = sanitize_observation(obs, mode=self.mode)
        state = self._validated_state(guarded.get("state"))
        self._hold = {k: v.copy() for k, v in state.items()}
        # A fresh observation follows all controls of a dispatched native chunk.
        self._step += self._dispatched or 1
        self._dispatched = 0
        vision = guarded.get("vision")
        if self.astra and isinstance(vision, dict):
            vision = {name: vision[name] for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                      if name in vision}
        cameras = self._write_images(vision)
        payload = {
            "episode": self._episode,
            "step": self._step,
            "obs_id": f"obs_{self._step:05d}",
            "time": time.time(),
            "instruction": guarded.get("instruction"),
            "extra_info": guarded.get("extra_info"),
            "state": {k: v.tolist() for k, v in state.items()},
            "cameras": cameras,
        }
        # Keep measured Cartesian poses as observations in joint-control mode.
        # The actuator schema remains the one used by _validate_step.
        if self.cli or self.skill_driver:
            poses = {}
            for key in ("ee_pose", "left_ee_pose", "right_ee_pose"):
                if key in guarded["state"]:
                    pose = np.asarray(guarded["state"][key]).reshape(-1)
                    if pose.size == 7 and np.isfinite(pose).all():
                        poses[key] = pose.tolist()
            payload["observed_ee_poses_xyz_wxyz"] = poses
        if self.astra:
            # Publish only explicitly supported inputs to the Astra planner.
            detail = (obs.get("extra_info") or {}).get("detailed_instruction")
            if not isinstance(detail, str) or not detail.strip():
                if os.environ.get("EVAL_ENV_TYPE") != "debug":
                    raise ValueError("Missing official detailed_instruction")
                detail = "Check the control interface using a stationary segment."
            payload["instruction"] = detail
            payload.pop("extra_info")
        _atomic_write(self.root / "obs.json", json.dumps(payload, ensure_ascii=False))
        self._wrote_obs = True
        self._write_status("obs")

    def update_obs_batch(self, obs_list):
        if not isinstance(obs_list, (list, tuple)) or len(obs_list) != 1:
            raise ValueError("MateBot bridge supports exactly one environment")
        self.update_obs(obs_list[0])

    # --------------------------------------------------------------- action
    def get_action(self, options=None):
        if options is not None and (not (self.skill_driver or self.astra) or options != {"native_chunks": True}):
            raise ValueError("Unsupported action transport")
        if self._hold is None:
            raise RuntimeError("update_obs is required before get_action")
        if not self._queue:
            if self.cli:
                try:
                    chunk = self.cli.plan(self._episode, self._step, self.wait_s)
                    steps = self._parse_steps(chunk)
                    _atomic_write(self.root / "actions.json", json.dumps(chunk))
                    self._queue = steps
                    self._batches_seen += 1
                except Exception as exc:
                    self._error("cli_turn_failed", str(exc))
                    raise
            elif self.skill_driver:
                self._write_status("awaiting_graph")
                self._wait_for_chunk()
                if not self._queue:
                    raise RuntimeError("Codex skill did not supply a valid control batch")
            else:
                self._wait_for_chunk()
        if self._queue:
            if options is not None:
                actions, self._queue = self._queue, []
                self._dispatched = len(actions)
                self._write_status("chunk_dispatched", submitted_controls=self._dispatched)
                return actions
            action = self._queue.pop(0)
            self._write_status("action")
            return [action]
        self._write_status("hold")
        return [{k: v.copy() for k, v in self._hold.items()}]

    def get_action_batch(self, env_idx_list=None):
        if env_idx_list is not None and list(env_idx_list) != [0]:
            raise ValueError("Only environment index 0 is supported")
        return [self.get_action()]

    # ---------------------------------------------------------------- hooks
    def reset(self):
        self._episode += 1
        self._step = 0
        self._dispatched = 0
        self._queue = []
        self._hold = None
        self._actions_token = None
        if self.skill_driver:
            self._batches_seen = 0
        try:
            (self.root / "actions.json").unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            self._error("reset_unlink_failed", repr(exc))
        _atomic_write(
            self.root / "episode.json",
            json.dumps({"episode": self._episode, "time": time.time(), "root": str(self.root)}),
        )
        self._write_status("reset")
        if self.skill_driver or self.astra:
            return {"native_chunks": True}

    def on_trial_end(self, result=None):
        if not self.skill_driver or not result or "executed_controls" not in result:
            return
        executed = result["executed_controls"]
        first = self._step
        completed_before = max(0, first - 1)
        last = completed_before + self._dispatched
        if type(executed) is not int or not completed_before <= executed <= last:
            raise ValueError("Executed count outside the dispatched control range")
        self._write_status(
            "episode_end", step=executed, queue_remaining=last - executed,
            submitted_controls=self._dispatched, chunk_start_step=first,
        )

    # ------------------------------------------------------------- internals
    def _wait_for_chunk(self) -> None:
        deadline = time.monotonic() + self.wait_s
        self._ingest_error = None
        while True:
            self._ingest_actions()
            if self._queue:
                return
            if time.monotonic() >= deadline:
                if self._ingest_error is None:
                    self._error("agent_timeout", f"no actions.json within {self.wait_s:.0f}s")
                return
            time.sleep(self.poll_s)

    def _ingest_actions(self) -> None:
        path = self.root / "actions.json"
        try:
            stat = path.stat()
        except FileNotFoundError:
            return
        token = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        if token == self._actions_token:
            return
        self._actions_token = token
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            steps = self._parse_steps(data)
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            self._ingest_error = detail
            self._error("invalid_actions", detail)
            return
        self._ingest_error = None
        self._queue = steps
        self._batches_seen += 1
        self._write_status("chunk_loaded")

    def _parse_steps(self, data) -> list[dict[str, np.ndarray]]:
        if not isinstance(data, dict):
            raise ValueError("actions.json must be an object")
        if "steps" in data:
            raw_steps = data["steps"]
            if not isinstance(raw_steps, list) or not raw_steps:
                raise ValueError("steps must be a non-empty list")
        else:
            widths = []
            for key, width in self.schema.items():
                if key not in data:
                    raise ValueError(f"missing action field {key!r}")
                values = data[key]
                if not isinstance(values, list) or not values:
                    raise ValueError(f"action field {key!r} must be a non-empty list of steps")
                widths.append(len(values))
            if len(set(widths)) != 1:
                raise ValueError(f"action fields disagree on step count: {widths}")
            raw_steps = [{k: data[k][i] for k in self.schema} for i in range(widths[0])]
        steps = [self._validate_step(step, i) for i, step in enumerate(raw_steps)]
        return steps

    def _validate_step(self, step, index: int) -> dict[str, np.ndarray]:
        if not isinstance(step, dict):
            raise ValueError(f"step {index} must be an object")
        out = OrderedDict()
        for key, width in self.schema.items():
            if key not in step:
                raise ValueError(f"step {index} missing {key!r}")
            value = np.asarray(step[key], dtype=np.float32).reshape(-1)
            if value.size != width:
                raise ValueError(f"step {index} {key!r} width {value.size} != {width}")
            if not np.isfinite(value).all():
                raise ValueError(f"step {index} {key!r} has non-finite values")
            out[key] = value
        return out

    def _validated_state(self, state) -> dict[str, np.ndarray]:
        if not isinstance(state, dict):
            raise ValueError("observation requires obs['state'] dict")
        out = OrderedDict()
        for key, width in self.schema.items():
            if key not in state:
                raise ValueError(f"observation state missing {key!r}")
            value = np.asarray(state[key], dtype=np.float32).reshape(-1)
            if value.size != width:
                raise ValueError(f"state {key!r} width {value.size} != {width}")
            out[key] = value
        return out

    def _write_images(self, vision) -> dict:
        if not isinstance(vision, dict) or not vision:
            return {}
        meta = {}
        for name, camera in vision.items():
            color = camera.get("color") if isinstance(camera, dict) else camera
            image = np.asarray(color)
            if image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError(f"camera {name!r} is not HxWx3 RGB")
            rel = f"obs/{name}.jpg"
            Image.fromarray(image.astype(np.uint8)).save(self.root / rel, quality=88)
            entry = {"file": rel, "height": int(image.shape[0]), "width": int(image.shape[1])}
            if isinstance(camera, dict):
                for key in ("intrinsic_matrix", "extrinsic_matrix", "extrinsics_matrix", "shape"):
                    if key in camera:
                        entry[key] = np.asarray(camera[key]).tolist()
            if isinstance(camera, dict):
                depth = camera.get("approximate_depth")
                if depth is None:
                    depth = camera.get("depth")
                if not self.astra and depth is not None and os.environ.get("MATEBOT_EXPORT_DEPTH") == "1":
                    # Opt-in: the evaluator only produces a depth channel when
                    # ROBODOJO_ENABLE_DEPTH=1, and consumers ask for it here.
                    # uint16 millimetres is the native format; keep it lossless.
                    arr = np.asarray(depth)
                    rel_d = f"obs/{name}_depth.npy"
                    np.save(self.root / rel_d, arr)
                    entry["depth_file"] = rel_d
                    # Spell the unit out: uint16 is millimetres, float is metres.
                    entry["depth_unit"] = ("mm" if arr.dtype == np.uint16
                                           else "m")
                    entry["depth_dtype"] = str(arr.dtype)
            meta[name] = entry
        return meta

    def _write_status(self, phase: str, **details) -> None:
        try:
            _atomic_write(
                self.root / "status.json",
                json.dumps(
                    {
                        "phase": phase,
                        "episode": self._episode,
                        "step": self._step,
                        "queue_remaining": len(self._queue),
                        "chunks_seen": self._batches_seen,
                        "schema": dict(self.schema),
                        "dim_source": self.dim_source,
                        "time": time.time(),
                        **details,
                    }
                ),
            )
        except OSError:
            pass

    def _error(self, kind: str, detail: str) -> None:
        try:
            _atomic_write(
                self.root / "error.json",
                json.dumps({"kind": kind, "detail": detail, "time": time.time(), "step": self._step}),
            )
        except OSError:
            pass
