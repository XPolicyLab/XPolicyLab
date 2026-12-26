"""Loopback HTTP service for 4D-WAM action prediction aligned with core/link/wam_client.py.

Endpoints:
  GET  /health -> readiness JSON with model id, revision, checkpoint_sha256,
                  weights_sha256, stateless flag, and mock flag
  POST /infer  -> JSON {"model": "wam4d", "op": "predict", "obs": {...}, "instruction": str}
                  returning {"status": "ok", "actions": [[14 floats], ...]}
  POST /reset  -> resets any model-side episode state and returns {"status": "ok", "reset": true}
"""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
from types import ModuleType
from typing import Any
import uuid

import numpy as np

try:
    from ._http_utils import file_sha256, read_bounded_body, send_json
except ImportError:
    from _http_utils import file_sha256, read_bounded_body, send_json

ARMS = ("left", "right")
MAX_REQUEST_BYTES = 128 * 1024 * 1024

MODEL_ID = "E5prit/e5prit_4dwam"
REVISION = "69e3a35a56260fe00714560c682dbf71c4a164e8"
OFFICIAL_WEIGHT_SHA256: dict[str, str] = {
    "gae4d": "c7420fabda0a789a715fd3d17ad096f2764247b02ae245b8d85d7d72b9e8c1c8",
    "physbrain": "38c774596e6474c15eb8a0a5021bf8ae4dde3b48b054243064e42e97cbe44750",
    "wam4d": "6ae2ce7298df0b879fbf2eb4fc6d2fc1f850310c35aa95c0768d40dc935e2381",
}


def combined_weights_sha256(digests: dict[str, str]) -> str:
    """Return a deterministic aggregate digest over the three 4D-WAM weight files."""
    values = set(digests.values())
    if "unverified" in values:
        return "unverified"
    if "mock" in values:
        return "mock"
    canonical = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_wam_weights(
    wam_root: Path,
    *,
    expected_sha256: dict[str, str] | None = None,
    skip_sha256: bool = False,
) -> tuple[dict[str, str], str]:
    """Verify presence and SHA-256 digests of the three 4D-WAM checkpoint files."""
    root = Path(wam_root).resolve(strict=True)
    physbrain_path = root / "weights/physbrain/model.pt"
    if not physbrain_path.is_file():
        physbrain_path = root / "weights/physbrain/model-1214.pt"
    weight_paths: dict[str, Path] = {
        "gae4d": root / "weights/gae4d/gae4d_encoder.safetensors",
        "physbrain": physbrain_path,
        "wam4d": root / "weights/wam4d/best.safetensors",
    }
    for key, path in weight_paths.items():
        if not path.is_file():
            raise SystemExit(f"4D-WAM missing weight file ({key}): {path}")

    if skip_sha256:
        digests = {key: "unverified" for key in weight_paths}
        return digests, "unverified"

    expected = dict(OFFICIAL_WEIGHT_SHA256 if expected_sha256 is None else expected_sha256)
    digests = {}
    for key, path in weight_paths.items():
        digest = file_sha256(path)
        want = str(expected.get(key, "") or "").strip()
        if want and digest != want:
            raise SystemExit(f"4D-WAM {key} checksum mismatch: got {digest}, expected {want}")
        digests[key] = digest
    return digests, combined_weights_sha256(digests)


def _measured_14d(state: dict[str, Any]) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(state[arm + suffix], dtype=float).reshape(n)
            for arm in ARMS
            for suffix, n in (("_arm_joint_state", 6), ("_ee_joint_state", 1))
        ]
    )


def _normalize_rgb(raw: Any) -> np.ndarray:
    rgb = np.asarray(raw)
    if (
        rgb.ndim != 3
        or rgb.shape[-1] != 3
        or not rgb.size
        or rgb.dtype.kind not in "uif"
        or not np.isfinite(rgb).all()
        or rgb.min() < 0
        or rgb.max() > 255
    ):
        raise ValueError("expected RGB array in [0, 255]")
    if rgb.dtype.kind == "f" and rgb.max() <= 1.0:
        rgb = np.rint(rgb * 255.0)
    return rgb.astype(np.uint8)


class _MockWam4dRunner:
    def reset(self) -> None:
        return None

    def predict(self, obs: dict[str, Any], instruction: str) -> list[list[float]]:
        del instruction
        q0 = np.asarray(obs["q0"], dtype=float).reshape(14)
        return [q0.tolist() for _ in range(4)]


class Wam4dRunner:
    """Loads the 4D-WAM package from WAM4D_ROOT inside its dedicated local service process."""

    def __init__(self, wam_root: Path, *, prewarm: bool = True) -> None:
        root = Path(wam_root).resolve(strict=True)
        runtime = root / "runtime"
        os.environ.update(
            PHYSBRAIN_BUNDLE=str(root / "weights/physbrain"),
            EVOLVE4D_GAE4D_PATH=str(root / "weights/gae4d/gae4d_encoder.safetensors"),
            STAGED_WAM_CKPT=str(root / "weights/wam4d/best.safetensors"),
            EVOLVE4D_BEST_OF_K="1",
            EVOLVE4D_USE_TEACHER_ACTIONS="0",
            EVOLVE4D_TEMPORAL_ALPHA="0",
            EVOLVE4D_RESIDUAL_SCALE="1.0",
        )
        for folder in ("", "XPolicyLab", "pydeps", "physbrain", "evolve4d_repo"):
            sys.path.insert(0, str(runtime / folder))
        for pkg_name in ("pi4", "pi4.models"):
            pkg = ModuleType(pkg_name)
            pkg.__path__ = [str(runtime / "Pi4" / pkg_name.replace(".", "/"))]
            sys.modules[pkg_name] = pkg
        from XPolicyLab.policy.PhysBrain_StagedWAM.history import EpisodeHistory

        orig_is_dir = Path.is_dir

        def _safe_is_dir(path_self: Path) -> bool:
            try:
                return orig_is_dir(path_self)
            except PermissionError:
                return False

        Path.is_dir = _safe_is_dir  # type: ignore[method-assign]
        try:
            from XPolicyLab.policy.PhysBrain_StagedWAM.model import Model
        finally:
            Path.is_dir = orig_is_dir  # type: ignore[method-assign]

        self._history_cls = EpisodeHistory
        self._model = Model(dict(action_type="joint", env_cfg_type="arx_x5"))
        if prewarm:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)
            self.predict(
                {"rgb": {"head": blank, "left_wrist": blank, "right_wrist": blank}, "q0": [0.0] * 14, "step": 0},
                "Hold the current pose.",
            )
        self.reset()

    def reset(self) -> None:
        """Clear all mutable episode-level state held on the loaded model instance."""
        reset_fn = getattr(self._model, "reset", None)
        if callable(reset_fn):
            reset_fn()
        if hasattr(self._model, "_replan_counter"):
            self._model._replan_counter = 0
        if hasattr(self._model, "_prev_tail"):
            self._model._prev_tail = None

    def predict(self, obs: dict[str, Any], instruction: str) -> list[list[float]]:
        q = np.asarray(obs["q0"], dtype=float).reshape(14)
        state: dict[str, list[float]] = {}
        for arm, offset in zip(ARMS, (0, 7)):
            state[f"{arm}_arm_joint_state"] = q[offset : offset + 6].tolist()
            state[f"{arm}_ee_joint_state"] = [float(q[offset + 6])]
        frames = obs.get("rgb", obs.get("vision", obs))
        vision: dict[str, dict[str, np.ndarray]] = {}
        for view in ("head", "left_wrist", "right_wrist"):
            frame = frames.get(view, frames.get(f"cam_{view}"))
            if isinstance(frame, dict):
                frame = frame.get("color", frame.get("rgb"))
            vision[f"cam_{view}"] = {"color": _normalize_rgb(frame)}
        ep_id = str(obs.get("episode_id") or uuid.uuid4().hex[:12])
        sample = {
            "state": state,
            "vision": vision,
            "instruction": str(instruction),
            "client_id": f"stateless-{uuid.uuid4().hex[:12]}",
            "episode_id": ep_id,
            "replan": obs.get("step", 0),
        }
        self.reset()
        try:
            actions = self._model.infer_atomic(self._history_cls(sample).attach(sample))
        finally:
            self.reset()
        return [_measured_14d(step).tolist() for step in actions]


def create_server(
    host: str,
    port: int,
    *,
    runner: object,
    model_id: str = MODEL_ID,
    revision: str | None = REVISION,
    checkpoint_sha256: str = "unverified",
    weights_sha256: dict[str, str] | None = None,
    mock: bool = False,
) -> ThreadingHTTPServer:
    lock = threading.Lock()
    meta = {
        "status": "ready",
        "healthy": True,
        "model": model_id,
        "revision": revision,
        "checkpoint_sha256": checkpoint_sha256,
        "weights_sha256": dict(weights_sha256 or {}),
        "stateless": True,
        "mock": bool(mock),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/status"):
                send_json(self, 200, meta)
                return
            send_json(self, 404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/reset":
                try:
                    with lock:
                        reset_fn = getattr(runner, "reset", None)
                        if callable(reset_fn):
                            reset_fn()
                    send_json(self, 200, {"status": "ok", "reset": True})
                except Exception as exc:  # noqa: BLE001
                    send_json(self, 500, {"status": "backend_error", "error": f"{type(exc).__name__}: {exc}"})
                return
            if path != "/infer":
                send_json(self, 404, {"error": "not_found"})
                return
            try:
                body = read_bounded_body(self, MAX_REQUEST_BYTES)
                req = json.loads(body.decode("utf-8"))
                if not isinstance(req, dict) or req.get("model") != "wam4d" or req.get("op") != "predict":
                    raise ValueError("expected model='wam4d' and op='predict'")
                obs = req["obs"]
                instruction = str(req.get("instruction", ""))
                if not isinstance(obs, dict):
                    raise ValueError("obs must be a JSON object")
            except OverflowError as exc:
                send_json(self, 413, {"status": "invalid_request", "error": str(exc)})
                return
            except (ValueError, KeyError, TypeError) as exc:
                send_json(self, 400, {"status": "invalid_request", "error": str(exc)})
                return

            try:
                with lock:
                    actions = runner.predict(obs, instruction)  # type: ignore[attr-defined]
                send_json(self, 200, {"status": "ok", "actions": actions})
            except (ValueError, KeyError, TypeError) as exc:
                send_json(self, 400, {"status": "invalid_request", "error": str(exc)})
            except Exception as exc:  # noqa: BLE001
                send_json(self, 500, {"status": "backend_error", "error": f"{type(exc).__name__}: {exc}"})

    return ThreadingHTTPServer((host, int(port)), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="4D-WAM loopback action service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("WAM4D_PORT", "8036")))
    parser.add_argument("--wam-root", type=Path, default=None)
    parser.add_argument("--model-id", default=os.environ.get("WAM4D_MODEL_ID", MODEL_ID))
    parser.add_argument("--revision", default=os.environ.get("WAM4D_REVISION", REVISION))
    parser.add_argument(
        "--expected-gae4d-sha256",
        default=os.environ.get("WAM4D_EXPECTED_GAE4D_SHA256", OFFICIAL_WEIGHT_SHA256["gae4d"]),
    )
    parser.add_argument(
        "--expected-physbrain-sha256",
        default=os.environ.get("WAM4D_EXPECTED_PHYSBRAIN_SHA256", OFFICIAL_WEIGHT_SHA256["physbrain"]),
    )
    parser.add_argument(
        "--expected-wam4d-sha256",
        default=os.environ.get("WAM4D_EXPECTED_WAM4D_SHA256", OFFICIAL_WEIGHT_SHA256["wam4d"]),
    )
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    if args.mock:
        runner: object = _MockWam4dRunner()
        weights_sha256 = {key: "mock" for key in OFFICIAL_WEIGHT_SHA256}
        combined_digest = "mock"
    else:
        wam_root = args.wam_root or (Path(os.environ["WAM4D_ROOT"]) if os.environ.get("WAM4D_ROOT") else None)
        if wam_root is None or not wam_root.is_dir():
            raise SystemExit("Set --wam-root or WAM4D_ROOT to the 4D-WAM package directory.")
        expected = {
            "gae4d": args.expected_gae4d_sha256,
            "physbrain": args.expected_physbrain_sha256,
            "wam4d": args.expected_wam4d_sha256,
        }
        weights_sha256, combined_digest = verify_wam_weights(
            wam_root,
            expected_sha256=expected,
            skip_sha256=args.skip_sha256,
        )
        runner = Wam4dRunner(wam_root, prewarm=not args.no_prewarm)

    with create_server(
        args.host,
        args.port,
        runner=runner,
        model_id=args.model_id,
        revision=args.revision,
        checkpoint_sha256=combined_digest,
        weights_sha256=weights_sha256,
        mock=args.mock,
    ) as server:
        print(
            f"[wam4d_service] listening on http://{args.host}:{server.server_port} "
            f"(model={args.model_id}, revision={args.revision}, sha256={combined_digest}, mock={args.mock})",
            flush=True,
        )
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
