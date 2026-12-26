"""Loopback HTTP service for MoGe-3 metric point clouds aligned with core/vision/http_clients.py.

Endpoints:
  GET  /health        -> readiness JSON with model id, revision, and checkpoint_sha256
  POST /v1/pointcloud -> multipart (image, optional fov_x, output_dtype, compression)
                         returning float32 (H, W, 3) .npy bytes with X-Pointcloud-Unit: metre
"""

from __future__ import annotations

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

import numpy as np
from PIL import Image

try:
    from ._http_utils import file_sha256, parse_multipart_form, read_bounded_body, send_bytes, send_json
except ImportError:
    from _http_utils import file_sha256, parse_multipart_form, read_bounded_body, send_bytes, send_json

MODEL_ID = "Ruicheng/moge-3-vitg"
REVISION = "6ef26c5a4b4148dab5ccaacdb08b72dc66380475"
OFFICIAL_WEIGHT_SHA256 = "ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c"
MAX_BYTES = 16 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_BYTES + 64 * 1024
MAX_PIXELS = 4_000_000


class _MockMoge3Runner:
    def infer(self, rgb: np.ndarray, fov_x: float | None) -> tuple[np.ndarray, np.ndarray]:
        h, w = rgb.shape[:2]
        eff_fov = float(fov_x) if fov_x is not None else 60.0
        fx = 0.5 / np.tan(np.radians(eff_fov) / 2.0)
        fy = fx * (w / max(h, 1))
        xs = (np.arange(w, dtype=np.float32) + 0.5) / w - 0.5
        ys = (np.arange(h, dtype=np.float32) + 0.5) / h - 0.5
        grid_x, grid_y = np.meshgrid(xs, ys)
        z = np.ones((h, w), dtype=np.float32)
        pts = np.stack([grid_x * z / fx, grid_y * z / fy, z], axis=-1).astype(np.float32)
        k = np.array([[fx, 0.0, 0.5], [0.0, fy, 0.5], [0.0, 0.0, 1.0]], dtype=np.float32)
        return pts, k


class Moge3Runner:
    def __init__(
        self,
        checkpoint: Path,
        *,
        device: str = "cuda:0",
        resolution_level: int = 9,
        moge_src: Path | None = None,
    ) -> None:
        if moge_src is not None and moge_src.is_dir():
            for rel in ("MoGe", "utils3d", "FlexGEMM", ""):
                cand = (moge_src / rel) if rel else moge_src
                if cand.is_dir():
                    cand_str = str(cand)
                    if cand_str not in sys.path:
                        sys.path.insert(0, cand_str)
        import torch
        from moge.model.v3 import MoGeModel

        if not 0 <= resolution_level <= 9:
            raise ValueError("resolution_level must be in [0, 9]")
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for MoGe-3 inference")
        self.torch = torch
        self.device = device
        self.level = resolution_level
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = MoGeModel(**state["model_config"])
        model.load_state_dict(state["model"], strict=True)
        self.model = model.eval().to(device)

    def infer(self, rgb: np.ndarray, fov_x: float | None) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        with torch.inference_mode():
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(self.device, dtype=torch.float32) / 255.0
            out = self.model.infer(
                tensor,
                resolution_level=self.level,
                fov_x=fov_x,
                use_fp16=self.device.startswith("cuda"),
                apply_mask=True,
                force_projection=True,
                refine_steps=3,
            )
            return out["points"].float().cpu().numpy(), out["intrinsics"].float().cpu().numpy()


def create_server(
    host: str,
    port: int,
    *,
    runner: object,
    checkpoint_sha256: str,
    mock: bool = False,
) -> ThreadingHTTPServer:
    lock = threading.Lock()
    meta = {
        "status": "ready",
        "model": MODEL_ID,
        "revision": REVISION,
        "checkpoint_sha256": checkpoint_sha256,
        "unit": "metre",
        "frame": "camera_optical",
        "depth_representation": "camera_z",
        "mock": bool(mock),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health":
                send_json(self, 200, meta)
                return
            send_json(self, 404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/pointcloud":
                send_json(self, 404, {"error": "not_found"})
                return
            try:
                body = read_bounded_body(self, MAX_REQUEST_BYTES)
                fields, files = parse_multipart_form(self.headers.get("Content-Type", ""), body)
            except OverflowError as exc:
                send_json(self, 413, {"error": str(exc)})
                return
            except ValueError as exc:
                send_json(self, 422, {"error": str(exc)})
                return

            allowed = {"output_dtype", "compression", "fov_x"}
            if set(fields) - allowed or "image" not in files:
                send_json(self, 422, {"error": "invalid multipart fields"})
                return
            output_dtype = fields.get("output_dtype", "float32")
            compression = fields.get("compression", "none")
            fov_raw = fields.get("fov_x")
            fov_x = None
            if fov_raw is not None and fov_raw.strip():
                try:
                    fov_x = float(fov_raw)
                except ValueError:
                    send_json(self, 422, {"error": "invalid fov_x"})
                    return
            if output_dtype != "float32" or compression != "none" or (fov_x is not None and not 1.0 < fov_x < 179.0):
                send_json(self, 422, {"error": "invalid pointcloud parameters"})
                return
            raw_img = files["image"]
            if not raw_img or len(raw_img) > MAX_BYTES:
                send_json(self, 413, {"error": "image exceeds byte limit"})
                return
            try:
                with Image.open(io.BytesIO(raw_img)) as src:
                    w, h = src.size
                    if min(w, h) < 16 or w * h > MAX_PIXELS:
                        send_json(self, 413, {"error": "unsupported image dimensions"})
                        return
                    rgb = np.asarray(src.convert("RGB"), dtype=np.uint8)
            except (OSError, ValueError, Image.DecompressionBombError):
                send_json(self, 400, {"error": "invalid image"})
                return

            t0 = time.monotonic()
            try:
                with lock:
                    pts, k = runner.infer(rgb, fov_x)  # type: ignore[attr-defined]
            except Exception as exc:  # noqa: BLE001
                send_json(self, 500, {"error": f"{type(exc).__name__}: {exc}"})
                return

            if pts.shape != (h, w, 3) or k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0:
                send_json(self, 500, {"error": "unexpected point-map model output"})
                return
            arr = np.array(pts, dtype="<f4", copy=True)
            valid = np.isfinite(arr).all(axis=-1) & (arr[..., 2] > 0)
            arr[~valid] = np.nan
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            eff_fov = float(np.degrees(2.0 * np.arctan(0.5 / k[0, 0])))
            send_bytes(
                self,
                200,
                buf.getvalue(),
                content_type="application/octet-stream",
                extra_headers={
                    "X-Pointcloud-Unit": "metre",
                    "X-Pointcloud-Frame": "camera_optical",
                    "X-Pointcloud-Compression": "none",
                    "X-Depth-Representation": "camera_z",
                    "X-Model-Revision": REVISION,
                    "X-Request-Id": uuid.uuid4().hex,
                    "X-Input-SHA256": hashlib.sha256(raw_img).hexdigest(),
                    "X-Effective-Fov-X-Deg": str(eff_fov),
                    "X-Intrinsics-Normalized": json.dumps(k.tolist()),
                    "X-Inference-Seconds": str(time.monotonic() - t0),
                    "X-Valid-Fraction": str(float(valid.mean())),
                },
            )

    return ThreadingHTTPServer((host, int(port)), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="MoGe-3 loopback point-cloud service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("MOGE3_PORT", "8034")))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--moge-src", type=Path, default=(Path(os.environ["MOGE_SRC"]) if os.environ.get("MOGE_SRC") else None))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resolution-level", type=int, default=int(os.environ.get("MOGE_RESOLUTION_LEVEL", "9")))
    parser.add_argument("--expected-sha256", default=os.environ.get("MOGE_EXPECTED_SHA256", OFFICIAL_WEIGHT_SHA256))
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    if args.mock:
        runner: object = _MockMoge3Runner()
        digest = OFFICIAL_WEIGHT_SHA256
    else:
        ckpt_raw = args.checkpoint or (Path(os.environ["MOGE_CHECKPOINT"]) if os.environ.get("MOGE_CHECKPOINT") else None)
        if ckpt_raw is None or not ckpt_raw.is_file():
            raise SystemExit("Set --checkpoint or MOGE_CHECKPOINT to the MoGe-3 model.pt file.")
        digest = "unverified" if args.skip_sha256 else file_sha256(ckpt_raw)
        if not args.skip_sha256 and args.expected_sha256 and digest != args.expected_sha256:
            raise SystemExit(f"MoGe-3 checksum mismatch: got {digest}, expected {args.expected_sha256}")
        runner = Moge3Runner(
            ckpt_raw,
            device=args.device,
            resolution_level=args.resolution_level,
            moge_src=args.moge_src,
        )
        if not args.no_prewarm:
            runner.infer(np.zeros((480, 640, 3), dtype=np.uint8), None)  # type: ignore[attr-defined]

    with create_server(args.host, args.port, runner=runner, checkpoint_sha256=digest, mock=args.mock) as server:
        print(f"[moge3_service] listening on http://{args.host}:{server.server_port} (mock={args.mock})", flush=True)
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
