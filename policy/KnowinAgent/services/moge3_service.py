"""Loopback FastAPI service serving official MoGe-3 camera-optical metric point maps."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import time
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
import numpy as np
from PIL import Image
from service_http import BoundedRequestBody
from service_identity import verified_digest

MODEL_ID = "Ruicheng/moge-3-vitg"
REVISION = "6ef26c5a4b4148dab5ccaacdb08b72dc66380475"
WEIGHT_SHA256 = "ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c"
MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 4_000_000


class Moge3Runner:
    def start(self, checkpoint: Path) -> dict:
        import torch
        from moge.model.v3 import MoGeModel

        self.torch = torch
        self.level = int(os.getenv("MOGE_RESOLUTION_LEVEL", "9"))
        if not 0 <= self.level <= 9:
            raise ValueError("MOGE_RESOLUTION_LEVEL must be in [0, 9]")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for MoGe-3 inference")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = MoGeModel(**state["model_config"])
        model.load_state_dict(state["model"], strict=True)
        if not hasattr(model, "scale_head") or not hasattr(model, "refiner"):
            raise RuntimeError("loaded checkpoint is not a valid MoGe-3 architecture")
        self.model = model.eval().to("cuda:0")
        return {
            "device": torch.cuda.get_device_name(0),
            "resolution_level": self.level,
            "refine_steps": 3,
        }

    def infer(self, rgb: np.ndarray, fov_x: float | None) -> tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        with torch.inference_mode():
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).to("cuda:0", dtype=torch.float32) / 255.0
            try:
                out = self.model.infer(
                    tensor,
                    resolution_level=self.level,
                    fov_x=fov_x,
                    use_fp16=True,
                    apply_mask=True,
                    force_projection=True,
                    refine_steps=3,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise HTTPException(503, "GPU memory exhausted") from None
            return out["points"].float().cpu().numpy(), out["intrinsics"].float().cpu().numpy()

    def close(self) -> None:
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "torch"):
            self.torch.cuda.empty_cache()


async def _validate_form(request: Request) -> None:
    if request.query_params or not request.headers.get("content-type", "").startswith("multipart/form-data"):
        raise HTTPException(422, "expected multipart/form-data payload")
    form = await request.form()
    allowed = {"image", "output_dtype", "compression", "fov_x"}
    if set(form) - allowed or any(len(form.getlist(k)) != 1 for k in form):
        raise HTTPException(422, "unexpected or duplicated form fields")
    if "fov_x" in form and not str(form["fov_x"]).strip():
        raise HTTPException(422, "empty fov_x")


def create_app(backend=None) -> FastAPI:
    runner = backend if backend is not None else Moge3Runner()
    lock = threading.Lock()
    meta: dict = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ckpt = Path(os.getenv("MOGE_CHECKPOINT", Path(__file__).parent / "weights/model.pt"))
        digest = verified_digest(ckpt, WEIGHT_SHA256)
        meta.update(
            runner.start(ckpt),
            status="ready",
            model=MODEL_ID,
            revision=REVISION,
            checkpoint_sha256=digest,
            unit="metre",
            frame="camera_optical",
            depth_representation="camera_z",
        )
        try:
            yield
        finally:
            meta.clear()
            runner.close()

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(BoundedRequestBody, max_bytes=MAX_BYTES + 65536)

    @app.get("/health")
    def health():
        return meta

    @app.post("/v1/pointcloud", dependencies=[Depends(_validate_form)])
    def pointcloud(
        image: UploadFile = File(...),
        output_dtype: str = Form("float32"),
        compression: str = Form("none"),
        fov_x: float | None = Form(None),
    ):
        if output_dtype != "float32" or compression != "none" or (fov_x is not None and not 1.0 < fov_x < 179.0):
            raise HTTPException(422, "invalid pointcloud parameters")
        raw = image.file.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise HTTPException(413, "image exceeds byte limit")
        try:
            with Image.open(io.BytesIO(raw)) as src:
                w, h = src.size
                if min(w, h) < 16 or w * h > MAX_PIXELS:
                    raise HTTPException(413, "unsupported image dimensions")
                rgb = np.asarray(src.convert("RGB"), dtype=np.uint8)
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "invalid image") from exc

        t0 = time.monotonic()
        with lock:
            pts, k = runner.infer(rgb, fov_x)
        if pts.shape != (h, w, 3) or k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0:
            raise RuntimeError("unexpected point-map model output")
        eff_fov = float(np.degrees(2.0 * np.arctan(0.5 / k[0, 0])))
        if fov_x is not None and abs(eff_fov - fov_x) > 1e-3:
            raise RuntimeError("effective fov disagrees with request")

        arr = np.array(pts, dtype="<f4", copy=True)
        valid = np.isfinite(arr).all(axis=-1) & (arr[..., 2] > 0)
        arr[~valid] = np.nan
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        return Response(
            buf.getvalue(),
            media_type="application/octet-stream",
            headers={
                "X-Pointcloud-Unit": "metre",
                "X-Pointcloud-Frame": "camera_optical",
                "X-Pointcloud-Compression": "none",
                "X-Depth-Representation": "camera_z",
                "X-Model-Revision": REVISION,
                "X-Request-Id": uuid.uuid4().hex,
                "X-Input-SHA256": hashlib.sha256(raw).hexdigest(),
                "X-RGB-SHA256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                "X-Fov-Source": "estimated" if fov_x is None else "provided",
                "X-Effective-Fov-X-Deg": str(eff_fov),
                "X-Intrinsics-Normalized": json.dumps(k.tolist()),
                "X-Inference-Seconds": str(time.monotonic() - t0),
                "X-Valid-Fraction": str(float(valid.mean())),
            },
        )

    return app


app = create_app()
