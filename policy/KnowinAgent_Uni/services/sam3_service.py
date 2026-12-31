"""Loopback FastAPI service serving official facebook/sam3 open-vocabulary segmentation."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import io
import os
from pathlib import Path
import threading
import time

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from service_http import BoundedRequestBody
from service_identity import verified_digest

MODEL_ID = "facebook/sam3"
REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
SOURCE_COMMIT = "f1647e8d0c1d280991f4d1b7d974c2704537fe66"
WEIGHT_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
MAX_BYTES = 10 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_BYTES + 64 * 1024
MAX_PIXELS = 4_194_304
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def decode_rgb_image(raw: bytes) -> Image.Image:
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("image payload must be between 1 and 10485760 bytes")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.width * img.height > MAX_PIXELS:
                raise ValueError("image exceeds pixel limit")
            img.load()
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid image") from exc


class Sam3Runner:
    def start(self, checkpoint: Path) -> dict:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        self.model = build_sam3_image_model(
            checkpoint_path=str(checkpoint),
            load_from_HF=False,
            device="cuda",
            compile=False,
        )
        self.processor = Sam3Processor(self.model, device="cuda")
        props = torch.cuda.get_device_properties(0)
        return {
            "source_commit": SOURCE_COMMIT,
            "gpu_uuid": str(props.uuid),
            "server_pid": os.getpid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }

    def segment(self, image: Image.Image, text: str, min_score: float, max_masks: int) -> list[dict]:
        torch = self.torch
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            state = self.processor.set_image(image)
            self.processor.set_confidence_threshold(min_score)
            out = self.processor.set_text_prompt(prompt=text, state=state)
            scores = out["scores"].float().cpu().numpy()
            boxes = out["boxes"].float().cpu().numpy()
            masks = out["masks"].cpu().numpy()
        order = scores.argsort()[::-1][:max_masks]
        rows: list[dict] = []
        for idx in order:
            mask_u8 = masks[idx].squeeze().astype("uint8") * 255
            buf = io.BytesIO()
            Image.fromarray(mask_u8).save(buf, format="PNG")
            rows.append(
                {
                    "score": float(scores[idx]),
                    "box_xyxy": boxes[idx].tolist(),
                    "mask_png_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
                }
            )
        return rows


def create_app(backend=None, queue_seconds: float | None = None) -> FastAPI:
    runner = backend if backend is not None else Sam3Runner()
    wait_s = float(os.environ.get("SAM3_QUEUE_SECONDS", "60") if queue_seconds is None else queue_seconds)
    lock = threading.Lock()
    meta: dict = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ckpt = Path(os.getenv("SAM3_CHECKPOINT", Path(__file__).parent / "weights/sam3.pt"))
        digest = verified_digest(ckpt, WEIGHT_SHA256)
        meta.update(
            runner.start(ckpt),
            model=MODEL_ID,
            revision=REVISION,
            checkpoint_sha256=digest,
        )
        yield

    app = FastAPI(lifespan=lifespan)
    app.add_middleware(BoundedRequestBody, max_bytes=MAX_REQUEST_BYTES)

    @app.get("/health/ready")
    def ready():
        return {"ready": bool(meta), "active": lock.locked()}

    @app.get("/v1/model")
    def model():
        return meta

    @app.post("/v1/segment")
    def segment(
        image: UploadFile = File(...),
        text: str = Form(...),
        min_score: float = Form(0.5),
        max_masks: int = Form(16),
    ):
        if not text.strip() or len(text) > 256 or not 0.0 <= min_score <= 1.0 or not 1 <= max_masks <= 32:
            raise HTTPException(422, "invalid segmentation parameters")
        raw = image.file.read(MAX_BYTES + 1)
        try:
            rgb = decode_rgb_image(raw)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        if not lock.acquire(timeout=wait_s):
            rgb.close()
            raise HTTPException(429, "service busy")
        try:
            t0 = time.monotonic()
            masks = runner.segment(rgb, text, min_score, max_masks)
            return {
                "width": rgb.width,
                "height": rgb.height,
                "text": text,
                "masks": masks,
                "elapsed_seconds": time.monotonic() - t0,
                "checkpoint_sha256": meta.get("checkpoint_sha256"),
            }
        finally:
            rgb.close()
            lock.release()

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(os.environ.get("SAM3_PORT", "8035")),
        workers=1,
        access_log=False,
        limit_concurrency=8,
    )
