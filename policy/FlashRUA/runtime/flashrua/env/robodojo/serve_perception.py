"""Standalone pure-RGB perception server for FlashRUA: SAM3 (/segment) + Depth-Anything-V2 (/depth).

Zero external repo dependencies (`sam3`, `transformers`, `fastapi`, `uvicorn` only).
Strictly pure RGB input; zero privileged simulator state.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import threading
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model


def _default_models_dir() -> Path:
    env = os.environ.get("FLASHRUA_MODELS_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / ".models").is_dir():
            return p / ".models"
        if (p / "checkpoints" / "models").is_dir():
            return p / "checkpoints" / "models"
    return Path.cwd() / ".models"


app = FastAPI(title="FlashRUA RoboDojo Perception Service (SAM3 + Depth)")

_SAM3_MODEL: Any = None
_SAM3_PROC: Any = None
_SAM3_DEVICE: str = "cuda:0"
_DEPTH_PROC: Any = None
_DEPTH_MODEL: Any = None
_DEPTH_DEVICE: str = "cuda:0"
_GPU_LOCK = threading.Lock()


class SegmentRequest(BaseModel):
    image_base64: str
    text_prompt: str


class MaskData(BaseModel):
    mask_base64: str
    shape: list[int]
    box: list[float]
    score: float
    label: str


class SegmentResponse(BaseModel):
    results: list[MaskData]


class DepthRequest(BaseModel):
    image_b64: str


def _to_numpy(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        t = tensor.detach().cpu()
        if t.dtype == torch.bfloat16:
            t = t.float()
        return t.numpy()
    if hasattr(tensor, "cpu"):
        t = tensor.cpu()
        if hasattr(t, "dtype") and t.dtype == torch.bfloat16:
            t = t.float()
        return t.numpy()
    return np.asarray(tensor)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "sam3": _SAM3_PROC is not None,
        "depth": _DEPTH_MODEL is not None,
        "device": _SAM3_DEVICE,
    }


@app.post("/segment", response_model=SegmentResponse)
def segment(req: SegmentRequest) -> SegmentResponse:
    if _SAM3_PROC is None:
        raise HTTPException(status_code=503, detail="SAM3 model not loaded")
    try:
        img = Image.open(io.BytesIO(base64.b64decode(req.image_base64))).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"invalid image_base64: {exc}") from exc

    dev_type = "cuda" if "cuda" in _SAM3_DEVICE else "cpu"
    with _GPU_LOCK, torch.inference_mode(), torch.autocast(dev_type, dtype=torch.bfloat16, enabled=(dev_type == "cuda")):
        state = _SAM3_PROC.set_image(img)
        output = _SAM3_PROC.set_text_prompt(state=state, prompt=req.text_prompt)

    masks_t = output.get("masks")
    boxes_t = output.get("boxes")
    scores_t = output.get("scores")
    if masks_t is None or boxes_t is None or scores_t is None:
        return SegmentResponse(results=[])

    masks_np = _to_numpy(masks_t)
    boxes_np = _to_numpy(boxes_t)
    scores_np = _to_numpy(scores_t)
    if masks_np.ndim == 4 and masks_np.shape[1] == 1:
        masks_np = masks_np.squeeze(1)

    results: list[MaskData] = []
    for i in range(len(scores_np)):
        mask = masks_np[i] > 0
        results.append(
            MaskData(
                mask_base64=base64.b64encode(mask.astype(np.uint8).tobytes()).decode("ascii"),
                shape=[int(mask.shape[0]), int(mask.shape[1])],
                box=[float(v) for v in boxes_np[i].tolist()],
                score=float(scores_np[i]),
                label=req.text_prompt,
            )
        )
    results.sort(key=lambda x: x.score, reverse=True)
    return SegmentResponse(results=results)


@app.post("/depth")
def predict_depth(req: DepthRequest) -> dict[str, Any]:
    if _DEPTH_MODEL is None or _DEPTH_PROC is None:
        raise HTTPException(status_code=503, detail="Depth model not loaded")
    try:
        raw = base64.b64decode(req.image_b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        w, h = img.size
        with _GPU_LOCK, torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=("cuda" in _DEPTH_DEVICE)
        ):
            inputs = _DEPTH_PROC(images=img, return_tensors="pt").to(_DEPTH_DEVICE)
            pred = _DEPTH_MODEL(**inputs).predicted_depth
            depth = (
                torch.nn.functional.interpolate(
                    pred.unsqueeze(1).float(), size=(h, w), mode="bicubic", align_corners=False
                )
                .squeeze()
                .cpu()
                .numpy()
                .astype(np.float16)
            )
        payload = base64.b64encode(zlib.compress(depth.tobytes(), level=1)).decode("ascii")
        return {"width": w, "height": h, "dtype": "float16", "depth_zlib_b64": payload}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"depth error: {type(exc).__name__}: {exc}") from exc


def main() -> None:
    global _SAM3_MODEL, _SAM3_PROC, _SAM3_DEVICE, _DEPTH_PROC, _DEPTH_MODEL, _DEPTH_DEVICE
    models_dir = _default_models_dir()
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default=str(models_dir / "sam3" / "sam3.pt"),
        help="Path to local sam3.pt checkpoint (falls back to HF if missing and --load-from-hf)",
    )
    p.add_argument("--load-from-hf", action="store_true", help="Allow loading SAM3 weights from HuggingFace Hub")
    p.add_argument(
        "--depth-model",
        default=str(models_dir / "depth-anything-v2-metric-indoor-base"),
        help="Optional local Depth-Anything-V2-Metric directory (fallback when Metric-3D is disabled)",
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8114)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if "cuda" in args.device:
            idx = int(args.device.split(":")[-1]) if ":" in args.device else 0
            torch.cuda.set_device(idx)

    ckpt_path = Path(args.checkpoint).expanduser()
    use_hf = bool(args.load_from_hf) or (not ckpt_path.is_file())
    print(f"[flashrua-perception] Loading SAM3 (ckpt={ckpt_path}, hf={use_hf}) on {args.device}", flush=True)
    _SAM3_DEVICE = args.device
    _SAM3_MODEL = build_sam3_image_model(
        checkpoint_path=None if use_hf else str(ckpt_path.resolve()),
        load_from_HF=use_hf,
        enable_inst_interactivity=True,
    )
    if hasattr(_SAM3_MODEL, "to") and args.device:
        _SAM3_MODEL = _SAM3_MODEL.to(args.device)
    _SAM3_PROC = Sam3Processor(_SAM3_MODEL, device=args.device, confidence_threshold=0.0)

    depth_dir = Path(args.depth_model).expanduser()
    if depth_dir.exists():
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        print(f"[flashrua-perception] Loading Depth-Anything-V2: {depth_dir} on {args.device}", flush=True)
        _DEPTH_DEVICE = args.device
        _DEPTH_PROC = AutoImageProcessor.from_pretrained(str(depth_dir.resolve()))
        _DEPTH_MODEL = AutoModelForDepthEstimation.from_pretrained(str(depth_dir.resolve())).to(args.device).eval()
    else:
        print(f"[flashrua-perception] Optional depth fallback absent at {depth_dir}; /depth disabled", flush=True)

    print(f"[flashrua-perception] READY on http://{args.host}:{args.port}", flush=True)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
