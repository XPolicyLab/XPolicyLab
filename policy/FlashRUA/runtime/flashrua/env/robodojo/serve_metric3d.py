"""Unified Metric-3D FastAPI service for FlashRUA: FoundationStereo + MoGe-3 ViT-Giant.

Runs on a single loopback port (requires PyTorch + CUDA) and serves:
  - GET  /health    : readiness, loaded models, GPU name, and VRAM stats
  - POST /stereo    : NVIDIA FoundationStereo (23-51-11 ViT-Large, bfloat16, iters=16)
                      returning float16 zlib-compressed disparity for two epipolar-rectified RGBs
  - POST /pointmap  : MoGe-3 ViT-Giant (fp16) returning .npy (H, W, 3) metric camera-optical points

100% offline-safe: uses pre-staged local checkpoints, local dinov2 repo, and local HF cache.
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys
import threading
import time
import types
import zlib
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel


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


_RUA_MODELS = _default_models_dir()
os.environ.setdefault("HF_HOME", str(_RUA_MODELS / "hf_cache"))
os.environ.setdefault("TORCH_HOME", str(_RUA_MODELS / "torch_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def _install_offline_dinov2_hook(dinov2_dir: Path) -> None:
    """Redirect FoundationStereo's torch.hub.load('facebookresearch/dinov2', ...) to local checkout."""
    if not dinov2_dir.is_dir():
        return
    orig_load = torch.hub.load

    def _patched_load(repo_or_dir: str, model: str, *args, **kwargs):
        if repo_or_dir == "facebookresearch/dinov2":
            kwargs.setdefault("source", "local")
            return orig_load(str(dinov2_dir), model, *args, **kwargs)
        return orig_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = _patched_load  # type: ignore[assignment]


class StereoRequest(BaseModel):
    left_b64: str
    right_b64: str
    iters: Optional[int] = None


class PointmapRequest(BaseModel):
    image_b64: str
    fov_x: Optional[float] = None
    resolution_level: Optional[int] = None


class Metric3DService:
    def __init__(
        self,
        *,
        fs_root: Path,
        fs_ckpt: Path,
        fs_iters: int = 16,
        moge_ckpt: Optional[Path] = None,
        moge_resolution_level: int = 9,
        moge_refine_steps: int = 3,
        enable_stereo: bool = True,
        enable_moge: bool = True,
        models_dir: Optional[Path] = None,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for FlashRUA Metric-3D service")
        self.lock = threading.Lock()
        self.device_name = torch.cuda.get_device_name(0)
        self.fs_model = None
        self.fs_iters = int(fs_iters)
        self.fs_load_s = 0.0
        self.moge_model = None
        self.moge_resolution_level = int(moge_resolution_level)
        self.moge_refine_steps = int(moge_refine_steps)
        self.moge_load_s = 0.0

        m_root = models_dir or _default_models_dir()
        if enable_stereo and fs_ckpt.is_file() and fs_root.is_dir():
            t0 = time.monotonic()
            sys.modules.setdefault("open3d", types.SimpleNamespace())
            _install_offline_dinov2_hook(m_root / "torch_home" / "hub" / "facebookresearch_dinov2_main")
            fs_str = str(fs_root)
            if fs_str not in sys.path:
                sys.path.insert(0, fs_str)
            from omegaconf import OmegaConf
            from core.foundation_stereo import FoundationStereo
            from core.utils.utils import InputPadder

            self._InputPadder = InputPadder
            cfg_path = fs_ckpt.parent / "cfg.yaml"
            cfg = OmegaConf.load(str(cfg_path))
            if "vit_size" not in cfg:
                cfg["vit_size"] = "vitl"
            model = FoundationStereo(cfg)
            ckpt = torch.load(str(fs_ckpt), map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model"])
            self.fs_model = model.cuda().eval()
            self.fs_load_s = round(time.monotonic() - t0, 2)

        if enable_moge and moge_ckpt is not None and moge_ckpt.is_file():
            t0 = time.monotonic()
            from moge.model.v3 import MoGeModel

            state = torch.load(str(moge_ckpt), map_location="cpu", weights_only=True)
            model = MoGeModel(**state["model_config"])
            model.load_state_dict(state["model"], strict=True)
            self.moge_model = model.eval().to("cuda:0")
            self.moge_load_s = round(time.monotonic() - t0, 2)

        if self.fs_model is None and self.moge_model is None:
            raise RuntimeError("Neither FoundationStereo nor MoGe-3 checkpoint could be loaded")

    def _run_fs_pair(self, left_rgb: np.ndarray, right_rgb: np.ndarray, iters: int) -> np.ndarray:
        img0 = torch.from_numpy(np.ascontiguousarray(left_rgb)).permute(2, 0, 1).float()[None].cuda()
        img1 = torch.from_numpy(np.ascontiguousarray(right_rgb)).permute(2, 0, 1).float()[None].cuda()
        padder = self._InputPadder(img0.shape, divis_by=32, force_square=False)
        i0, i1 = padder.pad(img0, img1)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            disp = self.fs_model.forward(i0, i1, iters=iters, test_mode=True)
        disp = padder.unpad(disp.float())
        out = disp.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)
        del img0, img1, i0, i1, disp
        return out

    def infer_stereo(self, left_rgb: np.ndarray, right_rgb: np.ndarray, iters: Optional[int] = None) -> np.ndarray:
        if self.fs_model is None:
            raise HTTPException(status_code=503, detail="FoundationStereo not loaded")
        n_iters = self.fs_iters if iters is None else max(4, min(32, int(iters)))
        H, W = left_rgb.shape[:2]
        with self.lock:
            try:
                disp = self._run_fs_pair(left_rgb, right_rgb, n_iters)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                w2, h2 = max(128, int(round(W * 0.75))), max(128, int(round(H * 0.75)))
                l2 = cv2.resize(left_rgb, (w2, h2), interpolation=cv2.INTER_AREA)
                r2 = cv2.resize(right_rgb, (w2, h2), interpolation=cv2.INTER_AREA)
                d2 = self._run_fs_pair(l2, r2, min(n_iters, 12))
                disp = cv2.resize(d2, (W, H), interpolation=cv2.INTER_LINEAR) * (float(W) / float(w2))
            if torch.cuda.memory_reserved() > 14 * (1024**3):
                torch.cuda.empty_cache()
        return disp

    def infer_pointmap(self, rgb: np.ndarray, fov_x: Optional[float], resolution_level: Optional[int]) -> np.ndarray:
        if self.moge_model is None:
            raise HTTPException(status_code=503, detail="MoGe-3 not loaded")
        lvl = self.moge_resolution_level if resolution_level is None else max(0, min(9, int(resolution_level)))
        with self.lock, torch.inference_mode():
            arr_rw = np.ascontiguousarray(rgb, dtype=np.uint8).copy()
            tensor = torch.from_numpy(arr_rw).permute(2, 0, 1).to("cuda:0", dtype=torch.float32) / 255.0
            try:
                out = self.moge_model.infer(
                    tensor,
                    resolution_level=lvl,
                    fov_x=fov_x,
                    use_fp16=True,
                    apply_mask=True,
                    force_projection=True,
                    refine_steps=self.moge_refine_steps,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise HTTPException(status_code=503, detail="GPU OOM during MoGe-3 inference") from None
            pts = out["points"].float().cpu().numpy()
        arr = np.array(pts, dtype="<f4", copy=True)
        bad = (~np.isfinite(arr).all(axis=-1)) | (arr[..., 2] <= 0.02)
        arr[bad] = np.nan
        return arr


def _decode_rgb_b64(b64_str: str) -> np.ndarray:
    raw = base64.b64decode(b64_str)
    with Image.open(io.BytesIO(raw)) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def build_app(svc: Metric3DService) -> FastAPI:
    app = FastAPI(title="FlashRUA Metric-3D Service (FoundationStereo + MoGe-3)")

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "device": svc.device_name,
            "foundation_stereo": svc.fs_model is not None,
            "foundation_stereo_load_s": svc.fs_load_s,
            "moge3": svc.moge_model is not None,
            "moge3_load_s": svc.moge_load_s,
            "vram_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
        }

    @app.post("/stereo")
    def stereo(req: StereoRequest):
        try:
            left = _decode_rgb_b64(req.left_b64)
            right = _decode_rgb_b64(req.right_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid stereo image_b64: {exc}") from exc
        if left.shape != right.shape:
            raise HTTPException(status_code=400, detail=f"shape mismatch: {left.shape} vs {right.shape}")
        t0 = time.monotonic()
        disp = svc.infer_stereo(left, right, req.iters)
        disp_f16 = np.clip(np.nan_to_num(disp, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 65000.0).astype(np.float16)
        payload = base64.b64encode(zlib.compress(disp_f16.tobytes(), level=1)).decode("ascii")
        return {
            "width": int(disp.shape[1]),
            "height": int(disp.shape[0]),
            "disp_zlib_b64": payload,
            "infer_ms": round((time.monotonic() - t0) * 1000.0, 1),
        }

    @app.post("/pointmap")
    def pointmap(req: PointmapRequest):
        try:
            rgb = _decode_rgb_b64(req.image_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"invalid image_b64: {exc}") from exc
        if req.fov_x is not None and not (1.0 < float(req.fov_x) < 179.0):
            raise HTTPException(status_code=422, detail=f"invalid fov_x: {req.fov_x}")
        t0 = time.monotonic()
        pts = svc.infer_pointmap(rgb, req.fov_x, req.resolution_level)
        buf = io.BytesIO()
        np.save(buf, pts, allow_pickle=False)
        return Response(
            content=buf.getvalue(),
            media_type="application/octet-stream",
            headers={
                "X-Infer-Ms": f"{(time.monotonic() - t0) * 1000.0:.1f}",
                "X-Shape": f"{pts.shape[0]}x{pts.shape[1]}x{pts.shape[2]}",
            },
        )

    return app


def main() -> None:
    models_dir = _default_models_dir()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8214)
    ap.add_argument("--fs-root", default=str(models_dir / "foundation_stereo"))
    ap.add_argument("--fs-ckpt", default=str(models_dir / "foundation_stereo/pretrained_models/23-51-11/model_best_bp2.pth"))
    ap.add_argument("--fs-iters", type=int, default=16)
    ap.add_argument("--moge-ckpt", default=str(models_dir / "moge-3-vitg/model.pt"))
    ap.add_argument("--moge-resolution-level", type=int, default=9)
    ap.add_argument("--no-stereo", action="store_true")
    ap.add_argument("--no-moge", action="store_true")
    args = ap.parse_args()

    svc = Metric3DService(
        fs_root=Path(args.fs_root),
        fs_ckpt=Path(args.fs_ckpt),
        fs_iters=args.fs_iters,
        moge_ckpt=Path(args.moge_ckpt),
        moge_resolution_level=args.moge_resolution_level,
        enable_stereo=not args.no_stereo,
        enable_moge=not args.no_moge,
        models_dir=models_dir,
    )
    print(
        f"Metric-3D ready on {svc.device_name} (port={args.port}, "
        f"FS={svc.fs_model is not None}/{svc.fs_load_s}s, MoGe3={svc.moge_model is not None}/{svc.moge_load_s}s, "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB)",
        flush=True,
    )
    app = build_app(svc)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
