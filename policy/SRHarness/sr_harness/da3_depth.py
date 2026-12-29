"""Shared Depth Anything 3 (DA3) monocular metric depth inference helper."""
import os
import sys
import types
import cv2
import numpy as np
from PIL import Image

_DA3_MODEL = None


def _ensure_da3_importable():
    repo_src = os.environ.get("SRHARNESS_DA3_REPO", "/mnt/nas/hanli/Depth-Anything-3/src")
    if os.path.isdir(repo_src) and repo_src not in sys.path:
        sys.path.insert(0, repo_src)
    # Optional moviepy stub if only video GS export is missing
    try:
        import moviepy.editor  # noqa: F401
    except Exception:
        sys.modules.setdefault("moviepy", types.ModuleType("moviepy"))
        sys.modules.setdefault("moviepy.editor", types.ModuleType("moviepy.editor"))


def get_da3_model():
    global _DA3_MODEL
    if _DA3_MODEL is None:
        import torch
        _ensure_da3_importable()
        from depth_anything_3.api import DepthAnything3

        model_path = os.environ.get(
            "SRHARNESS_DA3_MODEL",
            "/mnt/nas/wangdongwei/models/DA3NESTED-GIANT-LARGE",
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[SRHarness-DA3] Loading {model_path} on {device}...", flush=True)
        model = DepthAnything3.from_pretrained(model_path).to(device)
        model.eval()
        _DA3_MODEL = model
    return _DA3_MODEL


def infer_da3_depth(rgb: np.ndarray, process_res: int = 504) -> np.ndarray:
    """Estimate metric depth (H, W) float32 in meters from an RGB uint8 image using DA3."""
    import torch

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {rgb.shape}")
    H, W = rgb.shape[:2]
    pil_img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
    model = get_da3_model()
    with torch.no_grad():
        pred = model.inference(image=[pil_img], process_res=process_res)
    depth = np.asarray(pred.depth[0], dtype=np.float32)
    if depth.shape != (H, W):
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    return depth
