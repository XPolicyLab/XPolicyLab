"""Shared Depth Anything 3 (DA3) monocular metric depth inference helper."""
import atexit
import json
import os
import subprocess
import sys
import tempfile
import types
import cv2
import numpy as np
from PIL import Image

_DA3_MODEL = None
_DA3_PROC = None


def _cleanup_worker():
    global _DA3_PROC
    if _DA3_PROC is not None and _DA3_PROC.poll() is None:
        try:
            if _DA3_PROC.stdin:
                _DA3_PROC.stdin.close()
            _DA3_PROC.wait(timeout=3)
        except Exception:
            try:
                _DA3_PROC.kill()
            except Exception:
                pass
    _DA3_PROC = None


atexit.register(_cleanup_worker)


def _ensure_da3_importable():
    repo_src = os.environ.get("SRHARNESS_DA3_REPO", "/mnt/nas/hanli/Depth-Anything-3/src")
    if os.path.isdir(repo_src) and repo_src not in sys.path:
        sys.path.insert(0, repo_src)
    try:
        import moviepy.editor  # noqa: F401
    except Exception:
        sys.modules.setdefault("moviepy", types.ModuleType("moviepy"))
        sys.modules.setdefault("moviepy.editor", types.ModuleType("moviepy.editor"))


def _can_import_da3_in_process() -> bool:
    try:
        _ensure_da3_importable()
        import depth_anything_3.api  # noqa: F401
        return True
    except Exception:
        return False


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


_WORKER_CODE = r"""
import json, os, sys
import cv2, numpy as np, torch
from PIL import Image
sys.path.insert(0, os.environ.get("SRHARNESS_DA3_REPO", "/mnt/nas/hanli/Depth-Anything-3/src"))
from depth_anything_3.api import DepthAnything3

model_path = os.environ.get("SRHARNESS_DA3_MODEL", "/mnt/nas/wangdongwei/models/DA3NESTED-GIANT-LARGE")
device = "cuda" if torch.cuda.is_available() else "cpu"
model = DepthAnything3.from_pretrained(model_path).to(device)
model.eval()
print("__SR_DA3_READY__", flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rgb = np.load(req["rgb_path"])
    H, W = rgb.shape[:2]
    with torch.no_grad():
        pred = model.inference(image=[Image.fromarray(rgb)], process_res=int(req.get("process_res", 504)))
    depth = np.asarray(pred.depth[0], dtype=np.float32)
    if depth.shape != (H, W):
        depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    np.save(req["out_path"], depth)
    print("__SR_DA3_OK__", flush=True)
"""


def _read_until_marker(proc: subprocess.Popen, marker: str) -> None:
    for line in iter(proc.stdout.readline, ""):
        if line.strip() == marker:
            return
    raise RuntimeError(f"DA3 worker exited before emitting {marker} (rc={proc.poll()})")


def _get_worker():
    global _DA3_PROC
    if _DA3_PROC is None or _DA3_PROC.poll() is not None:
        da3_py = os.environ.get("SRHARNESS_DA3_PYTHON", "/root/miniconda3/envs/RoboDojo/bin/python")
        print(f"[SRHarness-DA3] Starting persistent DA3 worker via {da3_py}...", flush=True)
        _DA3_PROC = subprocess.Popen(
            [da3_py, "-u", "-c", _WORKER_CODE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        _read_until_marker(_DA3_PROC, "__SR_DA3_READY__")
    return _DA3_PROC


def infer_da3_depth(rgb: np.ndarray, process_res: int = 504) -> np.ndarray:
    """Estimate metric depth (H, W) float32 in meters from an RGB uint8 image using DA3."""
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB image, got {rgb.shape}")
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    H, W = rgb_u8.shape[:2]

    if _can_import_da3_in_process():
        import torch
        model = get_da3_model()
        with torch.no_grad():
            pred = model.inference(image=[Image.fromarray(rgb_u8)], process_res=process_res)
        depth = np.asarray(pred.depth[0], dtype=np.float32)
        if depth.shape != (H, W):
            depth = cv2.resize(depth, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        return depth

    proc = _get_worker()
    with tempfile.TemporaryDirectory(prefix="da3_") as td:
        rgb_p = os.path.join(td, "rgb.npy")
        out_p = os.path.join(td, "depth.npy")
        np.save(rgb_p, rgb_u8)
        proc.stdin.write(json.dumps({"rgb_path": rgb_p, "out_path": out_p, "process_res": process_res}) + "\n")
        proc.stdin.flush()
        _read_until_marker(proc, "__SR_DA3_OK__")
        return np.load(out_p)
