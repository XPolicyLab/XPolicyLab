"""Shared SAM3 text-prompted 2D semantic segmentation worker (zero sim depth/calib)."""
import atexit
import json
import os
import subprocess
import sys
import tempfile
import numpy as np

_SAM3_PROC = None


def _cleanup_worker():
    global _SAM3_PROC
    if _SAM3_PROC is not None and _SAM3_PROC.poll() is None:
        try:
            if _SAM3_PROC.stdin:
                _SAM3_PROC.stdin.close()
            _SAM3_PROC.wait(timeout=3)
        except Exception:
            try:
                _SAM3_PROC.kill()
            except Exception:
                pass
    _SAM3_PROC = None


atexit.register(_cleanup_worker)


_WORKER_CODE = r"""
import json, os, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sam3_repo = os.environ.get("SRHARNESS_SAM3_REPO", "/mnt/nas/wangdongwei/sam3")
if os.path.isdir(sam3_repo) and sam3_repo not in sys.path:
    sys.path.insert(0, sam3_repo)

import sam3
from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
torch.inference_mode().__enter__()

sam3_root = Path(sam3.__file__).resolve().parent
bpe_path = sam3_root / "assets" / "bpe_simple_vocab_16e6.txt.gz"
ckpt_path = os.environ.get("SRHARNESS_SAM3_CKPT")
if not ckpt_path:
    for _cand in (
        "/mnt/data/model_zoo/zhaoliming/models/facebook/sam3/sam3.pt",
        "/mnt/nas/wangdongwei/sam3/checkpoints/modelscope/facebook_sam3/sam3.pt",
    ):
        if os.path.exists(_cand):
            ckpt_path = _cand
            break
model = build_sam3_image_model(
    bpe_path=str(bpe_path),
    checkpoint_path=ckpt_path,
    device=device,
    load_from_HF=False,
)
processor = Sam3Processor(model, device=device, confidence_threshold=0.25)
print("__SR_SAM3_READY__", flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    rgb = np.load(req["rgb_path"])
    if rgb.ndim == 3 and rgb.shape[2] > 3:
        rgb = rgb[..., :3]
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    H, W = rgb.shape[:2]
    prompts = req["prompts"]
    score_thresh = float(req.get("score_thresh", 0.30))
    max_per_prompt = int(req.get("max_per_prompt", 12))

    pil_img = Image.fromarray(rgb)
    state = processor.set_image(pil_img)
    save_dict = {}
    meta = {}
    for pi, prompt in enumerate(prompts):
        processor.reset_all_prompts(state)
        processor.confidence_threshold = score_thresh
        state = processor.set_text_prompt(prompt, state)
        scores_t = state.get("scores", None)
        boxes_t = state.get("boxes", None)
        masks_t = state.get("masks", None)
        if scores_t is None or scores_t.numel() == 0:
            meta[str(pi)] = {"prompt": prompt, "scores": [], "boxes": []}
            continue
        scores = scores_t.detach().float().cpu().numpy().reshape(-1)
        boxes = boxes_t.detach().float().cpu().numpy().reshape(-1, 4)
        masks = masks_t.detach().cpu().numpy()
        if masks.ndim == 4:
            masks = masks[:, 0]
        masks = (masks > 0.5)
        order = np.argsort(-scores)[:max_per_prompt]
        scores = scores[order]
        boxes = boxes[order]
        masks = masks[order]
        save_dict[f"m_{pi}"] = np.packbits(masks.astype(np.uint8), axis=-1)
        meta[str(pi)] = {
            "prompt": prompt,
            "scores": [float(s) for s in scores],
            "boxes": [[float(x) for x in b] for b in boxes],
            "shape": [int(masks.shape[0]), int(H), int(W)],
        }
    save_dict["meta_json"] = np.array(json.dumps(meta))
    np.savez(req["out_path"], **save_dict)
    del state
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("__SR_SAM3_OK__", flush=True)
"""


def _get_worker():
    global _SAM3_PROC
    if _SAM3_PROC is not None and _SAM3_PROC.poll() is None:
        return _SAM3_PROC
    py_bin = os.environ.get(
        "SRHARNESS_SAM3_PYTHON",
        "/mnt/nas/wujin/RUA/FAST_RUA/robodojo/env-sam/bin/python",
    )
    if not os.path.exists(py_bin):
        raise FileNotFoundError(f"SAM3 worker python not found: {py_bin}")
    print(f"[SRHarness-SAM3] Spawning persistent worker via {py_bin}...", flush=True)
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.pop("PYTHONPATH", None)
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    proc = subprocess.Popen(
        [py_bin, "-u", "-c", _WORKER_CODE],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
        env=env,
    )
    while True:
        ready = proc.stdout.readline()
        if not ready:
            raise RuntimeError("SAM3 worker failed to start (EOF before __SR_SAM3_READY__)")
        if ready.strip() == "__SR_SAM3_READY__":
            break
    print("[SRHarness-SAM3] Worker ready.", flush=True)
    _SAM3_PROC = proc
    return proc


def segment_sam3(
    rgb: np.ndarray,
    prompts,
    score_thresh: float = 0.30,
    max_per_prompt: int = 12,
):
    """Run SAM3 text-prompted segmentation on one RGB image for a list of prompts.

    Returns:
        dict[str, list[dict]]: mapping each prompt -> list of detections sorted by score desc:
            {"score": float, "box": [x0, y0, x1, y1], "mask": np.ndarray(H, W, bool), "area": int}
    """
    if isinstance(prompts, str):
        prompts = [prompts]
    prompts = list(prompts)
    rgb_u8 = np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)
    H, W = rgb_u8.shape[:2]

    proc = _get_worker()
    with tempfile.TemporaryDirectory(prefix="sr_sam3_") as td:
        rgb_path = os.path.join(td, "rgb.npy")
        out_path = os.path.join(td, "out.npz")
        np.save(rgb_path, rgb_u8)
        req = {
            "rgb_path": rgb_path,
            "out_path": out_path,
            "prompts": prompts,
            "score_thresh": float(score_thresh),
            "max_per_prompt": int(max_per_prompt),
        }
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        while True:
            resp = proc.stdout.readline()
            if not resp:
                raise RuntimeError("SAM3 worker died during inference")
            if resp.strip() == "__SR_SAM3_OK__":
                break
        data = np.load(out_path, allow_pickle=False)
        meta = json.loads(str(data["meta_json"]))
        results = {}
        for pi, prompt in enumerate(prompts):
            info = meta.get(str(pi), {"scores": [], "boxes": []})
            scores = info.get("scores", [])
            boxes = info.get("boxes", [])
            dets = []
            if scores:
                packed = data[f"m_{pi}"]
                n_det, mh, mw = info["shape"]
                unpacked = np.unpackbits(packed, axis=-1)[..., :mw].astype(bool)
                for k in range(n_det):
                    mk = unpacked[k]
                    dets.append({
                        "score": float(scores[k]),
                        "box": [float(v) for v in boxes[k]],
                        "mask": mk,
                        "area": int(mk.sum()),
                    })
            results[prompt] = dets
        return results


def segment_sam3_union(rgb: np.ndarray, prompts, score_thresh: float = 0.30):
    """Return {prompt: bool(H, W)} union mask for each prompt."""
    dets = segment_sam3(rgb, prompts, score_thresh=score_thresh)
    H, W = rgb.shape[:2]
    out = {}
    for p, lst in dets.items():
        m = np.zeros((H, W), dtype=bool)
        for d in lst:
            m |= d["mask"]
        out[p] = m
    return out
