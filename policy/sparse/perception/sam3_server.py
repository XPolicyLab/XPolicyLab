import os
#!/usr/bin/env python3
"""Shared SAM3 segmentation service for sparse (127.0.0.1 only, one model, serialized GPU use).

POST /segment  JSON:
  image_path   absolute path of an RGB .npy (H,W,3 uint8) or .jpg/.png written by the observation pipeline
  prompt       text prompt (noun phrase)
  box_xyxy     optional [x0,y0,x1,y1] original pixels; with mode="box" it is a positive box prompt,
               with mode="crop" the region (plus margin) is cropped and upscaled before segmenting
  mode         "full" (default) | "box" | "crop"
  points       optional [{"uv": [u, v], "label": 1|0}] positive / negative points (original pixels). The SAM3 image
               processor takes box prompts only, so each point is sent as a small (2*POINT_HALF px) box with its label
  threshold    confidence threshold (default 0.4)
  max_masks    default 5
Response: {"masks": [{"score", "box_xyxy", "area_px", "bits"(base64 packbits of HxW bool)}], "shape":[H,W],
           "timing_ms": {...}, "cached": bool}
GET /health -> model/device/memory info.
"""
import argparse
import base64
import collections
import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import PIL.Image
import torch

from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

LOCK = threading.Lock()
RESULTS = collections.OrderedDict()   # (sha, prompt, box, mode, thr) -> response
STATES = collections.OrderedDict()    # (sha, crop) -> image state (backbone features)
MAX_RESULTS, MAX_STATES = 2048, 6
POINT_HALF = 6                        # px: a point prompt is sent as a (2*POINT_HALF)-px box around it
STATS = collections.Counter()


def load_image(path):
    p = Path(path)
    if p.suffix == '.npy':
        arr = np.load(p, allow_pickle=False)
    else:
        arr = np.asarray(PIL.Image.open(p).convert('RGB'))
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError('expected uint8 RGB HxWx3')
    return arr


def pack(mask):
    return base64.b64encode(np.packbits(mask.astype(bool).reshape(-1))).decode()


class Segmenter:
    def __init__(self, checkpoint, device):
        t = time.time()
        self.model = build_sam3_image_model(checkpoint_path=checkpoint, load_from_HF=False, device=device)
        self.proc = Sam3Processor(self.model, device=device, confidence_threshold=0.4)
        self.device = device
        self.load_s = time.time() - t

    def _state(self, key, image):
        if key in STATES:
            STATES.move_to_end(key)
            STATS['image_cache_hit'] += 1
            return STATES[key]
        state = self.proc.set_image(PIL.Image.fromarray(image))
        STATES[key] = state
        while len(STATES) > MAX_STATES:
            STATES.popitem(last=False)
        return state

    def segment(self, req):
        t0 = time.time()
        image = load_image(req['image_path'])
        sha = hashlib.sha256(image.tobytes()).hexdigest()
        mode = req.get('mode', 'full')
        box = req.get('box_xyxy')
        thr = float(req.get('threshold', 0.4))
        points = [(float(p["uv"][0]), float(p["uv"][1]), int(p.get("label", 1))) for p in (req.get("points") or [])]
        key = (sha, req["prompt"], tuple(box) if box else None, mode, thr, tuple(points))
        if key in RESULTS:
            STATS['result_cache_hit'] += 1
            out = dict(RESULTS[key]); out['cached'] = True
            return out
        H, W = image.shape[:2]
        ox, oy, sx, sy = 0, 0, 1.0, 1.0
        work = image
        if mode == 'crop':
            if not box:
                raise ValueError('mode=crop requires box_xyxy')
            x0, y0, x1, y1 = [float(v) for v in box]
            m = 0.25 * max(x1 - x0, y1 - y0) + 8
            x0, y0 = int(max(0, x0 - m)), int(max(0, y0 - m))
            x1, y1 = int(min(W, x1 + m)), int(min(H, y1 + m))
            work = image[y0:y1, x0:x1]
            ox, oy = x0, y0
        t1 = time.time()
        # SAM3 runs in bfloat16 autocast (as in the official examples); autocast is thread-local,
        # so it is entered per request inside the GPU lock.
        with LOCK, torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=self.device.startswith('cuda')):
            t_lock = time.time()
            state = self._state((sha, mode, ox, oy, work.shape), work)
            self.proc.reset_all_prompts(state)
            self.proc.confidence_threshold = thr
            state = self.proc.set_text_prompt(prompt=req['prompt'], state=state)
            if mode == 'box' and box:
                x0, y0, x1, y1 = [float(v) for v in box]
                h, w = work.shape[:2]
                state = self.proc.add_geometric_prompt(
                    [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h], True, state)
            h, w = work.shape[:2]
            for u, v, label in points:  # point prompts as small boxes, in the (possibly cropped) work image
                u, v = u - ox, v - oy
                if 0 <= u < w and 0 <= v < h:
                    state = self.proc.add_geometric_prompt(
                        [u / w, v / h, 2 * POINT_HALF / w, 2 * POINT_HALF / h], bool(label), state)
            masks = state.get('masks')
            scores = state.get('scores')
            masks = masks.squeeze(1).cpu().numpy().astype(bool) if masks is not None and len(masks) else np.zeros((0,) + work.shape[:2], bool)
            scores = scores.float().cpu().numpy() if scores is not None and len(scores) else np.zeros(0)
            if self.device.startswith('cuda'):
                torch.cuda.synchronize()
            t_inf = time.time()
        order = np.argsort(-scores)[: int(req.get('max_masks', 5))]
        out_masks = []
        for i in order:
            full = np.zeros((H, W), bool)
            full[oy:oy + masks[i].shape[0], ox:ox + masks[i].shape[1]] = masks[i]
            ys, xs = np.nonzero(full)
            if len(xs) == 0:
                continue
            out_masks.append({'score': float(scores[i]), 'area_px': int(len(xs)),
                              'box_xyxy': [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                              'bits': pack(full)})
        out = {'masks': out_masks, 'shape': [H, W], 'image_sha256': sha, 'cached': False,
               'timing_ms': {'load': round((t1 - t0) * 1e3, 1), 'queue': round((t_lock - t1) * 1e3, 1),
                             'inference': round((t_inf - t_lock) * 1e3, 1), 'total': round((time.time() - t0) * 1e3, 1)}}
        RESULTS[key] = out
        while len(RESULTS) > MAX_RESULTS:
            RESULTS.popitem(last=False)
        STATS['segment'] += 1
        return out


def make_handler(seg):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != '/health':
                return self._send(404, {'error': 'not found'})
            info = {'ok': True, 'device': seg.device, 'model_load_s': round(seg.load_s, 1), 'stats': dict(STATS)}
            if seg.device.startswith('cuda'):
                info['gpu_mem_allocated_mb'] = round(torch.cuda.memory_allocated() / 2**20)
                info['gpu_mem_reserved_mb'] = round(torch.cuda.memory_reserved() / 2**20)
            self._send(200, info)

        def do_POST(self):
            if self.path != '/segment':
                return self._send(404, {'error': 'not found'})
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                self._send(200, seg.segment(req))
            except Exception as exc:
                STATS['error'] += 1
                self._send(400, {'error': repr(exc)[:500]})
    return H


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=18800)
    p.add_argument('--checkpoint', default=os.environ.get('SPARSE_SAM3_CHECKPOINT'), required=not os.environ.get('SPARSE_SAM3_CHECKPOINT'))
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    seg = Segmenter(a.checkpoint, a.device)
    print(f'[sam3] model loaded in {seg.load_s:.1f}s on {a.device}; listening 127.0.0.1:{a.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(seg)).serve_forever()


if __name__ == '__main__':
    main()
