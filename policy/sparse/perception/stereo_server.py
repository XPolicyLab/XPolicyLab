"""Stereo depth service: POST /depth with an .npz body (ref_rgb, ref_K, ref_T, src_rgb[n], src_T[n], optional src_K[n])
-> .npz (depth float32 with +inf = unknown, tier uint8, sigma float32, info json). GET /health.
Runs in its own environment with the stereo network on one GPU; the policy process only sends RGB frames and calibration.
Usage: python stereo_server.py --port 18810 --model-root /path/FoundationStereo-master"""
import argparse
import io
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stereo_core as core  # noqa: E402

LOCK = threading.Lock()
STATS = {'requests': 0, 'errors': 0, 'seconds': 0.0}


def load_model(root, ckpt, iters):
    os.environ.setdefault('XFORMERS_DISABLED', '1')
    import torch
    sys.path.insert(0, root)
    from omegaconf import OmegaConf
    from core.foundation_stereo import FoundationStereo
    from core.utils.utils import InputPadder
    ckpt = ckpt or f'{root}/pretrained_models/23-51-11/model_best_bp2.pth'
    cfg = OmegaConf.load(os.path.join(os.path.dirname(ckpt), 'cfg.yaml'))
    if 'vit_size' not in cfg:
        cfg['vit_size'] = 'vitl'
    model = FoundationStereo(cfg)
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=False)['model'])
    model.cuda().eval()
    iters = int(iters or cfg.get('valid_iters', 32))

    def run(L, R):
        a = torch.as_tensor(np.ascontiguousarray(L)).cuda().float()[None].permute(0, 3, 1, 2)
        b = torch.as_tensor(np.ascontiguousarray(R)).cuda().float()[None].permute(0, 3, 1, 2)
        padder = InputPadder(a.shape, divis_by=32, force_square=False)
        a, b = padder.pad(a, b)
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=True):
            d = model.forward(a, b, iters=iters, test_mode=True)
        return padder.unpad(d.float()).data.cpu().numpy().reshape(L.shape[0], L.shape[1]).astype(np.float64)
    return run


def _crop(rgb, K, T, focus, zoom):
    """View of a window around `focus` (projected with K, T), enlarged `zoom` times to the original image size."""
    import cv2
    H, W = rgb.shape[:2]
    Xc = (np.linalg.inv(np.asarray(T, float)) @ np.r_[focus, 1.0])[:3]
    u, v = K[0, 0] * Xc[0] / -Xc[2] + K[0, 2], -K[1, 1] * Xc[1] / -Xc[2] + K[1, 2]
    w, h = int(W / zoom), int(H / zoom)
    x0 = int(np.clip(u - w / 2, 0, W - w)) if np.isfinite(u) else (W - w) // 2
    y0 = int(np.clip(v - h / 2, 0, H - h)) if np.isfinite(v) else (H - h) // 2
    img = cv2.resize(rgb[y0:y0 + h, x0:x0 + w], (W, H), interpolation=cv2.INTER_CUBIC)
    Kz = np.asarray(K, float).copy()
    Kz[0, 2] -= x0
    Kz[1, 2] -= y0
    Kz[0] *= W / w
    Kz[1] *= H / h
    return core.make_view(img, Kz, T), (x0, y0, w, h)


def handle(stereo, body):
    z = np.load(io.BytesIO(body), allow_pickle=False)
    rgb, K, T = z['ref_rgb'], z['ref_K'], z['ref_T']
    src, sT = z['src_rgb'], z['src_T']
    sK = z['src_K'] if 'src_K' in z else np.repeat(K[None], len(src), 0)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or K.shape != (3, 3) or T.shape != (4, 4):
        raise ValueError('bad reference frame')
    if not 0 <= len(src) <= 12 or (len(src) and (src.shape[1:] != rgb.shape or sT.shape != (len(src), 4, 4))):
        raise ValueError('bad source frames')
    ref = core.make_view(rgb, K, T)
    srcs = [core.make_view(src[i], sK[i], sT[i]) for i in range(len(src))]
    fuse_args = {k: float(z[k]) for k in ('sigma1', 'sigma2', 'loose_mm') if k in z}
    zoom = float(z['zoom']) if 'zoom' in z else 1.0
    if zoom > 1.01:      # enlarge a window around a focus point (given in the frame of the poses) in every image
        focus = np.asarray(z['focus'], float) if 'focus' in z else np.zeros(3)
        H, W = rgb.shape[:2]
        ref_c, (x0, y0, w, h) = _crop(rgb, K, T, focus, zoom)
        srcs_c = [_crop(src[i], sK[i], sT[i], focus, zoom)[0] for i in range(len(src))]
        with LOCK:
            dz, tz, sz, info = core.estimate(stereo, ref_c, srcs_c, **fuse_args)
        import cv2
        ok = np.isfinite(dz).astype(np.float32)
        cnt = cv2.resize(ok, (w, h), interpolation=cv2.INTER_AREA)
        val = cv2.resize(np.where(ok > 0, dz, 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
        depth = np.full((H, W), np.inf, np.float32)
        depth[y0:y0 + h, x0:x0 + w] = np.where(cnt > 0.6, val / np.maximum(cnt, 1e-6), np.inf)
        tier = np.zeros((H, W), np.uint8); tier[y0:y0 + h, x0:x0 + w] = (cnt > 0.6)
        sigma = np.full((H, W), np.nan, np.float32)
        info = dict(info, zoom=zoom, window=[x0, y0, w, h], known_fraction=float(np.isfinite(depth).mean()))
    else:
        with LOCK:
            depth, tier, sigma, info = core.estimate(stereo, ref, srcs, **fuse_args)
    out = io.BytesIO()
    np.savez_compressed(out, depth=depth, tier=tier, sigma=sigma, info=np.array(json.dumps(info)))
    return out.getvalue()


def make_handler(stereo):
    class Hd(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, data, ctype='application/json'):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path != '/health':
                return self._send(404, b'{"error":"not found"}')
            self._send(200, json.dumps({'ok': True, 'stats': STATS}).encode())

        def do_POST(self):
            if self.path != '/depth':
                return self._send(404, b'{"error":"not found"}')
            t0 = time.time()
            try:
                n = int(self.headers.get('Content-Length', 0))
                if not 0 < n < 64_000_000:
                    raise ValueError('bad body size')
                data = handle(stereo, self.rfile.read(n))
                STATS['requests'] += 1
                STATS['seconds'] += time.time() - t0
                self._send(200, data, 'application/octet-stream')
            except Exception as exc:
                STATS['errors'] += 1
                self._send(400, json.dumps({'error': repr(exc)[:500]}).encode())
    return Hd


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=18810)
    p.add_argument('--model-root', required=True)
    p.add_argument('--checkpoint', default=None)
    p.add_argument('--iters', type=int, default=None)
    a = p.parse_args()
    t0 = time.time()
    stereo = load_model(a.model_root, a.checkpoint, a.iters)
    print(f'[stereo] model loaded in {time.time() - t0:.1f}s; listening 127.0.0.1:{a.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', a.port), make_handler(stereo)).serve_forever()


if __name__ == '__main__':
    main()
