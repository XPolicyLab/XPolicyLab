"""Serve official prompted segmentation independently of robot/simulator environments."""
import argparse
from functools import partial
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time

import numpy as np
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
import torch

from disproof_rua.client import decode, encode


class Segmenter:
    def __init__(self, checkpoint: Path, device: str):
        self.checkpoint_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.predictor = SAM2ImagePredictor(build_sam2(
            'configs/sam2.1/sam2.1_hiera_t.yaml', str(checkpoint),
            device=device, apply_postprocessing=False))
        self.lock = threading.Lock()
        self.image_sha256 = None

    @torch.inference_mode()
    def segment(self, rgb, bbox, seed=None):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError('Expected H x W x 3 uint8 RGB')
        box = np.asarray(bbox, dtype=float)
        if (box.shape != (4,) or not np.isfinite(box).all()
                or not 0 <= box[0] < box[2] <= 1000
                or not 0 <= box[1] < box[3] <= 1000):
            raise ValueError('Box must be ordered xyxy coordinates inside 0..1000')
        height, width = rgb.shape[:2]
        point = None
        if seed is not None:
            if (len(seed) != 2 or not np.isfinite(seed).all()
                    or not box[0] <= seed[0] < box[2] or not box[1] <= seed[1] < box[3]):
                raise ValueError('Foreground point must lie inside the box')
            point = np.asarray(seed, dtype=np.float32)[None] * [width / 1000, height / 1000]
        fingerprint = hashlib.sha256(rgb.tobytes() + str(rgb.shape).encode()).hexdigest()
        with self.lock:
            if fingerprint != self.image_sha256:
                self.predictor.set_image(np.array(rgb, copy=True, order='C'))
                self.image_sha256 = fingerprint
            masks, scores, _ = self.predictor.predict(
                box=box * [width / 1000, height / 1000, width / 1000, height / 1000],
                point_coords=point,
                point_labels=None if point is None else np.ones(1, dtype=np.int32),
                multimask_output=False)
        return {'mask': np.asarray(masks[0], dtype=bool), 'score': float(scores[0]),
                'model': 'sam2.1_hiera_tiny', 'checkpoint_sha256': self.checkpoint_sha256,
                'rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()}


class Request(BaseHTTPRequestHandler):
    def __init__(self, *args, segmenter: Segmenter, **kwargs):
        self.segmenter = segmenter
        super().__init__(*args, **kwargs)

    def do_GET(self):
        payload = json.dumps({'ready': True, 'model': 'sam2.1_hiera_tiny',
                              'checkpoint_sha256': self.segmenter.checkpoint_sha256}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        started = time.monotonic()
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if self.path != '/segment' or not 0 < size <= 32_000_000:
                raise ValueError('Expected a bounded /segment image request')
            arguments = decode(json.loads(self.rfile.read(size)))
            reply = {'value': self.segmenter.segment(**arguments)}
            status = 200
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            reply, status = {'error': f'{type(exc).__name__}: {exc}'}, 400
        payload = json.dumps(encode(reply), allow_nan=False).encode()
        print(json.dumps({'operation': self.path, 'status': status,
                          'elapsed_s': time.monotonic() - started}), flush=True)
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'mps', 'cuda'], default='cpu')
    parser.add_argument('--port', type=int, default=8097)
    args = parser.parse_args()
    torch.set_num_threads(2)
    segmenter = Segmenter(args.checkpoint, args.device)
    handler = partial(Request, segmenter=segmenter)
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler) as server:
        print(json.dumps({'ready': True, 'device': args.device, 'port': args.port,
                          'checkpoint_sha256': segmenter.checkpoint_sha256}), flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
