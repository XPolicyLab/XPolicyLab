"""Serve calibrated multi-view RGB estimates in a separate model runtime."""
import argparse
from functools import partial
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock
import time

import cv2
from depth_anything_3.api import DepthAnything3
import numpy as np
import torch

from disproof_rua.camera.triangulation import validate_calibration
from disproof_rua.client import decode, encode


class Reconstructor:
    def __init__(self, model: Path, device: str, resolution: int) -> None:
        self.resolution = resolution
        self.model = DepthAnything3.from_pretrained(str(model)).to(device).eval()
        weights = {}
        for path in sorted(model.glob('*.safetensors')):
            with path.open('rb') as stream:
                weights[path.name] = hashlib.file_digest(stream, 'sha256').hexdigest()
        self.provenance = {'family': 'Depth Anything 3', 'weights': weights, 'resolution': resolution}
        self.lock = Lock()

    @torch.inference_mode()
    def reconstruct(self, views: list[dict]) -> dict:
        if not 2 <= len(views) <= 4:
            raise ValueError('Supply two to four calibrated RGB views')
        images, intrinsics, camera_to_world = [], [], []
        for view in views:
            rgb = np.asarray(view['rgb'])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError('Each view must contain uint8 RGB')
            matrix = np.asarray(view['intrinsics'], dtype=float)
            pose = np.asarray(view['world_from_camera'], dtype=float)
            validate_calibration(matrix, pose)
            # DA3 uses a common processed image size. Preserve each camera's
            # actual ray geometry when resizing different-size observations.
            if images and rgb.shape != images[0].shape:
                height, width = images[0].shape[:2]
                scale = np.diag([width / rgb.shape[1], height / rgb.shape[0], 1.])
                rgb = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
                matrix = scale @ matrix
            images.append(np.array(rgb, copy=True, order='C'))
            intrinsics.append(matrix)
            camera_to_world.append(pose)
        poses = np.asarray(camera_to_world)
        if np.max(np.linalg.norm(poses[:, :3, 3] - poses[0, :3, 3], axis=1)) < .02:
            raise ValueError('Camera viewpoints have too little separation for metric estimation')
        with self.lock:
            prediction = self.model.inference(
                images, intrinsics=np.asarray(intrinsics), extrinsics=np.linalg.inv(poses),
                align_to_input_ext_scale=True, process_res=self.resolution,
                process_res_method='upper_bound_resize',
            )
        if prediction.intrinsics is None or prediction.conf is None:
            raise RuntimeError('Estimator did not return camera coordinates and confidence')
        matrices = prediction.intrinsics
        confidence = prediction.conf
        if len(prediction.depth) != len(images) or not np.isfinite(prediction.depth).any():
            raise RuntimeError('Estimator did not produce usable geometry')
        return {'model': self.provenance, 'estimates': [
            {'depth_m': depths.astype(np.float32), 'confidence': scores.astype(np.float32),
             'intrinsics': matrix}
            for depths, scores, matrix in zip(prediction.depth, confidence, matrices)
        ]}


class Request(BaseHTTPRequestHandler):
    def __init__(self, *args, reconstructor: Reconstructor, **kwargs):
        self.reconstructor = reconstructor
        super().__init__(*args, **kwargs)

    def respond(self, value: dict, status: int) -> None:
        payload = json.dumps(encode(value), allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        self.respond({'ready': True, 'model': self.reconstructor.provenance}, 200)

    def do_POST(self) -> None:
        started = time.monotonic()
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if self.path != '/reconstruct' or not 0 < size <= 32_000_000:
                raise ValueError('Expected a bounded /reconstruct RGB request')
            payload = decode(json.loads(self.rfile.read(size)))
            reply, status = {'value': self.reconstructor.reconstruct(**payload)}, 200
        except (ValueError, KeyError, TypeError, RuntimeError, OSError, np.linalg.LinAlgError) as exc:
            reply, status = {'error': f'{type(exc).__name__}: {exc}'}, 400
        print(json.dumps({'operation': self.path, 'status': status,
                          'elapsed_s': time.monotonic() - started}), flush=True)
        self.respond(reply, status)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--resolution', type=int, default=504)
    parser.add_argument('--port', type=int, default=8099)
    args = parser.parse_args()
    torch.set_num_threads(2)
    reconstructor = Reconstructor(args.model.resolve(strict=True), args.device, args.resolution)
    handler = partial(Request, reconstructor=reconstructor)
    with ThreadingHTTPServer(('127.0.0.1', args.port), handler) as server:
        print(json.dumps({'ready': True, 'port': args.port, 'model': reconstructor.provenance}), flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
