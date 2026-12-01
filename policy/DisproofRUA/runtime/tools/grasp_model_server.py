"""Serve pinned official GraspGenX inference outside simulator environments."""
import argparse
from functools import partial
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import uuid

import numpy as np
import torch
from graspgenx.grasp_server import GraspGenXSampler, load_grasp_gen_model
from graspgenx.utils.checkpoint_io import load_model_cfg

from disproof_rua.client import decode, encode


class GraspModel:
    def __init__(self, checkpoints: Path, record_directory: Path | None = None):
        self.record_directory = record_directory
        if record_directory is not None:
            record_directory.mkdir(parents=True, exist_ok=True)
        self.cfg = load_model_cfg(str(checkpoints / 'gen'), str(checkpoints / 'dis'))
        self.weights = {}
        expected = {'epoch_736.pth': '8b55f31cdb8340a573b4df27b027c15cff326bd6debcb389bf631d2aaab7ac44',
                    'epoch_1056.pth': 'cbf3f3bdb2e4c03fca8486ed24de0e6a8a859e6bd22bce2f1434a610335abd3e'}
        for file in checkpoints.glob('*/*.pth'):
            with file.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != expected.get(file.name):
                raise ValueError('Unverified grasp weights: ' + file.name)
            self.weights[file.name] = digest
        if set(self.weights) != set(expected):
            raise ValueError('Both pinned generator and discriminator weights are required')
        self.model = load_grasp_gen_model(self.cfg)
        self.samplers = {}
        self.lock = threading.Lock()

    @torch.inference_mode()
    def infer(self, points, sweep_volume_params):
        cloud = np.asarray(points, dtype=np.float32)
        if cloud.ndim != 2 or cloud.shape[1] != 3 or not 9 <= len(cloud) <= 200_000 or not np.isfinite(cloud).all():
            raise ValueError('Expected 9..200000 finite observed XYZ points in metres')
        key = json.dumps(sweep_volume_params, sort_keys=True)
        started = time.monotonic()
        with self.lock:
            if key not in self.samplers:
                self.samplers[key] = GraspGenXSampler.from_sweep_volume(
                    self.cfg, sweep_volume_params, model=self.model)
            poses, scores = GraspGenXSampler.run_inference(cloud, self.samplers[key],
                num_grasps=100, topk_num_grasps=100, grasp_threshold=-1.,
                min_grasps=100, max_tries=1, remove_outliers=False)
            grasps, confidence = poses.cpu().numpy(), scores.cpu().numpy()
        request_id = uuid.uuid4().hex
        if self.record_directory is not None:
            np.savez_compressed(self.record_directory / (request_id + '.npz'),
                                points=cloud, grasps=grasps, scores=confidence)
            (self.record_directory / (request_id + '.json')).write_text(key + '\n')
        return {'grasps': grasps, 'scores': confidence, 'request_id': request_id,
                'provenance': {'model': 'GraspGenX',
                    'model_commit': 'b9429097728cb1c430dd78b92edf17ba318aad03',
                    'weights': self.weights, 'points_sha256': hashlib.sha256(cloud.tobytes()).hexdigest(),
                    'seconds': time.monotonic() - started, 'remove_outliers': False,
                    'branch': 'official_diffusion', 'input_points': len(cloud)}}


class Request(BaseHTTPRequestHandler):
    def __init__(self, *args, model: GraspModel, token: str, **kwargs):
        self.model, self.token = model, token
        super().__init__(*args, **kwargs)

    def do_GET(self):
        payload = json.dumps({'ready': True, 'model': 'GraspGenX',
                              'checkpoint_sha256': self.model.weights}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        started = time.monotonic()
        try:
            if self.token and self.headers.get('Authorization') != 'Bearer ' + self.token:
                self.send_error(401)
                return
            size = int(self.headers.get('Content-Length', '0'))
            if self.path != '/grasps' or not 0 < size <= 32_000_000:
                raise ValueError('Expected a bounded /grasps point cloud request')
            value = self.model.infer(**decode(json.loads(self.rfile.read(size))))
            reply, status = {'value': value}, 200
            audit = {'request_id': value['request_id'], **value['provenance'], 'candidates': len(value['scores'])}
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            reply, status = {'error': f'{type(exc).__name__}: {exc}'}, 400
            audit = {'error': reply['error']}
        payload = json.dumps(encode(reply), allow_nan=False).encode()
        print(json.dumps({'operation': self.path, 'status': status,
                          'elapsed_s': time.monotonic() - started, **audit}), flush=True)
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8098)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--token-file', type=Path)
    parser.add_argument('--record-directory', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model = GraspModel(args.checkpoints, args.record_directory)
    token = args.token_file.read_text().strip() if args.token_file else ''
    if args.host != '127.0.0.1' and not token:
        raise ValueError('Non-loopback inference needs an authentication token')
    handler = partial(Request, model=model, token=token)
    with ThreadingHTTPServer((args.host, args.port), handler) as server:
        print(json.dumps({'ready': True, 'port': args.port, 'weights': model.weights}), flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
