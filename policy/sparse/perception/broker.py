"""Host-side file RPC broker: sandbox /work/.task_rpc/req/<id>.json -> SAM3 server -> resp/<id>.json.

Runs as a thread inside the Agent (runner) process, one per episode. The sandbox keeps --network=none.
The broker never trusts paths from the sandbox: it resolves the image itself from the episode's own
observation directory, validates every field, and logs each request to <episode>/task_rpc.jsonl.
"""
import json
import math
import re
import threading
import time
import urllib.request
from pathlib import Path

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
MODES = ('full', 'crop', 'box')
PLAN_CHECK_TIMEOUT_S = 90.0  # IK + path search for two groups can take a while


def _validate(req):
    if not isinstance(req, dict):
        raise ValueError('request must be an object')
    oid = req.get('observation_id')
    if not isinstance(oid, str) or not re.fullmatch(r'obs_\d{5}', oid):
        raise ValueError('invalid observation_id')
    if req.get('camera') not in CAMERAS:
        raise ValueError('invalid camera')
    prompt = req.get('prompt')
    if not isinstance(prompt, str) or not 0 < len(prompt) <= 120 or not prompt.isprintable():
        raise ValueError('prompt must be 1-120 printable characters')
    box = req.get('box_xyxy')
    if box is not None:
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in box)
                and box[2] > box[0] and box[3] > box[1]):
            raise ValueError('box_xyxy must be [x0,y0,x1,y1] with x1>x0, y1>y0')
    mode = req.get('mode', 'full')
    if mode not in MODES or (mode in ('crop', 'box') and box is None):
        raise ValueError('mode must be full, or crop/box with a box')
    thr = float(req.get('threshold', 0.4))
    if not 0.05 <= thr <= 0.95:
        raise ValueError('threshold must be in [0.05, 0.95]')
    n = int(req.get('max_masks', 5))
    if not 1 <= n <= 20:
        raise ValueError('max_masks must be in [1, 20]')
    points = req.get('points') or []
    if not (isinstance(points, list) and len(points) <= 8 and all(
            isinstance(p, dict) and set(p) <= {'uv', 'label'} and isinstance(p.get('uv'), list) and len(p['uv']) == 2
            and all(isinstance(v, (int, float)) and math.isfinite(v) and 0 <= v < 2000 for v in p['uv'])
            and p.get('label', 1) in (0, 1) for p in points)):
        raise ValueError('points must be a list of at most 8 {uv: [u, v], label: 1|0}')
    return {'observation_id': oid, 'camera': req['camera'], 'prompt': prompt, 'box_xyxy': box, 'mode': mode,
            'threshold': thr, 'max_masks': n, 'points': points}


class TaskRpcBroker(threading.Thread):
    def __init__(self, work, observations, url='http://127.0.0.1:18800', timeout_s=20.0, log_path=None):
        super().__init__(name='task-rpc-broker', daemon=True)
        self.base = Path(work) / '.task_rpc'
        self.observations = Path(observations).resolve()
        self.url, self.timeout_s = url.rstrip('/'), float(timeout_s)
        self.log_path = Path(log_path) if log_path else None
        self.stop_event = threading.Event()
        (self.base / 'req').mkdir(parents=True, exist_ok=True)
        (self.base / 'resp').mkdir(parents=True, exist_ok=True)
        for d in ('req', 'resp'):
            (self.base / d).chmod(0o777)  # the sandbox user creates and removes files here

    def stop(self):
        self.stop_event.set()

    def run(self):
        while not self.stop_event.is_set():
            try:
                pending = sorted((self.base / 'req').glob('*.json'))
            except OSError:
                pending = []
            for f in pending:
                self._handle(f)
            self.stop_event.wait(0.02)

    def _reply(self, rid, out):
        tmp = self.base / 'resp' / f'.{rid}.tmp'
        tmp.write_text(json.dumps(out))
        tmp.chmod(0o666)
        tmp.replace(self.base / 'resp' / f'{rid}.json')

    def _plan_check(self, rid, raw, t0):
        """task.check_plan: forward the groups to the policy process (<episode>/plan_check/req), which dry-runs the
        controller while it waits for the agent's reply, and relay its answer. Only the groups are passed on."""
        groups = raw.get('groups')
        if not isinstance(groups, list) or not 1 <= len(groups) <= 2 or len(json.dumps(groups)) > 20000:
            out = {'ok': False, 'error': 'groups: a list of one or two action groups'}
        else:
            base = self.observations.parent / 'plan_check'
            (base / 'req').mkdir(parents=True, exist_ok=True)
            tmp = base / 'req' / f'.{rid}.tmp'
            tmp.write_text(json.dumps({'groups': groups}))
            tmp.replace(base / 'req' / f'{rid}.json')
            resp, out = base / 'resp' / f'{rid}.json', None
            deadline = time.time() + PLAN_CHECK_TIMEOUT_S
            while time.time() < deadline and not self.stop_event.is_set():
                if resp.exists():
                    try:
                        out = json.loads(resp.read_text())
                        resp.unlink(missing_ok=True)
                        break
                    except (OSError, json.JSONDecodeError):
                        pass
                time.sleep(0.05)
            if out is None:
                (base / 'req' / f'{rid}.json').unlink(missing_ok=True)
                out = {'ok': False, 'error': f'plan check: no answer within {PLAN_CHECK_TIMEOUT_S:.0f} s '
                                             '(the controller answers only while it waits for a plan)'}
        self._reply(rid, out)
        if self.log_path:
            with self.log_path.open('a') as fh:
                fh.write(json.dumps({'time': time.time(), 'id': rid, 'kind': 'plan_check', 'ms': round((time.time() - t0) * 1e3, 1),
                                     'ok': out.get('ok'), 'error': out.get('error')}) + '\n')

    def _handle(self, f):
        t0 = time.time()
        rid = f.stem
        try:
            raw = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            return  # partially written; the client writes atomically, so retry next poll
        f.unlink(missing_ok=True)
        if isinstance(raw, dict) and raw.get('kind') == 'plan_check':
            return self._plan_check(rid, raw, t0)
        try:
            req = _validate(raw)
            image = self.observations / req['observation_id'] / (req['camera'] + '.rgb.npy')
            if not image.resolve().is_relative_to(self.observations) or not image.is_file():
                raise ValueError('observation image not found for this episode')
            body = json.dumps({k: req[k] for k in ('prompt', 'box_xyxy', 'mode', 'threshold', 'max_masks', 'points')}
                              | {'image_path': str(image)}).encode()
            http = urllib.request.Request(self.url + '/segment', data=body, headers={'Content-Type': 'application/json'})
            try:
                out = json.load(urllib.request.urlopen(http, timeout=self.timeout_s))
            except urllib.error.HTTPError as exc:
                out = {'error': json.loads(exc.read() or b'{}').get('error', f'HTTP {exc.code}')}
        except Exception as exc:  # noqa: BLE001 - every failure becomes an error reply, never a crash
            req, out = raw if isinstance(raw, dict) else {}, {'error': repr(exc)[:300]}
        tmp = self.base / 'resp' / f'.{rid}.tmp'
        tmp.write_text(json.dumps(out))
        tmp.chmod(0o666)
        tmp.replace(self.base / 'resp' / f'{rid}.json')
        if self.log_path:
            rec = {'time': time.time(), 'id': rid, 'ms': round((time.time() - t0) * 1e3, 1),
                   'request': {k: req.get(k) for k in ('observation_id', 'camera', 'prompt', 'box_xyxy', 'mode')},
                   'n_masks': len(out.get('masks', [])), 'error': out.get('error'),
                   'server_ms': (out.get('timing_ms') or {}).get('total')}
            with self.log_path.open('a') as fh:
                fh.write(json.dumps(rec) + '\n')
