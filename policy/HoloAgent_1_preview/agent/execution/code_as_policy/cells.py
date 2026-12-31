"""A killable persistent Python process with parent-owned robot admission."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.toolkit import ImageAttachment
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.client import ToolJob
from .bridge import CodePolicyBridge
from .client import CodeResult, Robot, ToolCallError


class CellKernel:
    def __init__(self, robot: Robot, directory: Path, *, background: CodePolicyBridge | None = None,
                 allow_finish: bool = False):
        self.robot = robot
        self.directory = directory
        self.background = background
        self.pending: tuple[str, str, ToolJob] | None = None
        self.allow_finish = allow_finish
        schemas = [schema for schema in robot.schemas if allow_finish or schema['name'] != 'finish']
        self.background_names = {'move', 'hold', 'actor_act'} & {schema['name'] for schema in schemas}
        self.receipts: dict[str, CodeResult] = {}
        self.receipt_tools: dict[str, str] = {}
        self.calibrations: dict[str, str] = {}
        directory.mkdir(parents=True, exist_ok=True)
        self.process = subprocess.Popen(
            [sys.executable, '-I', str(Path(__file__).with_name('cell_worker.py').resolve())],
            cwd=directory, env={'OPENBLAS_NUM_THREADS': '1'}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding='utf-8',
        )
        try:
            self._send({'schemas': schemas, 'background': background is not None})
        except BaseException:
            self.close()
            raise

    def _send(self, payload):
        self.process.stdin.write(json.dumps(payload, allow_nan=False) + '\n')
        self.process.stdin.flush()

    def interrupt(self):
        self.process.kill()

    def close(self):
        self.interrupt()
        self.process.wait(timeout=5)
        self.process.stdin.close()
        self.process.stdout.close()
        if self.pending is not None:
            self.pending[2].cancel()

    def record(self, receipt: CodeResult) -> None:
        if not receipt.call_id or receipt.call_id in self.receipts:
            raise RuntimeError('Missing or duplicate robot receipt; stop without replay')
        self.receipts[receipt.call_id] = receipt
        with (self.directory / f'receipt-{len(self.receipts)}.json').open('x', encoding='utf-8') as stream:
            stream.write(str(receipt))

    def _collect(self, name: str, get_receipt) -> tuple[CodeResult, bool]:
        try:
            receipt, ok = get_receipt(), True
        except ToolCallError as error:
            receipt, ok = error.result, False
        self.record(receipt)
        self.receipt_tools[receipt.call_id] = name
        execution = receipt.data.get('execution')
        if receipt.data.get('execution_uncertain') or isinstance(execution, dict) and execution.get('execution_uncertain'):
            raise RuntimeError(f'Uncertain execution: {receipt.call_id}; stopping without replay')
        return receipt, ok

    def _wait_pending(self) -> CodeResult:
        assert self.background is not None and self.pending is not None
        _, call_id, job = self.pending
        result = self.background.wait_cell_job(call_id, job)
        self.pending = None
        return self.robot.decode_result(result)

    def run(self, code: str) -> tuple[str, list[ImageAttachment], bool]:
        self._send(code)
        failed = False
        for line in self.process.stdout:
            message = json.loads(line)
            if message['op'] == 'calibration':
                try:
                    path = message['path']
                    digest = self.calibrations[path]
                    content = Path(path).read_bytes()
                    if hashlib.sha256(content).hexdigest() != digest:
                        raise ValueError('Calibration digest mismatch')
                    self._send({'text': content.decode('utf-8')})
                except (KeyError, TypeError, OSError, ValueError):
                    self._send({'error': 'Calibration unavailable. Use a published robot_calibration_path; do not guess geometry.'})
                continue
            if message['op'] == 'pixels':
                try:
                    image = self._image(message['call_id'], message['view'])
                except (KeyError, ValueError, TypeError, OSError) as error:
                    self._send({'error': f'View unavailable: {error}. Do not replay.'})
                else:
                    self._send({'image': base64.b64encode(image.data).decode('ascii')})
                continue
            if message['op'] == 'done':
                feedback = message['feedback']
                if self.pending is not None:
                    receipt, ok = self._collect(self.pending[0], self._wait_pending)
                    feedback['uncollected_job'] = {'call_id': receipt.call_id, 'call_ok': ok, 'error': receipt.error}
                    failed |= not ok
                text = json.dumps(feedback, indent=2, ensure_ascii=False)
                if len(text) > 20_000:
                    text = text[:20_000] + '\n[truncated]'
                images = []
                for index, view in enumerate(message['views']):
                    try:
                        image = (self._image(*view['receipt']) if 'receipt' in view else
                                 ImageAttachment(base64.b64decode(view['png'], validate=True), 'image/png'))
                    except (KeyError, ValueError, TypeError, OSError) as error:
                        text += f'\nDisplay {index + 1} unavailable: {error}. Use the same receipt; do not replay.'
                        failed = True
                    else:
                        images.append(image)
                return text, images, not (failed or 'exception' in feedback)
            op = message['op']
            if op not in ('call', 'submit', 'wait'):
                raise ValueError('Invalid worker message')
            if failed:
                self._send({'error': 'Earlier call failed. End this cell and reassess.'})
                continue
            if op == 'submit' and self.background is not None and self.pending is None and message['name'] in self.background_names:
                name = message['name']
                arguments = self.robot.prepare_arguments(name, message['arguments'])
                call_id, job = self.background.submit_cell_job(name, arguments)
                self.pending = name, call_id, job
                self._send({'job_id': job.job_id or call_id})
                continue
            if op == 'wait' and self.pending is not None and message['job_id'] == (self.pending[2].job_id or self.pending[1]):
                name = self.pending[0]
                receipt, ok = self._collect(name, self._wait_pending)
            elif op == 'call' and self.pending is None and (self.allow_finish or message['name'] != 'finish'):
                name = message['name']
                receipt, ok = self._collect(name, lambda: self.robot.call(name, **message['arguments']))
            else:
                failed = True
                self._send({'error': ('Wait for the submitted job before another robot call.' if self.pending else
                                      'Call not admitted. Return to the planner; do not replay.')})
                continue
            failed = not ok
            if failed:
                self._send({'error': f'{receipt.call_id}: {receipt.error or "call failed"}; inspect actual state before continuing'})
            else:
                if name in ('view_env_state', 'capture_scene'):
                    path = receipt.data.get('robot_calibration_path')
                    digest = receipt.data.get('robot_calibration_sha256')
                    if isinstance(path, str) and isinstance(digest, str):
                        self.calibrations[path] = digest
                self._send({'data': receipt.data, 'call_id': receipt.call_id, 'image_count': len(receipt.images),
                            'primitive': name})
        raise RuntimeError('Cell worker exited; execution may have occurred. Do not replay.')

    def _image(self, call_id: str, view: str | int) -> ImageAttachment:
        receipt = self.receipts[call_id]
        if isinstance(view, str):
            cameras = receipt.data.get('image_cameras', [])
            if (receipt.data.get('image_layout') or not isinstance(cameras, list)
                    or len(cameras) != len(receipt.images) or cameras.count(view) != 1):
                raise ValueError('Camera ambiguous or absent; inspect image_count and use an attachment index')
            view = cameras.index(view)
        if type(view) is not int or not 0 <= view < len(receipt.images):
            raise ValueError('Invalid attachment index')
        path = receipt.images[view]
        mime = {'.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp'}[path.suffix]
        return ImageAttachment(path.read_bytes(), mime)
