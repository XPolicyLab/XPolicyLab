"""Episode-local interpreter. The parent owns every primitive and attachment."""
import ast
import base64
import builtins
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from itertools import product
import io
import json
import math
import sys
import traceback
from types import SimpleNamespace

import numpy
from PIL import Image


def send(message):
    print(json.dumps(message, allow_nan=False), file=sys.__stdout__, flush=True)


def receive():
    return json.loads(input())


def request(message):
    send(message)
    result = receive()
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result


def invoke(name, /, **arguments):
    return SimpleNamespace(**request({'op': 'call', 'name': name, 'arguments': arguments}))


def submit(name, /, **arguments):
    return request({'op': 'submit', 'name': name, 'arguments': arguments})['job_id']


def wait(job_id):
    return SimpleNamespace(**request({'op': 'wait', 'job_id': job_id}))


def motion_summary(receipt, previous=None) -> dict:
    """Project original-goal errors; compare only matching move goals and frames."""
    if receipt.primitive != 'move' or (previous is not None and previous.primitive != 'move'):
        raise ValueError('motion_summary requires saved move receipts')
    feedback = receipt.data.get('feedback') or {}
    prior = (previous.data.get('feedback') or {}) if previous is not None else {}
    reason = feedback.get('stop_reason')
    evidence = feedback.get('stop_evidence') or {}
    status = {'max_steps': 'budget_exhausted', 'stalled': 'stalled', 'diverging': 'diverging',
              'planning_rejected': 'ik_rejected' if evidence.get('reason') == 'ik_failed' else 'planning_rejected'}
    summary = {'call_id': receipt.call_id, 'status': status.get(reason, reason or 'unknown')}
    if reason == 'preflight_rejected':
        summary['stop_evidence'] = evidence
    summary.update({key: feedback[key] for key in ('steps_executed', 'pose_reached', 'targets_reached') if key in feedback})
    summary['arms'] = arms = {}
    for name, arm in (feedback.get('arms') or {}).items():
        arms[name] = fields = {key: arm[key] for key in ('actual_pose', 'position_error_m', 'orientation_error_rad') if key in arm}
        if reason != 'max_steps':
            continue
        fields['progress'] = 'unknown'
        before = (prior.get('arms') or {}).get(name, {})
        frame = (feedback.get('control_frames') or {}).get(name)
        if (not arm.get('target_pose') or arm['target_pose'] != before.get('target_pose') or not frame
                or frame != (prior.get('control_frames') or {}).get(name)):
            continue
        keys = ('position_error_m', 'orientation_error_rad')
        if all(type(source.get(key)) in (int, float) and math.isfinite(source[key]) for key in keys for source in (arm, before)):
            changes = [before[key] - arm[key] for key in keys]
            fields['progress'] = 'net_closer' if min(changes) >= 0 and max(changes) > 0 else 'no_clear_improvement'
    return summary


class FeedbackStream:
    """Keep the same head/tail preview as PyRUA-Lean without buffering full logs."""

    def __init__(self, limit: int = 8000):
        self.half = limit // 2
        self.head = self.tail = ''
        self.size = 0

    def write(self, text: str) -> int:
        take = min(self.half - len(self.head), len(text))
        self.head += text[:take]
        self.tail = (self.tail + text[max(take, len(text) - self.half):])[-self.half:]
        self.size += len(text)
        return len(text)

    def flush(self) -> None:
        pass

    def preview(self) -> str:
        omitted = self.size - len(self.head) - len(self.tail)
        marker = f'\n... [{omitted} chars omitted] ...\n' if omitted else ''
        return self.head + marker + self.tail


def value_preview(text: str) -> str:
    stream = FeedbackStream(4000)
    stream.write(text)
    return stream.preview()


class Cell:
    def __init__(self, schemas, background):
        specs = {spec['name']: spec for spec in schemas}
        robot = SimpleNamespace(**{name: partial(invoke, name) for name in specs})
        robot.names = tuple(specs)
        robot.schema = lambda name: specs[name]
        if background:
            robot.submit, robot.wait = submit, wait
        names = ('abs all any bool dict enumerate filter float int isinstance len list map max min '
                 'range reversed round set sorted str sum tuple zip Exception RuntimeError ValueError')
        ops = ('array asarray arange linspace zeros ones eye stack concatenate clip cross dot '
               'sin cos sqrt abs mean min max minimum maximum argmin argmax pi').split()
        numeric = SimpleNamespace(**{name: getattr(numpy, name) for name in ops},
                                  linalg=SimpleNamespace(norm=numpy.linalg.norm, inv=numpy.linalg.inv,
                                                         solve=numpy.linalg.solve))
        modules = {'numpy': numeric, 'json': SimpleNamespace(load=json.load),
                   'itertools': SimpleNamespace(product=product)}

        sample = numpy.array([0.0])
        sample.min(), sample.max()

        def cell_import(name, globals=None, locals=None, fromlist=(), level=0):
            if level or name not in modules or any(item.startswith('_') or item == '*' for item in fromlist or ()):
                raise ValueError('Only declared numeric and calibration imports are available')
            return modules[name]

        allowed = {name: getattr(builtins, name) for name in names.split()}
        allowed['__import__'] = cell_import
        self.namespace = {'__builtins__': allowed, 'open': self.open_calibration,
                          'print': print, 'log': print, 'display': self.display, 'robo': robot,
                          'pixels': self.pixels, 'math': math, 'np': numeric, 'motion_summary': motion_summary}

    @staticmethod
    def open_calibration(path: str) -> io.StringIO:
        send({'op': 'calibration', 'path': path})
        reply = receive()
        if 'error' in reply:
            raise ValueError(reply['error'])
        return io.StringIO(reply['text'])

    @staticmethod
    def pixels(receipt, view=0):
        send({'op': 'pixels', 'call_id': receipt.call_id, 'view': view})
        response = receive()
        if 'error' in response:
            raise ValueError(response['error'])
        with Image.open(io.BytesIO(base64.b64decode(response['image']))) as image:
            return numpy.array(image.convert('RGB'))

    def display(self, receipt, view=None):
        if isinstance(receipt, numpy.ndarray):
            if (view is not None or receipt.dtype != numpy.uint8 or receipt.ndim != 3
                    or receipt.shape[2] != 3 or not all(receipt.shape[:2])):
                raise ValueError('display(array) requires a nonempty uint8 RGB image and no view selector')
            buffer = io.BytesIO()
            Image.fromarray(receipt).save(buffer, format='PNG')
            self.views.append({'png': base64.b64encode(buffer.getvalue()).decode('ascii')})
        else:
            self.views.append({'receipt': [receipt.call_id, 0 if view is None else view]})

    def run(self, code):
        self.views = []
        stdout, stderr = FeedbackStream(), FeedbackStream()
        feedback = {}
        try:
            tree = ast.parse(code, filename='<cell>')
            for node in ast.walk(tree):
                if isinstance(node, ast.Import) and any(alias.name not in ('numpy', 'json') for alias in node.names):
                    raise ValueError('Only numpy, json and from itertools import product are available')
                if isinstance(node, ast.ImportFrom) and not (
                    not node.level and node.module == 'itertools' and all(alias.name == 'product' for alias in node.names)
                ):
                    raise ValueError('Only from itertools import product is available')
                if (isinstance(node, ast.ClassDef)
                        or isinstance(node, ast.alias) and (node.asname or node.name).startswith('_')
                        or isinstance(node, ast.Attribute) and node.attr.startswith('_')
                        or isinstance(node, ast.Name) and node.id.startswith('__')
                        or isinstance(node, ast.Attribute) and node.attr in {
                            'format', 'format_map', 'dump', 'tofile', 'ctypes', 'data_as', 'gi_frame', 'f_globals',
                            'f_locals', 'f_builtins', 'tb_frame', 'func', 'keywords', 'mro'}):
                    raise ValueError('Use the declared cell API, not imports or private attributes')
            tail = tree.body.pop().value if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with redirect_stdout(stdout), redirect_stderr(stderr):
                exec(compile(tree, '<cell>', 'exec'), self.namespace)
                if tail is not None:
                    value = eval(compile(ast.Expression(tail), '<cell>', 'eval'), self.namespace)
                    if value is not None:
                        feedback['value'] = value_preview(repr(value))
        except Exception:
            feedback['exception'] = value_preview(traceback.format_exc())
        feedback.update(stdout=stdout.preview(), stderr=stderr.preview())
        return {'op': 'done', 'feedback': feedback, 'views': self.views}


if __name__ == '__main__':
    cell = Cell(**receive())
    for line in sys.stdin:
        send(cell.run(json.loads(line)))
