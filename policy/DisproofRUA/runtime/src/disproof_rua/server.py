"""Assemble declared devices, supervise execution and serve independent Python clients."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass, fields, replace
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
import socketserver
import sys
import threading
import time
from typing import get_type_hints

from disproof_rua.types import (
    AdapterSetup, RobotSpec, CameraSpec, action_interfaces, CameraFrame, EpisodeEnded, Result, OperationStopped, NativeScore
)
from disproof_rua.client import Connection, action_methods, device_capabilities, device_spec, decode, encode
from disproof_rua.settings import RuntimeSettings
from disproof_rua.utils import Tracer, public_value
from disproof_rua.camera import Camera
from disproof_rua.robot import Robot
from disproof_rua.robot.actions import GripperControl


@dataclass(frozen=True)
class EpisodeResult:
    """Private final measurements collected before native resources close."""
    status: str
    native_success: bool | None
    actions: int
    error: str | None = None
    sim_steps: int | None = None
    native_score: NativeScore | None = None

    def __post_init__(self):
        if self.native_score is not None and not isinstance(self.native_score, NativeScore):
            raise TypeError('Episode native score must be an evaluator measurement or None')

    @property
    def model_declared_done(self) -> bool:
        return self.status == 'model_done'

    def to_dict(self) -> dict:
        return {**{f.name: public_value(getattr(self, f.name)) for f in fields(self)},
                'model_declared_done': self.model_declared_done}

    @classmethod
    def from_dict(cls, data) -> EpisodeResult:
        values = {f.name: data[f.name] for f in fields(cls) if f.name in data}
        if values.get('native_score') is not None:
            values['native_score'] = NativeScore.from_dict(values['native_score'])
        return cls(**values)


@contextmanager
def device_deadline(seconds):
    """Bound device I/O; state recovery gets its own short deadline afterward."""
    def expired(signum, frame):
        raise TimeoutError('Device call timed out')
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError('Device service must run on the main thread')
    handler = signal.signal(signal.SIGALRM, expired)
    timer = signal.setitimer(signal.ITIMER_REAL, max(.001, seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *timer)
        signal.signal(signal.SIGALRM, handler)


class Episode:
    def __init__(self, connection: Connection, evaluator=None, *, resources=None, private_paths=(),
                 max_actions: int | None = 256, action_timeout_s: float = 60,
                 case_timeout_s: float | None = 3600, trace=None):
        self.connection = connection
        self.evaluator = evaluator
        self.resources = resources if resources is not None else ExitStack()
        self.private_paths = tuple(private_paths)
        self.max_actions = max_actions
        self.action_timeout_s = action_timeout_s
        self.deadline = float('inf') if case_timeout_s is None else time.monotonic() + case_timeout_s
        self.action_count = 0
        self.frame_sequence = 0
        self.trace = trace or Tracer()
        self.closed = self.stopping = False
        self.finish_requested = False
        self.result = None
        self.initial_steps = evaluator.steps if evaluator is not None else None
        devices = [connection.robot, *connection.cameras.values()]
        self.devices = {device.id: device for device in devices}
        if len(self.devices) != len(devices):
            raise ValueError('Device IDs must be unique')
        self.methods = {device.id: action_methods(device) for device in devices}

    def refresh_robot(self) -> str | None:
        robot = self.connection.robot
        robot.status = 'missing'
        try:
            with device_deadline(min(5., self.action_timeout_s)):
                with self.trace.span('runtime', 'robotics_timing'):
                    measured = robot._read_state()
            robot.state, robot.status = measured, 'observed'
        except Exception as exc:
            return f'{type(exc).__name__}: {exc}'
        return None

    def evaluate(self):
        if self.evaluator is None:
            return None
        with self.trace.span('runtime', 'robotics_timing'):
            return self.evaluator.evaluate()

    def stop_reason(self, evaluation=None):
        if self.connection.error:
            return 'error'
        if self.closed:
            return 'closed'
        external_end = getattr(self.evaluator, 'termination_reason', None)
        if external_end is not None:
            return external_end
        evaluation = self.evaluate() if evaluation is None else evaluation
        if evaluation is not None and evaluation.success:
            return 'native_success'
        if evaluation is not None and evaluation.truncated:
            return 'horizon'
        if evaluation is not None and evaluation.terminated:
            return 'native_failure'
        if time.monotonic() >= self.deadline:
            return 'case_timeout'
        if self.max_actions is not None and self.action_count >= self.max_actions:
            return 'action_limit'
        if self.finish_requested:
            return 'model_done'
        return None

    def state(self):
        evaluation = self.evaluate()
        reason = self.stop_reason(evaluation)
        return {**self.connection.to_dict(), 'native_success': evaluation.success if evaluation is not None else None,
                'instruction': getattr(self.evaluator, 'instruction', None),
                'has_evaluator': self.evaluator is not None,
                'episode_ended': reason is not None, 'stop_reason': reason, 'actions': self.action_count,
                'budget': self.step_budget()}

    def step_budget(self):
        """Expose native action accounting only when the evaluator declares a limit."""
        evaluator = self.evaluator
        limit = getattr(evaluator, 'step_limit', None)
        if evaluator is None or limit is None:
            return None
        used = evaluator.steps
        if type(limit) is not int or limit <= 0 or type(used) is not int or used < 0:
            raise ValueError('Native step budget must use nonnegative integer accounting')
        return {'used': used, 'limit': limit, 'remaining': max(0, limit - used)}

    def connect(self):
        state_error = self.refresh_robot()
        return {'robot': device_spec(self.connection.robot),
                'cameras': {name: device_spec(camera) for name, camera in self.connection.cameras.items()},
                'connection_error': self.connection.error, 'state_error': state_error,
                'budget': self.step_budget()}

    def action(self, device: str, name: str, args=(), kwargs=None):
        value = error = state_error = None
        target = self.devices[device]
        interface = self.methods[device][name]  # Only declared actions are callable.
        method = getattr(target.actions, name)
        return_type = get_type_hints(interface)['return']
        command = return_type is Result
        arguments = inspect.signature(method).bind(*args, **(kwargs or {}))
        arguments.apply_defaults()
        # Sensor reads remain available after success/action limit, but never after closure or a device fault.
        if command:
            reason = self.stop_reason()
        elif self.closed:
            reason = 'closed'
        elif self.connection.error:
            reason = 'error'
        elif time.monotonic() >= self.deadline:
            reason = 'case_timeout'
        else:
            reason = None
        if reason:
            error = {'type': 'ended', 'message': reason}
        else:
            if isinstance(target, Camera) and return_type is CameraFrame:
                target._unavailable()  # A fresh capture still needs successful client-side perception.
            if command:
                self.action_count += 1
                if isinstance(target, Robot):
                    target.status = 'missing'
            try:
                with device_deadline(min(self.action_timeout_s, self.deadline - time.monotonic())):
                    with self.trace.span('runtime', 'robotics_timing'):
                        value = method(*args, **(kwargs or {}))
                    if not isinstance(value, return_type):
                        raise TypeError(f'{name} must return {return_type.__name__}')
                    if isinstance(value, CameraFrame):
                        value = replace(value, sequence=self.frame_sequence)
                        self.frame_sequence += 1
            except EpisodeEnded as exc:
                error = {'type': 'ended', 'message': str(exc)}
            except OperationStopped as exc:
                if command:
                    value = Result(exc.status, exc.message)
                else:
                    error = {'type': 'operation', 'status': exc.status, 'message': exc.message}
            except Exception as exc:
                self.connection.error = f'{name}: {type(exc).__name__}: {exc}'
                error = {'type': 'backend', 'message': self.connection.error}
            finally:
                # A failed or interrupted command may still have moved the robot.
                # Do not let a second failure replace its original result/error.
                if command and isinstance(target, Robot):
                    state_error = self.refresh_robot()
                    if state_error and error is None:
                        message = 'Action finished, but robot state is unavailable'
                        if isinstance(value, Result) and not value.success:
                            message = f'Action {value.status}: {value.message}'
                        error = {'type': 'operation', 'status': 'unknown', 'message': message}
                if isinstance(target, Camera) and return_type is CameraFrame and error:
                    target._unavailable()
                self.trace.write('runtime', 'action', {
                    'device': device, 'name': name, 'kind': 'command' if command else 'measurement',
                    'arguments': public_value(dict(arguments.arguments)), 'result': public_value(value),
                    'error': error, 'state_error': state_error,
                    'robot': self.connection.robot.to_dict() if command else None})
        return {'value': value, 'error': error, 'state_error': state_error,
                'robot': {'state': self.connection.robot.state, 'status': self.connection.robot.status},
                'connection_error': self.connection.error, 'budget': self.step_budget()}

    def remember(self, camera, frame, cached_objects, object_count):
        target = self.connection.cameras[camera]
        if not isinstance(frame, CameraFrame) or (target.frame is not None and frame.sequence < target.frame.sequence):
            raise ValueError('Invalid camera snapshot sequence')
        if object_count < target._object_count:
            raise ValueError('Stale camera snapshot; reconnect before observing')
        target.frame, target._cached_objects, target._object_count = frame, cached_objects, object_count
        target.status = 'observed'
        return {}

    def finish(self):
        """Stop accepting control without closing the status socket under the Actor."""
        if self.stop_reason() is None:
            self.finish_requested = True
            self.trace.write('runtime', 'finish_requested', {
                'actions': self.action_count, 'budget': self.step_budget()})
        return {}

    def close(self, status='closed'):
        if self.result is not None:
            return self.result
        error = self.connection.error
        success = None
        sim_steps = None
        native_score = None
        try:
            evaluation = self.evaluate()
            success = evaluation.success if evaluation is not None else None
            native_score = evaluation.native_score if evaluation is not None else None
            status = self.stop_reason(evaluation) or status
            steps = self.evaluator.steps if self.evaluator is not None else None
            if steps is not None and self.initial_steps is not None:
                sim_steps = steps - self.initial_steps
        except Exception as exc:
            status = 'error'
            error = f'{error or ""} evaluation: {exc}'.strip()
        if native_score is not None:
            # Flush the measurement to the private harness pipe before Kit or
            # another native backend can block or exit during resource cleanup.
            try:
                self.trace.write('runtime', 'native_score', {
                    'native_score': native_score.to_dict(), 'native_success': success,
                    'sim_steps': sim_steps, 'status': status, 'captured_before_cleanup': True})
            except Exception as exc:
                status = 'error'
                error = f'{error or ""} score trace: {exc}'.strip()
        self.closed = True
        try:
            self.resources.close()
        except Exception as exc:
            status = 'error'
            error = f'{error or ""} close: {exc}'.strip()
        self.result = EpisodeResult(status, success, self.action_count, error, sim_steps, native_score)
        # Emit the final result after cleanup so the archived event includes errors.
        self.trace.write('runtime', 'episode', public_value(self.result))
        return self.result


def load_adapter(path: Path):
    """Load exactly the selected external file; native SDK imports belong there."""
    path = path.resolve(strict=True)
    name = '_disproof_rua_adapter_' + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f'Cannot load Python adapter: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
        if not callable(getattr(module, 'open_adapter', None)):
            raise TypeError('Adapter must provide open_adapter(config) as a context manager')
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def assemble_connection(setup: AdapterSetup) -> Connection:
    """Validate all device contracts before initializing any device measurements."""
    if not isinstance(setup, AdapterSetup):
        raise TypeError('open_adapter must yield AdapterSetup')
    declarations: list[tuple[str, RobotSpec | CameraSpec, type[Robot] | type[Camera]]] = [('robot', setup.robot, Robot)]
    declarations.extend((name, spec, Camera) for name, spec in setup.cameras.items())
    if 'robot' in setup.cameras:
        raise ValueError('Device IDs must be unique')
    for name, spec, base in declarations:
        if not isinstance(name, str) or not name:
            raise ValueError('Device IDs must be nonempty strings')
        if not isinstance(spec.device_type, type) or not issubclass(spec.device_type, base):
            raise TypeError(f'{name} must declare a {base.__name__} type')
        for interface in action_interfaces(spec.device_type):
            if not isinstance(spec.actions, interface):
                raise TypeError(f'{name} requires {interface.__name__}')
        if base is Robot:
            jaws = spec.parameters.get('effectors', {})
            if any(width is not None for width in jaws.values()) and not isinstance(spec.actions, GripperControl):
                raise TypeError(f'{name} requires GripperControl for declared actuated grippers')
        action_methods(spec.device_type)
        for capability in device_capabilities(spec.device_type):
            for method_name, method in inspect.getmembers(capability, inspect.isfunction):
                if not method_name.startswith('_') and getattr(spec.device_type, method_name) is not method:
                    raise TypeError(f'Private hardware classes cannot override shared skill {method_name}')
    robot = setup.robot.device_type.initialize(setup.robot.actions, id='robot', **setup.robot.parameters)
    cameras = {name: spec.device_type.initialize(spec.actions, id=name, **spec.parameters)
               for name, spec in setup.cameras.items()}
    return Connection(robot, cameras)


def create_episode(settings: RuntimeSettings, trace: Tracer) -> Episode:
    """Open external resources and transfer their cleanup to the active episode."""
    resources = ExitStack()
    try:
        module = load_adapter(settings.adapter_path)
        setup = resources.enter_context(module.open_adapter(settings.adapter_config))
        connection = assemble_connection(setup)
        return Episode(connection, setup.evaluator, resources=resources, private_paths=setup.private_paths,
                       max_actions=settings.max_actions, action_timeout_s=settings.action_timeout_s,
                       case_timeout_s=settings.case_timeout_s, trace=trace)
    except BaseException:
        resources.close()
        raise


def describe_device(device) -> dict:
    def describe(method, implementation=None):
        signature = inspect.signature(method)
        if implementation is not None:
            defaults = {p.name: p.default for p in inspect.signature(implementation).parameters.values()
                        if p.default is not inspect.Parameter.empty}
            signature = signature.replace(parameters=[
                p.replace(default=defaults.get(p.name, p.default)) for p in signature.parameters.values()])
        return {'signature': str(signature.replace(parameters=[p for name, p in signature.parameters.items()
                                                               if name != 'self'])),
                'description': inspect.getdoc(method) or ''}
    base = Robot if isinstance(device, Robot) else Camera
    sources = (base, *device_capabilities(type(device)))
    skills = {name: describe(method) for cls in sources for name, method in inspect.getmembers(cls, inspect.isfunction)
              if not name.startswith('_') and name != 'to_dict'}
    return {
        'type': type(device).__name__,
        'sources': {cls.__name__: cls.__module__.replace('.', '/') + '.py'
                    for cls in (*sources, *action_interfaces(type(device)))},
        'skills': skills,
        'actions': {name: describe(method, getattr(device.actions, name))
                    for name, method in action_methods(device).items()},
    }


def serve(session: Episode, socket_path: Path):
    # A lost reply may be requested again, but its physical operation must run once.
    seen: dict[str, str] = {}
    replies: OrderedDict[str, bytes] = OrderedDict()
    cached_bytes = 0

    class Handler(socketserver.StreamRequestHandler):
        def reply(self, payload):
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The result remains cached even when its connection disappears.

        def handle(self):
            nonlocal cached_bytes
            request_id = None
            new_request_id: str | None = None
            try:
                raw = self.rfile.readline()
                data = json.loads(raw)
                request_id = data.pop('_request_id', None)
                if request_id is not None:
                    if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
                        raise ValueError('Invalid request ID')
                    fingerprint = hashlib.sha256(raw).hexdigest()
                    if request_id in seen:
                        if seen[request_id] != fingerprint:
                            raise ValueError('Request ID reused with different arguments')
                        if request_id not in replies:
                            raise ValueError('Reply retired; this request will not execute again')
                        session.trace.write('harness', 'request_replay', {'request_id': request_id})
                        self.reply(replies[request_id])
                        return
                    seen[request_id] = fingerprint
                    new_request_id = request_id
                data = decode(data)
                command = data.pop('command')
                if command == 'connect':
                    result = session.connect()
                elif command == 'action':
                    result = session.action(**data)
                elif command == 'remember':
                    result = session.remember(**data)
                elif command == 'finish':
                    result = session.finish(**data)
                elif command == 'state':
                    result = {**session.state(), 'private_paths': [str(p) for p in session.private_paths], 'api': {
                        'robot': describe_device(session.connection.robot),
                        'cameras': {name: describe_device(camera) for name, camera in session.connection.cameras.items()}}}
                elif command == 'close':
                    result = public_value(session.close(**data))
                    # The final private trace carries grading; an Actor can also
                    # request closure, but must never receive partial-score feedback.
                    result.pop('native_score', None)
                else:
                    raise ValueError(f'Unknown device request: {command}')
            except Exception as exc:
                result = {'error': {'type': 'argument', 'message': f'{type(exc).__name__}: {exc}'}}
            try:
                payload = json.dumps(encode(result), allow_nan=False).encode() + b'\n'
            except Exception as exc:
                payload = json.dumps({'error': {'type': 'backend', 'message': f'Reply encoding failed: {exc}'}}).encode() + b'\n'
            if new_request_id is not None:
                replies[new_request_id] = payload
                cached_bytes += len(payload)
                while cached_bytes > 64 * 1024 * 1024 and len(replies) > 1:
                    _, expired = replies.popitem(last=False)
                    cached_bytes -= len(expired)
                # Keep ID tombstones after eviction, so an old request can never rerun.
            self.reply(payload)
    try:
        with socketserver.UnixStreamServer(str(socket_path), Handler) as server:
            server.timeout = .2  # Recheck shutdown even if select retries an interrupted wait.
            while not session.closed and not session.stopping:
                server.handle_request()
    except InterruptedError:
        if not session.stopping:
            raise
    finally:
        session.close()
        socket_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('settings', type=Path)
    parser.add_argument('--socket', type=Path, required=True)
    parser.add_argument('--events-fd', type=int, required=True)
    args = parser.parse_args()
    settings = RuntimeSettings.from_dict(json.loads(args.settings.read_text()))
    with os.fdopen(args.events_fd, 'w') as events:
        session = create_episode(settings, Tracer(stream=events, compact=not settings.save_trace))
        def stop(signum, frame):
            session.stopping = True
            raise InterruptedError('Device service stopping')
        signal.signal(signal.SIGTERM, stop)
        serve(session, args.socket)


if __name__ == '__main__':
    main()
