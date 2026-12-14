"""Connect ordinary Python programs to the running case's device service."""
from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from functools import wraps
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
import socket
from types import MappingProxyType
from typing import Any
import zlib

import numpy as np

from disproof_rua.robot import ArmState, Robot, RobotState
from disproof_rua.types import (
    action_interfaces, BackendError, CameraFrame, ElevationState, EpisodeEnded, GripperState, OperationStopped, Pose, Result, Object, Region
)
from disproof_rua.camera import Camera


class Connection:
    """Shared device access and runtime errors for the current execution session."""
    def __init__(self, robot: Robot, cameras: Mapping[str, Camera], *, socket_path: Path | None = None):
        self.robot = robot
        self.cameras = MappingProxyType(dict(cameras))
        self.error: str | None = None
        self.budget: dict[str, int] | None = None
        self._socket_path = socket_path

    def finish(self) -> None:
        """End this attempt without moving, claiming success or changing the native budget."""
        if self._socket_path is None:
            raise RuntimeError('Attach with connect() before finishing an attempt')
        _raise_error(request(self._socket_path, 'finish'))

    def _unavailable(self) -> None:
        self.robot.status = 'missing'
        for camera in self.cameras.values():
            camera._unavailable()

    def to_dict(self) -> dict:
        return {'error': self.error, 'budget': self.budget, 'robot': self.robot.to_dict(),
                'cameras': {name: camera.to_dict() for name, camera in self.cameras.items()}}


# Only measurement records cross the socket; never Python source or arbitrary objects.
# Arrays use lossless compression; client and service share the same frozen package.
_RECORDS: dict[str, type] = {cls.__name__: cls for cls in (
    Pose, GripperState, ElevationState, ArmState, RobotState, CameraFrame, Region, Result, Object)}


def encode(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError('Object arrays cannot be sent to devices')
        return {'$array': base64.b64encode(zlib.compress(value.tobytes(), level=1)).decode(),
                'dtype': value.dtype.str, 'shape': value.shape}
    if is_dataclass(value) and type(value).__name__ in _RECORDS:
        return {'$record': type(value).__name__, 'fields': {f.name: encode(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, tuple):
        return {'$tuple': [encode(item) for item in value]}
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, Mapping):
        return {key: encode(item) for key, item in value.items()}
    return value


def decode(value: Any) -> Any:
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    if '$array' in value:
        dtype = np.dtype(value['dtype'])
        if dtype.hasobject:
            raise TypeError('Object arrays cannot be received from devices')
        data = zlib.decompress(base64.b64decode(value['$array']))
        return np.frombuffer(data, dtype=dtype).reshape(value['shape'])
    if '$record' in value:
        return _RECORDS[value['$record']](**{key: decode(item) for key, item in value['fields'].items()})
    if '$tuple' in value:
        return tuple(decode(item) for item in value['$tuple'])
    return {key: decode(item) for key, item in value.items()}


def request(socket_path: Path, command: str, *, timeout: float | None = 1800, **arguments) -> dict:
    """Send one device-service request. Device errors remain in the response."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(socket_path))
        connection.sendall(json.dumps(encode({'command': command, **arguments}), allow_nan=False).encode() + b'\n')
        with connection.makefile('rb') as stream:
            line = stream.readline()
    if not line:
        raise ConnectionError('Device service disconnected before returning a result')
    return decode(json.loads(line))


def device_capabilities(device_type: type) -> tuple[type, ...]:
    """Find shared SDK skills without exporting the private hardware class."""
    base_type = Robot if issubclass(device_type, Robot) else Camera
    namespace = ('disproof_rua.robot.skills.' if base_type is Robot
                 else 'disproof_rua.camera.skills.')
    bases = [base for base in device_type.__mro__
             if base.__module__.startswith(namespace) and not issubclass(base, base_type)]
    return tuple(base for base in bases if not any(
        base is not other and issubclass(other, base) for other in bases))


def action_methods(device: Robot | Camera | type[Robot] | type[Camera]) -> dict:
    methods = {}
    device_type = device if isinstance(device, type) else type(device)
    for interface in action_interfaces(device_type):
        for name in sorted(interface.__abstractmethods__):
            method = getattr(interface, name)
            if name in methods and inspect.signature(methods[name]) != inspect.signature(method):
                raise TypeError(f'Conflicting action interfaces for {name}')
            methods[name] = method
    return methods


def _raise_error(reply):
    error = reply.get('error')
    if not error:
        return
    message = error['message']
    if reply.get('state_error'):
        message += '; state refresh failed: ' + reply['state_error']
    if error['type'] == 'operation':
        raise OperationStopped(error['status'], message)
    if error['type'] == 'ended':
        raise EpisodeEnded(message)
    if error['type'] == 'argument':
        raise ValueError(message)
    raise BackendError(message)


class _Transport:
    def __init__(self, path: Path):
        self.path = path
        self.connection: Connection | None = None

    def action(self, device, name, args, kwargs):
        capture = isinstance(device, Camera) and name == 'capture'
        if capture:
            device._unavailable()
        try:
            reply = request(self.path, 'action', device=device.id, name=name, args=args, kwargs=kwargs)
        except (OSError, ValueError) as exc:
            if self.connection is not None:
                self.connection.error = str(exc)
                self.connection._unavailable()
            raise BackendError(f'Device connection failed: {exc}') from exc
        if self.connection is not None and 'robot' in reply:
            robot = self.connection.robot
            robot.state, robot.status = reply['robot']['state'], reply['robot']['status']
            self.connection.error = reply['connection_error']
            self.connection.budget = reply.get('budget')
            if capture and reply.get('error'):
                device._unavailable()
        _raise_error(reply)  # Install measurements before propagating the original error.
        return reply['value']

    def bind_camera(self, camera):
        update = camera._update

        @wraps(update)
        def remember(frame, objects):
            update(frame, objects)
            try:
                reply = request(self.path, 'remember', camera=camera.id, frame=camera.frame,
                                cached_objects=camera._cached_objects, object_count=camera._object_count)
                _raise_error(reply)
            except Exception as exc:
                camera._unavailable()
                if isinstance(exc, OSError):
                    raise BackendError(f'Observation cache connection failed: {exc}') from exc
                raise
        camera._update = remember


def connect() -> Connection:
    """Attach to the current case without resetting it or taking new camera images.

    Run control scripts serially. Each connection gets the last explicit camera
    snapshots; robot measurements are read again by the device service.
    """
    address = os.environ.get('DISPROOF_RUA_SOCKET')
    if not address:
        raise RuntimeError('No active case: DISPROOF_RUA_SOCKET is not set')
    transport = _Transport(Path(address))
    reply = request(transport.path, 'connect')
    _raise_error(reply)

    def load_public(reference):
        if not reference['module'].startswith('disproof_rua.'):
            raise ValueError('Device clients can load only shared SDK classes')
        cls = getattr(import_module(reference['module']), reference['class'])
        if not isinstance(cls, type):
            raise TypeError('Device descriptions must reference classes')
        return cls

    def create(spec) -> Any:
        base = Robot if spec['kind'] == 'robot' else Camera
        capabilities = tuple(load_public(reference) for reference in spec['capabilities'])
        interfaces = tuple(load_public(reference) for reference in spec['interfaces'])
        cls = type(spec['type'], (*capabilities, base), {'required_actions': interfaces})
        def bind(name, interface):
            defaults = spec.get('action_defaults', {}).get(name, {})
            signature = inspect.signature(interface)
            signature = signature.replace(parameters=[
                parameter.replace(default=defaults.get(parameter.name, parameter.default))
                for parameter in signature.parameters.values()])
            @wraps(interface)
            def call(actions, *args, **kwargs):
                signature.bind(actions, *args, **kwargs)
                return transport.action(device, name, args, kwargs)
            setattr(call, '__isabstractmethod__', False)
            setattr(call, '__signature__', signature)
            return call

        methods = {name: bind(name, method) for name, method in action_methods(cls).items()}
        # Remove redundant parent interfaces to keep Python's MRO unambiguous.
        declared = action_interfaces(cls)
        interfaces = tuple(i for i in declared if not any(
            i is not j and issubclass(j, i) for j in declared))
        actions = type('DeviceActions', interfaces, methods)()
        device = cls(actions=actions, **spec['fields'])
        if isinstance(device, Camera):
            device.frame = spec['frame']
            device._cached_objects = spec['cached_objects']
            device._object_count = spec['object_count']
            transport.bind_camera(device)
        return device

    connection = Connection(create(reply['robot']), {name: create(spec) for name, spec in reply['cameras'].items()},
                            socket_path=transport.path)
    connection.error = reply['connection_error']
    connection.budget = reply.get('budget')
    transport.connection = connection
    return connection


def device_spec(device) -> dict:
    """Describe a public device for reconstruction in an independent client."""
    base = Robot if isinstance(device, Robot) else Camera
    reference = lambda cls: {'module': cls.__module__, 'class': cls.__name__}
    spec = {'kind': device.kind, 'type': type(device).__name__,
            'capabilities': [reference(cls) for cls in device_capabilities(type(device))],
            'interfaces': [reference(cls) for cls in action_interfaces(type(device))],
            'fields': {f.name: getattr(device, f.name) for f in fields(base) if f.init and f.name != 'actions'}}
    spec['action_defaults'] = {
        name: {parameter.name: parameter.default
               for parameter in inspect.signature(getattr(device.actions, name)).parameters.values()
               if parameter.default is not inspect.Parameter.empty}
        for name in action_methods(device)}
    if isinstance(device, Camera):
        spec.update(frame=device.frame, cached_objects=device._cached_objects, object_count=device._object_count)
    return spec
