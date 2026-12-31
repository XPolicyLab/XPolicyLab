"""Camera identity, observation cache and object lookup; no native camera types."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal

from scipy.spatial.transform import Rotation

from disproof_rua.types import CameraFrame, OperationStopped, Pose, Object


@dataclass(eq=False, kw_only=True)
class Camera:
    id: str = ''
    actions: Any = field(repr=False)
    status: Literal['observed', 'missing'] = 'missing'
    frame: CameraFrame | None = field(default=None, init=False, repr=False)
    _cached_objects: tuple[Object, ...] = field(default=(), init=False, repr=False)
    required_actions: ClassVar[tuple[type, ...]] = ()
    _object_count: int = field(default=0, init=False, repr=False)

    @classmethod
    def initialize(cls, actions, *, id: str, **parameters):
        """Construct a camera without capturing an observation."""
        return cls(id=id, actions=actions, **parameters)

    @property
    def kind(self) -> str:
        return 'camera'

    @property
    def located(self) -> bool:
        return self.status == 'observed'

    @property
    def pose(self) -> Pose:
        if not self.located or self.frame is None:
            raise OperationStopped('unknown', f'Camera {self.id} has no available measurement')
        transform = self.frame.world_from_camera
        return Pose(tuple(transform[:3, 3]), tuple(Rotation.from_matrix(transform[:3, :3]).as_quat()))

    def get(self, identifier: str) -> Object:
        """Select an ID from this camera's most recent explicit observation."""
        for obj in self._cached_objects:
            if obj.id == identifier:
                return obj
        raise ValueError(f'Object ID is not in camera {self.id}\'s current observation: {identifier}')

    def _update(self, frame: CameraFrame, objects: list[Object]) -> None:
        if self.frame is not None and frame.sequence < self.frame.sequence:
            self._unavailable()
            raise ValueError('Camera sequence must not go backwards')
        records = []
        for obj in objects:
            self._object_count += 1
            records.append(replace(obj, id=f'{self.id}_obj_{self._object_count:03d}', camera_id=self.id))
        self.frame = frame
        self._cached_objects = tuple(records)
        self.status = 'observed'

    def _unavailable(self) -> None:
        self.status = 'missing'
        self._cached_objects = tuple(replace(obj, status='missing') for obj in self._cached_objects)

    def to_dict(self) -> dict:
        return {'id': self.id, 'kind': self.kind, 'type': type(self).__name__, 'status': self.status,
                'frame': self.frame.to_dict() if self.frame else None,
                'objects': [obj.to_dict() for obj in self._cached_objects]}
