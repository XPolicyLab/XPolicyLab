"""Explicit capture, perception and observation export over device Actions."""
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from disproof_rua.types import CameraFrame, Result, Object
from disproof_rua.utils import write_json
from ..actions import CameraCapture
from .. import library as lib


class Observation:
    id: str
    actions: Any
    _cached_objects: tuple[Object, ...]
    _unavailable: Callable[[], None]
    _update: Callable[[CameraFrame, list[Object]], None]
    to_dict: Callable[[], dict]
    required_actions = (CameraCapture,)

    def observe(self, *, save_path: str) -> Result:
        """Capture one calibrated view and return Objects, frame sequence and saved file paths."""
        try:
            directory = Path(save_path)
            paths = {key: directory / name for key, name in (
                ('observation', 'observation.json'), ('raw', 'raw.jpg'), ('annotated', 'annotated.jpg'))}
            self._unavailable()
            frame = self.actions.capture(camera=self.id)
            self._update(frame, lib.detect_objects(frame))
            paths['observation'].parent.mkdir(parents=True, exist_ok=True)
            saved = {key: path.as_posix() for key, path in paths.items()}
            lib.annotate_objects(frame, self._cached_objects).save(paths['annotated'], quality=92)
            Image.fromarray(frame.rgb).save(paths['raw'], quality=92)
            metadata = self.to_dict()
            metadata['frame'].update(intrinsics=frame.intrinsics.tolist(),
                                     world_from_camera=frame.world_from_camera.tolist())
            metadata['files'] = saved
            write_json(paths['observation'], metadata)
            return Result('success', value={'objects': self._cached_objects, 'sequence': frame.sequence, **saved})
        except (OSError, ValueError) as exc:
            return Result('failure', str(exc))
