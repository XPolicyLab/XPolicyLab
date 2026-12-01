"""Record labelled camera observations and rebuild episode-local landmark estimates."""
from collections.abc import Iterable
from dataclasses import dataclass, field
import fcntl
import json
import os
from pathlib import Path
from typing import BinaryIO

import numpy as np

from .triangulation import RayObservation, triangulate, validate_calibration


_VIEW_MERGE_DISTANCE_M = 0.001
_MAX_VIEWS_PER_LANDMARK = 8


@dataclass(frozen=True)
class _Sample:
    ray: RayObservation
    camera: str
    sequence: int
    observation: str | None
    revision: int


@dataclass
class _ObjectTrack:
    epoch: int = 0
    after_sequence: int = -1
    landmarks: dict[str, list[_Sample]] = field(default_factory=dict)


def _events(stream: BinaryIO, *, committed_only: bool = False) -> list[dict]:
    events = []
    for line_number, line in enumerate(stream, start=1):
        if not line.endswith(b'\n'):
            if committed_only:
                break
            raise ValueError(f'Incomplete scene memory record at line {line_number}')
        try:
            event = json.loads(line)
        except ValueError as error:
            raise ValueError(f'Invalid scene memory record at line {line_number}') from error
        if not isinstance(event, dict):
            raise ValueError(f'Expected a scene memory event at line {line_number}')
        events.append(event)
    return events


def read_events(journal: Path) -> list[dict]:
    """Read a consistent copy of the journal without connecting to a device."""
    try:
        stream = journal.open('rb')
    except FileNotFoundError:
        return []
    with stream:
        fcntl.flock(stream, fcntl.LOCK_SH)
        return _events(stream, committed_only=True)


def _id(value, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'{name} must be a nonempty string')
    return value


def _integer(value, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer of at least {minimum}')
    return value


def read_observation(path: Path) -> tuple[str, dict]:
    """Read saved camera metadata with a camera ID and frame sequence."""
    observation = json.loads(path.read_text(encoding='utf-8'))
    frame = observation.get('frame') if isinstance(observation, dict) else None
    if not isinstance(frame, dict):
        raise ValueError('Use a saved camera observation with frame metadata')
    camera = _id(observation.get('id'), 'Camera ID')
    _integer(frame.get('sequence'), 'Saved frame sequence', 0)
    return camera, frame


def _labelled_samples(event: dict, revision: int) -> Iterable[tuple[str, str, _Sample]]:
    camera = _id(event.get('camera'), 'Camera ID')
    sequence = _integer(event.get('sequence'), 'Frame sequence', 0)
    height = _integer(event.get('height'), 'Image height', 1)
    width = _integer(event.get('width'), 'Image width', 1)
    intrinsics = np.asarray(event.get('intrinsics'), dtype=float)
    pose = np.asarray(event.get('world_from_camera'), dtype=float)
    validate_calibration(intrinsics, pose)
    labels = event.get('labels')
    if not isinstance(labels, dict) or not labels:
        raise ValueError('Labels must map object IDs to named landmarks')
    reference = event.get('observation')
    if reference is not None:
        reference = _id(reference, 'Observation path')
    for object_id, landmarks in labels.items():
        _id(object_id, 'Object ID')
        if not isinstance(landmarks, dict) or not landmarks:
            raise ValueError(f'Object {object_id!r} needs at least one landmark')
        for name, pixel in landmarks.items():
            _id(name, 'Landmark name')
            if (not isinstance(pixel, (tuple, list)) or len(pixel) != 2
                    or any(type(value) not in (int, float) for value in pixel)
                    or not (0 <= pixel[0] < width and 0 <= pixel[1] < height)):
                raise ValueError(f'Invalid [x, y] pixel for {object_id!r}/{name!r}')
            ray = RayObservation((float(pixel[0]), float(pixel[1])), intrinsics, pose)
            yield object_id, name, _Sample(ray, camera, sequence, reference, revision)


def _replay(events: Iterable[dict]) -> dict[str, _ObjectTrack]:
    tracks: dict[str, _ObjectTrack] = {}
    for revision, event in enumerate(events, start=1):
        kind = event.get('kind')
        if kind == 'moved':
            object_id = _id(event.get('object_id'), 'Object ID')
            cutoff = _integer(event.get('after_sequence'), 'Last pre-move sequence', -1)
            track = tracks.setdefault(object_id, _ObjectTrack())
            latest = max((sample.sequence for samples in track.landmarks.values()
                          for sample in samples), default=-1)
            if cutoff < max(latest, track.after_sequence):
                raise ValueError(f'Movement cutoff predates known observations of {object_id!r}')
            track.after_sequence = cutoff
            track.epoch += 1
            track.landmarks.clear()
        elif kind == 'label':
            for object_id, name, sample in _labelled_samples(event, revision):
                track = tracks.setdefault(object_id, _ObjectTrack())
                if sample.sequence <= track.after_sequence:
                    raise ValueError(f'Capture predates movement of {object_id!r}; observe it again')
                track.landmarks.setdefault(name, []).append(sample)
        else:
            raise ValueError(f'Unknown scene memory event {kind!r} at revision {revision}')
    return tracks


def _estimate_landmark(samples: list[_Sample]) -> dict:
    retained: list[_Sample] = []
    # A later label can refer to an older saved image. Prefer the most recent
    # capture from each optical centre, independent of annotation order.
    for sample in sorted(samples, key=lambda item: item.sequence):
        centre = sample.ray.world_from_camera[:3, 3]
        retained = [prior for prior in retained if np.linalg.norm(
            prior.ray.world_from_camera[:3, 3] - centre) >= _VIEW_MERGE_DISTANCE_M]
        retained.append(sample)
        del retained[:-_MAX_VIEWS_PER_LANDMARK]
    estimate = triangulate([sample.ray for sample in retained])
    return {
        'estimate': None if estimate is None else {
            'position_m': estimate.position_m.tolist(),
            'reprojection_rmse_px': estimate.reprojection_rmse_px,
            'view_count': estimate.view_count,
        },
        'sample_count': len(retained),
        'last_seen_sequence': retained[-1].sequence,
        'contributing_frames': [
            {'observation': sample.observation, 'camera': sample.camera,
             'sequence': sample.sequence, 'pixel': list(sample.ray.pixel), 'label_revision': sample.revision}
            for sample in retained
        ],
    }


def _object_state(track: _ObjectTrack) -> dict:
    landmarks = {name: _estimate_landmark(samples) for name, samples in track.landmarks.items()}
    return {'epoch': track.epoch, 'landmarks': landmarks}


def snapshot(events: Iterable[dict]) -> dict:
    """Rebuild geometry and its source frames from recorded events alone."""
    return {object_id: _object_state(track) for object_id, track in _replay(events).items()}


class SceneMemory:
    """One rollout's multi-view landmarks, persisted in an explicit workspace directory."""

    def __init__(self, directory: str | Path):
        self.journal = Path(directory).resolve() / 'events.jsonl'

    def label(self, observation_path: str | Path, labels: dict, *, expected_sequence: int) -> None:
        """Record original-image pixels, checking the sequence returned by observe()."""
        _integer(expected_sequence, 'Expected frame sequence', 0)
        path = Path(observation_path).resolve()
        camera, frame = read_observation(path)
        sequence = frame['sequence']
        if sequence != expected_sequence:
            raise ValueError(f'Expected frame {expected_sequence}, found frame {sequence} in {path.name}. '
                             'Use the matching saved image and observation file.')
        if not {'intrinsics', 'world_from_camera'} <= frame.keys():
            raise ValueError('Use a saved camera observation with calibration')
        event = {key: frame.get(key) for key in ('height', 'width', 'intrinsics', 'world_from_camera')}
        event.update(kind='label', camera=camera, sequence=sequence, labels=labels,
                     observation=os.path.relpath(path, self.journal.parent))
        self._record(event)

    def get(self, object_id: str) -> dict | None:
        """Return an object's current landmarks, or None if it has no record."""
        track = _replay(read_events(self.journal)).get(object_id)
        return None if track is None else _object_state(track)

    def measure(self, object_id: str, start: str, end: str) -> float | None:
        """Return the distance in metres when both named landmarks can be estimated."""
        if start == end:
            raise ValueError('Distance measurement needs two different landmarks')
        obj = self.get(object_id)
        if obj is None:
            raise ValueError(f'Unknown object {object_id!r}')
        landmarks = obj['landmarks']
        first = landmarks.get(start, {}).get('estimate')
        second = landmarks.get(end, {}).get('estimate')
        if first is None or second is None:
            return None
        return float(np.linalg.norm(np.asarray(first['position_m']) - second['position_m']))

    def mark_moved(self, object_id: str, *, after_sequence: int) -> None:
        """Discard old landmarks and reject captures at or before the last pre-move frame."""
        self._record({'kind': 'moved', 'object_id': object_id, 'after_sequence': after_sequence})

    def _record(self, event: dict) -> None:
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        with self.journal.open('a+b') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            _replay([*_events(stream), event])  # Do not commit an event that cannot be replayed.
            line = json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n'
            stream.write(line.encode('utf-8'))
