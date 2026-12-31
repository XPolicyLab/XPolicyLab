"""Measure prompted foreground without replacing the explicit camera sample."""
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from disproof_rua.types import CameraFrame, Object, OperationStopped
from disproof_rua.utils import write_json
from ..actions import CameraCapture, ImageSegmentation, SurfaceReconstruction
from .. import library as lib
from .measurement import validate_prompt


def save_foreground(directory: Path, frame: CameraFrame, mask: np.ndarray) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(directory / 'mask.png')
    overlay = frame.rgb.copy()
    overlay[mask] = (.5 * overlay[mask] + np.array([0., 127.5, 0.])).astype(np.uint8)
    Image.fromarray(overlay).save(directory / 'foreground.png')


class PromptedSegmentation:
    required_actions = (CameraCapture, ImageSegmentation)

    def segment_mask(self: Any, bbox: tuple[float, float, float, float], *,
                     save_path: str | None = None,
                     seed: tuple[float, float] | None = None) -> dict:
        """Ask SAM for a 2D mask in the observed RGB image, without computing geometry."""
        if self.status != 'observed' or self.frame is None:
            raise OperationStopped('unknown', 'Observe this camera before segmenting a part')
        frame = self.frame
        validate_prompt(bbox, seed)
        prediction = self.actions.segment_mask(frame, bbox, seed)
        if prediction.get('rgb_sha256') != hashlib.sha256(frame.rgb.tobytes()).hexdigest():
            raise ValueError('Segmentation belongs to a different image sample')
        mask = prediction.get('mask')
        if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
                or mask.shape != frame.rgb.shape[:2] or not mask.any()):
            raise OperationStopped('unknown', 'Segmentation did not find a foreground in this image')
        if save_path is not None:
            save_foreground(Path(save_path), frame, mask)
        return {**prediction, 'sequence': frame.sequence}

    def segment_region(self: Any, bbox: tuple[float, float, float, float], *,
                       save_path: str, seed: tuple[float, float] | None = None) -> Object:
        """Segment a visible part and return its 3D Object if sufficient geometry is available.

        Box/point use 0..1000 image coordinates. Saves mask and measured geometry
        for inspection. Does not recapture, change IDs, identify the target or
        infer hidden surfaces. Pass the Object directly to shared robot Skills.
        """
        prediction = self.segment_mask(bbox, seed=seed)
        frame = self.frame
        mask = prediction['mask']
        geometry = None
        if frame.depth is not None:
            region = lib.measure_mask(frame, mask, seed)
        elif isinstance(self.actions, SurfaceReconstruction):
            geometry = self.actions.reconstruct_surface(frame, mask, seed=seed)
            region = lib.visible_region(geometry['points'], frame.sequence)
        else:
            raise OperationStopped('unknown', 'Segmentation found a 2D mask but no calibrated geometry is available')
        yy, xx = np.nonzero(mask)
        height, width = mask.shape
        measured_box = (float(xx.min() / width * 1000), float(yy.min() / height * 1000),
                        float((xx.max() + 1) / width * 1000), float((yy.max() + 1) / height * 1000))
        target = Object(measurement=region, camera_id=self.id, bbox=measured_box)
        directory = Path(save_path)
        save_foreground(directory, frame, mask)
        if geometry is None:
            assert frame.depth is not None
            arrays = {'depth': frame.depth}
        else:
            arrays = {'points': geometry['points'], 'background': geometry['background']}
        np.savez_compressed(directory / 'sample.npz', rgb=frame.rgb,
                            intrinsics=frame.intrinsics, world_from_camera=frame.world_from_camera,
                            mask=mask, sequence=frame.sequence, **arrays)
        write_json(directory / 'measurement.json', {
            'object': target, 'prompt': {'bbox': bbox, 'seed': seed},
            'rgb_sha256': prediction['rgb_sha256'],
            'prediction': {key: value for key, value in prediction.items() if key != 'mask'},
            'geometry': None if geometry is None else {key: value for key, value in geometry.items()
                                                       if key not in ('points', 'background')},
        })
        return target
