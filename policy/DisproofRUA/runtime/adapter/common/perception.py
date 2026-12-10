"""Bind optional image services to public calibrated observations."""
from collections.abc import Callable, Mapping
from dataclasses import replace
import hashlib

import httpx
import numpy as np

from disproof_rua.camera import Camera
from disproof_rua.camera.actions import CameraCapture, ImageSegmentation, SurfaceReconstruction
from disproof_rua.camera.reconstruction import select_surface, validated_surfaces
from disproof_rua.camera.skills.measurement import ReconstructedRegion
from disproof_rua.camera.skills.segmentation import PromptedSegmentation
from disproof_rua.client import decode, device_capabilities, encode
from disproof_rua.types import AdapterSetup, CameraFrame, OperationStopped, action_interfaces


def image_request(endpoint: str, arguments: dict) -> dict:
    """Run a read-only vision operation without advancing the episode."""
    try:
        reply = httpx.post(endpoint, json=encode(arguments), timeout=50, trust_env=False)
        data = decode(reply.json())
        if not isinstance(data, dict):
            raise ValueError('Image service response must be a JSON object')
        if reply.is_error or 'error' in data:
            raise ValueError(str(data.get('error', reply.status_code)))
        value = data['value']
        if not isinstance(value, dict):
            raise ValueError('Image service result must be a JSON object')
        return value
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise OperationStopped('unknown', f'Image service unavailable: {exc}') from exc


class SegmentingCameraActions(CameraCapture, ImageSegmentation):
    def __init__(self, capture: CameraCapture, endpoint: str):
        self.capture_actions = capture
        self.endpoint = endpoint.rstrip('/')

    def capture(self, *, camera: str) -> CameraFrame:
        return self.capture_actions.capture(camera=camera)

    def segment_mask(self, frame: CameraFrame, bbox: tuple[float, float, float, float],
                     seed: tuple[float, float] | None = None) -> dict:
        return image_request(self.endpoint + '/segment', {'rgb': frame.rgb, 'bbox': bbox, 'seed': seed})


class RGBReconstruction:
    """Cache one reconstruction for the current synchronized frame bundle."""
    def __init__(self, endpoint: str, capture_views: Callable[[], Mapping[str, CameraFrame]]):
        self.endpoint = endpoint.rstrip('/') + '/reconstruct'
        self.capture_views = capture_views
        self._views: Mapping[str, CameraFrame] | None = None
        self._surfaces = {}
        self._source: dict = {}

    def surfaces(self, views: Mapping[str, CameraFrame]) -> tuple[dict, dict]:
        if views is self._views:
            return self._surfaces, self._source
        if len(views) < 2 or any(view.depth is not None for view in views.values()):
            raise OperationStopped('unknown', 'RGB estimation needs a calibrated RGB-only multi-camera observation')
        frames = list(views.values())
        response = image_request(self.endpoint, {'views': [
            {'rgb': view.rgb, 'intrinsics': view.intrinsics, 'world_from_camera': view.world_from_camera}
            for view in frames]})
        try:
            surfaces = validated_surfaces(frames, response['estimates'])
        except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as exc:
            raise OperationStopped('unknown', f'Invalid RGB geometry: {exc}') from exc
        self._surfaces = dict(zip(views, surfaces))
        self._views = views
        self._source = {'source': 'calibrated_rgb_multiview', 'model': response.get('model'),
                        'view_count': len(views), 'views': list(views),
                        'view_sha256': {name: hashlib.sha256(camera.rgb.tobytes()
                                            + camera.intrinsics.tobytes()
                                            + camera.world_from_camera.tobytes()).hexdigest()
                                        for name, camera in views.items()}}
        return self._surfaces, self._source


class ReconstructingCameraActions(SegmentingCameraActions, SurfaceReconstruction):
    def __init__(self, capture: CameraCapture, endpoint: str, reconstruction: RGBReconstruction):
        super().__init__(capture, endpoint)
        self.reconstruction = reconstruction
        self._captured_views: Mapping[str, CameraFrame] | None = None
        self._camera: str | None = None

    def capture(self, *, camera: str) -> CameraFrame:
        views = self.reconstruction.capture_views()
        self._captured_views = views
        self._camera = camera
        return views[camera]

    def reconstruct_surface(self, frame: CameraFrame, mask: np.ndarray, *,
                            seed: tuple[float, float] | None = None) -> dict:
        views = self.reconstruction.capture_views()
        if views is not self._captured_views or self._camera is None:
            raise OperationStopped('unknown', 'Camera snapshot has changed; observe this view again before reconstruction')
        anchor = views[self._camera]
        if (frame.depth is not None or not np.array_equal(anchor.rgb, frame.rgb)
                or not np.array_equal(anchor.intrinsics, frame.intrinsics)
                or not np.array_equal(anchor.world_from_camera, frame.world_from_camera)):
            raise OperationStopped('unknown', 'Reconstruction input does not match the captured calibrated view')
        surfaces, source = self.reconstruction.surfaces(views)
        try:
            points, background, coverage = select_surface(frame, surfaces[self._camera], mask, seed=seed)
        except ValueError as exc:
            raise OperationStopped('unknown', str(exc)) from exc
        return {**source, 'points': points, 'background': background, 'coverage': coverage,
                'sequence': frame.sequence, 'camera': self._camera,
                'rgb_sha256': hashlib.sha256(frame.rgb.tobytes()).hexdigest()}


def with_segmentation(setup: AdapterSetup, endpoint: str | None, *, reconstruction_endpoint: str | None = None,
                      capture_views: Callable[[], Mapping[str, CameraFrame]] | None = None) -> AdapterSetup:
    """Expose image capabilities only when their services are configured."""
    reconstruction = None
    if reconstruction_endpoint is not None:
        if endpoint is None or capture_views is None:
            raise ValueError('RGB reconstruction needs segmentation and synchronized capture')
        reconstruction = RGBReconstruction(reconstruction_endpoint, capture_views)
    if endpoint is None:
        return setup
    cameras = {}
    for name, spec in setup.cameras.items():
        skills = device_capabilities(spec.device_type)
        if reconstruction:
            skills = (ReconstructedRegion, *(skill for skill in skills if not issubclass(ReconstructedRegion, skill)))
            actions = ReconstructingCameraActions(spec.actions, endpoint, reconstruction)
        else:
            actions = SegmentingCameraActions(spec.actions, endpoint)
        camera = type('Segmented' + spec.device_type.__name__,
                      (PromptedSegmentation, *skills, Camera),
                      {'required_actions': action_interfaces(spec.device_type)})
        cameras[name] = replace(spec, device_type=camera, actions=actions)
    return replace(setup, cameras=cameras)
