"""Independent native RGB render products with RoboDojo's batch capture contract."""

from __future__ import annotations

from typing import Any

import numpy as np


class IndependentRgbCapture:
    """Keep room batching while avoiding the native tiled renderer and CUDA unpacker.

    Explicit depth/calibration capture remains owned by geometry.py. This manager
    supplies ordinary RGB observations and native video from the same products.
    """

    def __init__(self, camera_manager: Any, config: Any):
        self.camera_manager = camera_manager
        self.config = config
        self.sim: Any = None
        self.products: dict[tuple[int, int], Any] = {}
        self.annotators: dict[tuple[int, int], Any] = {}

    def initialize(self, sim: Any) -> None:
        self.sim = sim

    def reset(self) -> None:
        if self.products:
            return
        import omni.replicator.core as rep

        try:
            for slot, cameras in enumerate(self.camera_manager.cameras):
                for camera_id, camera in enumerate(cameras):
                    name = self.camera_manager.camera_names[slot][camera_id]
                    settings = self.config.annotator.get(name, self.config.annotator.get("common", {}))
                    if not settings.get("enabled", False):
                        continue
                    if not any(value.get("type") == "rgb" for key, value in settings.items()
                               if key != "enabled"):
                        continue
                    key = (slot, camera_id)
                    product = rep.create.render_product(
                        camera.prim_path, resolution=camera.get_resolution(),
                        name=f"uni_rgb_env{slot}_camera{camera_id}",
                    )
                    self.products[key] = product
                    annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu", do_array_copy=True)
                    self.annotators[key] = annotator
                    annotator.attach([product.path])
        except BaseException:
            self.destroy()
            raise

    def step(self, env_ids=None, cam_ids=None, annotator_types: set[str] | None = None) -> list[dict]:
        if annotator_types is not None and annotator_types - {"rgb"}:
            raise ValueError("Independent RGB capture does not expose depth; use explicit geometry capture")
        slots = list(range(self.camera_manager.num_envs)) if env_ids is None else list(env_ids)
        camera_ids = list(range(self.camera_manager.num_cams)) if cam_ids is None else list(cam_ids)
        if any(slot < 0 or slot >= self.camera_manager.num_envs for slot in slots):
            raise ValueError("Invalid native camera room index")
        if any(camera_id < 0 or camera_id >= self.camera_manager.num_cams for camera_id in camera_ids):
            raise ValueError("Invalid native camera index")
        if annotator_types == set():
            return [{} for _ in camera_ids]
        selected = [(slot, camera_id) for camera_id in camera_ids for slot in slots
                    if (slot, camera_id) in self.annotators]
        frames = {}
        for attempt in range(8):
            if attempt:
                self.sim.render()
            frames = {}
            for key in selected:
                value = self.annotators[key].get_data()
                if value is None or not np.asarray(value).size:
                    continue
                frame = np.asarray(value)
                slot, camera_id = key
                width, height = self.camera_manager.cameras[slot][camera_id].get_resolution()
                if frame.shape not in ((height, width, 3), (height, width, 4)) or frame.dtype != np.uint8:
                    raise RuntimeError(f"Invalid RGB buffer for room/camera {key}: {frame.shape}, {frame.dtype}")
                frames[key] = frame[..., :3].copy()
            if len(frames) == len(selected):
                break
        missing = set(selected) - frames.keys()
        if missing:
            raise RuntimeError(f"Independent RGB buffers not ready: {sorted(missing)}")
        result = []
        for camera_id in camera_ids:
            enabled = [(slot, camera_id) in self.annotators for slot in slots]
            if any(enabled) and not all(enabled):
                raise RuntimeError("Native camera capability differs between rooms")
            result.append({"rgb": [{"data": frames[(slot, camera_id)], "info": {}} for slot in slots]}
                          if slots and all(enabled) else {})
        return result

    def destroy(self) -> None:
        errors = []
        for key, annotator in self.annotators.items():
            try:
                annotator.detach([self.products[key].path])
            except Exception as error:
                errors.append(error)
        self.annotators.clear()
        for product in self.products.values():
            try:
                product.destroy()
            except Exception as error:
                errors.append(error)
        self.products.clear()
        if errors:
            raise RuntimeError("Failed to release independent RGB render products") from errors[0]


def install_independent_rgb_capture(env: Any, config: Any) -> None:
    """Replace capture before the first reset, without touching camera poses."""
    previous = env.capture_manager
    if previous.tiled_cameras:
        raise RuntimeError("RGB capture backend must be selected before the first native reset")
    capture = IndependentRgbCapture(env.camera_manager, config)
    capture.initialize(env)
    env.capture_manager = capture
    env.obs_manager.capture_manager = capture
