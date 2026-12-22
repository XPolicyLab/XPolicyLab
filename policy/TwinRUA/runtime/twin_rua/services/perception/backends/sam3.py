"""SAM3 model loading, text batching and cached interactive segmentation."""
from __future__ import annotations

import hashlib
import logging
import os
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from PIL import Image

from ..backend import InvalidQuery, SegmentationResult, SegmentInput
from ..codec import decode_image
from ..contracts import PointQuery, TextQuery

logger = logging.getLogger(__name__)
_SUPPORTED_SAM3_VERSION = "0.1.4"
_POINT_DECODE_CACHE_SIZE = 3
_LOADED_POINT_DECODE_CACHE_SIZE = 16
_DEFAULT_IMAGE_CACHE_SIZE = 8
_DEFAULT_GPU_IMAGE_CACHE_SIZE = 2
_HOT_IMAGE_CACHE_BYTES = 219 * 1024**2
# Leave ~486 MiB of the 7.6 GiB service budget for the CUDA context and libraries.
_CUDA_ALLOCATOR_BYTES = 7296 * 1024**2
_TEXT_MICROBATCH_SIZE = 4
_POINT_MICROBATCH_SIZE = 8
_POINT_DECODE_MAX_BYTES = 4 * 1024 * 1024
_POINT_DECODE_MAX_PIXELS = 1920 * 1080
_PNG_SIGNATURE = bytes((0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A))


@dataclass(frozen=True, slots=True)
class _PreparedRequest:
    slot: int
    source: SegmentInput
    image: Image.Image

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.image.height, self.image.width


def _relocate_tensors(value: Any, device: str, torch_module: Any) -> Any:
    if torch_module is None:
        return value
    tensor_type = getattr(torch_module, "Tensor", None)
    if tensor_type is not None and isinstance(value, tensor_type):
        if str(value.device).split(":", 1)[0] == device.split(":", 1)[0]:
            return value
        return value.to(device)
    if isinstance(value, dict):
        for k, v in list(value.items()):
            value[k] = _relocate_tensors(v, device, torch_module)
        return value
    if isinstance(value, list):
        for i, v in enumerate(value):
            value[i] = _relocate_tensors(v, device, torch_module)
        return value
    if isinstance(value, tuple):
        return tuple(_relocate_tensors(v, device, torch_module) for v in value)
    return value


def _resident_bytes(value: Any, torch_module: Any) -> int:
    """Count backing storage once per image, including non-contiguous views."""
    storages = {}

    def visit(item):
        if isinstance(item, torch_module.Tensor):
            if item.device.type == "cuda":
                storage = item.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(item, (dict, list, tuple)):
            for child in item.values() if isinstance(item, dict) else item:
                visit(child)

    visit(value)
    return sum(storages.values())


class Sam3Backend:
    """Batch text-prompt and same-image point-prompt inference with two-tier feature caching."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        *,
        device: str = "cuda",
        torch_module: Any | None = None,
        image_cache_size: int = _DEFAULT_IMAGE_CACHE_SIZE,
        gpu_image_cache_size: int | None = None,
        point_decode_cache_size: int | None = None,
    ) -> None:
        self._model = model
        self._processor = processor
        self._device = device
        self._torch = torch_module
        self._image_cache_size = max(1, int(image_cache_size))
        if gpu_image_cache_size is None:
            gpu_image_cache_size = int(os.environ.get(
                "TWIN_RUA_SAM3_GPU_IMAGE_CACHE_SIZE", _DEFAULT_GPU_IMAGE_CACHE_SIZE,
            ))
        self._gpu_image_cache_size = max(1, min(int(gpu_image_cache_size), self._image_cache_size))
        self._point_decode_cache_size = (
            _POINT_DECODE_CACHE_SIZE if point_decode_cache_size is None else point_decode_cache_size
        )
        # The worker owns one LRU across native batch sizes. Singles and points
        # share B=1 states. The most recent entries stay on GPU, the rest on CPU.
        self._images: OrderedDict[tuple[int, bytes], dict[str, Any]] = OrderedDict()
        self._point_decodes: OrderedDict[bytes, tuple[bytes, Image.Image]] = OrderedDict()
        self._batch_text = lru_cache(maxsize=64)(self._encode_batch_text)
        self._text = lru_cache(maxsize=64)(self._encode_text)

    @classmethod
    def load(
        cls,
        checkpoint: str,
    ) -> Sam3Backend:
        """Load the official SAM 3.0 model and interactive point head."""
        resolved = Path(checkpoint).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {resolved}")
        try:
            import torch
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
        except ImportError as exc:
            raise RuntimeError(
                "SAM3 dependencies are missing; prepare a separate service environment "
                "with PyTorch and sam3==0.1.4 (see README: Service environments)."
            ) from exc
        try:
            installed_version = version("sam3")
        except PackageNotFoundError as exc:
            raise RuntimeError("SAM3 package metadata is unavailable") from exc
        if installed_version != _SUPPORTED_SAM3_VERSION:
            raise RuntimeError(
                "SAM3 batching requires sam3=="
                f"{_SUPPORTED_SAM3_VERSION}, found {installed_version}"
            )

        if not torch.cuda.is_available():
            raise RuntimeError("SAM3 requires a CUDA-capable GPU")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.cuda.set_device(0)
        # The dedicated service shares a GPU with simulators. Count allocator
        # reservations as well as live tensors, and respect stricter host limits.
        total = torch.cuda.get_device_properties(0).total_memory
        fraction = min(torch.cuda.get_per_process_memory_fraction(), _CUDA_ALLOCATOR_BYTES / total)
        torch.cuda.set_per_process_memory_fraction(fraction)

        logger.info("loading SAM 3.0 checkpoint: %s", resolved)
        try:
            model = build_sam3_image_model(
                device="cuda",
                checkpoint_path=str(resolved),
                load_from_HF=False,
                enable_inst_interactivity=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"failed to load SAM 3.0 checkpoint: {resolved}"
            ) from exc
        processor = Sam3Processor(model, device="cuda", confidence_threshold=0.0)
        return cls(
            model,
            processor,
            device="cuda",
            torch_module=torch,
            point_decode_cache_size=_LOADED_POINT_DECODE_CACHE_SIZE,
        )

    name = "sam3"
    capabilities = ("text_segmentation", "point_segmentation")
    batching_capabilities: ClassVar[dict[str, bool]] = {"text_prompts": True, "point_prompts": True}

    def close(self) -> None:
        self._batch_text.cache_clear()
        self._images.clear()
        self._point_decodes.clear()
        self._text.cache_clear()

    @contextmanager
    def _inference_context(self):
        if self._torch is None:
            yield
            return
        precision = nullcontext()
        if self._device.startswith("cuda"):
            # SAM3 opens a persistent autocast context on its loading thread.
            # Direct inference there must not retain a second copy of all weights.
            precision = self._torch.autocast(
                "cuda", dtype=self._torch.bfloat16, cache_enabled=not self._torch.is_autocast_enabled(),
            )
        with self._torch.inference_mode(), precision:
            yield

    def _reserve_image_slot(self, key: tuple[int, bytes]) -> dict[str, Any] | None:
        """Make space before a forward pass or promotion, including on a CPU hit."""
        state = self._images.pop(key, None)
        if len(self._images) >= self._image_cache_size:
            self._images.popitem(last=False)
        if (self._torch is not None and self._device.startswith("cuda")
                and len(self._images) >= self._gpu_image_cache_size):
            # Only the oldest hot entry can cross the boundary on one access.
            oldest_hot = list(self._images.values())[-self._gpu_image_cache_size]
            _relocate_tensors(oldest_hot, "cpu", self._torch)
        if state is not None and self._device.startswith("cuda"):
            _relocate_tensors(state, self._device, self._torch)
        return state

    def _trim_resident_features(self) -> None:
        # Prepared point features can grow a state after the initial cache lookup.
        if self._torch is None or not self._device.startswith("cuda"):
            return
        remaining = _HOT_IMAGE_CACHE_BYTES
        for index, state in enumerate(reversed(self._images.values())):
            if index >= self._gpu_image_cache_size:
                break  # Older states were already spilled on acquisition.
            size = _resident_bytes(state, self._torch)
            if size > remaining:
                _relocate_tensors(state, "cpu", self._torch)
            else:
                remaining -= size

    def _acquire_image_state(self, digest: bytes, image: Image.Image) -> dict[str, Any]:
        key = (1, digest)
        state = self._reserve_image_slot(key)
        if state is None:
            with self._inference_context():
                state = self._processor.set_image(image)
        self._images[key] = state
        return state

    def process_batch(
        self,
        jobs: Sequence[SegmentInput],
    ) -> list[SegmentationResult | BaseException]:
        results: list[SegmentationResult | BaseException | None] = [None] * len(jobs)
        text_requests: list[_PreparedRequest] = []
        point_requests: list[_PreparedRequest] = []
        for slot, job in enumerate(jobs):
            try:
                if isinstance(job.query, TextQuery):
                    text_requests.append(_PreparedRequest(slot, job, decode_image(job.image_bytes)))
                else:
                    point_requests.append(_PreparedRequest(slot, job, self._decode_point_image(job.image_bytes)))
            except BaseException as exc:  # noqa: BLE001 - isolate bad images.
                results[slot] = exc

        for start in range(0, len(text_requests), _TEXT_MICROBATCH_SIZE):
            chunk = text_requests[start:start + _TEXT_MICROBATCH_SIZE]
            try:
                chunk_results = (
                    [self._infer_text(chunk[0])] if len(chunk) == 1 else self._infer_text_batch(chunk)
                )
            except BaseException as exc:  # noqa: BLE001 - fail only this text chunk.
                chunk_results = [exc] * len(chunk)
            for request, result in zip(chunk, chunk_results, strict=True):
                results[request.slot] = result

        if point_requests:
            self._infer_points_grouped(point_requests, results)

        self._trim_resident_features()
        return [
            result
            if result is not None
            else RuntimeError("SAM3 batch request produced no result")
            for result in results
        ]

    def _decode_point_image(self, data: bytes) -> Image.Image:
        if len(data) > _POINT_DECODE_MAX_BYTES or not data.startswith(_PNG_SIGNATURE):
            return decode_image(data)

        limit = self._point_decode_cache_size
        key = hashlib.sha256(data).digest()
        cached = self._point_decodes.get(key)
        if cached is not None and cached[0] == data:
            self._point_decodes.move_to_end(key)
            return cached[1].copy()

        image = decode_image(data)
        if image.width * image.height <= _POINT_DECODE_MAX_PIXELS and limit > 0:
            # Give every request its own image, even if a processor edits it.
            self._point_decodes[key] = (data, image.copy())
            self._point_decodes.move_to_end(key)
            while len(self._point_decodes) > limit:
                self._point_decodes.popitem(last=False)
        return image

    def _infer_text_batch(
        self,
        requests: Sequence[_PreparedRequest],
    ) -> list[SegmentationResult | BaseException]:
        if self._torch is None:
            raise RuntimeError("SAM3 text batching requires torch")
        torch = self._torch
        backbone_out = self._batch_visual_features(requests)
        with self._inference_context():
            captions = tuple(r.source.query.text for r in requests)
            backbone_out.update(self._batch_text(captions))
        # Release the text encoder's autocast weights before running the mask head.
        with self._inference_context():
            batch_ids = torch.arange(
                len(requests), device=self._device, dtype=torch.long
            )
            find_input = replace(
                self._processor.find_stage,
                img_ids=batch_ids,
                text_ids=batch_ids,
            )
            outputs = self._model.forward_grounding(
                backbone_out=backbone_out,
                find_input=find_input,
                geometric_prompt=self._model._get_dummy_prompt(
                    num_prompts=len(requests)
                ),
                find_target=None,
            )
        return self._collect_text_results(outputs, requests)

    def _batch_visual_features(self, requests: Sequence[_PreparedRequest]) -> dict[str, Any]:
        # BF16 backbone outputs depend on native batch size. A partial miss
        # must run the original batch to preserve its numerical precision.
        torch = self._torch
        fields = ("backbone_fpn", "vision_pos_enc")
        keys = [(len(requests), hashlib.sha256(r.source.image_bytes).digest()) for r in requests]
        with self._inference_context():
            if any(key not in self._images for key in keys):
                encoded = self._processor.set_image_batch([r.image for r in requests])["backbone_out"]
                for index, key in enumerate(keys):
                    state = self._reserve_image_slot(key)
                    if state is None:
                        # Never retain a view into the entire native batch.
                        state = {field: [level[index:index + 1].clone() for level in encoded[field]]
                                 for field in fields}
                    self._images[key] = state
                return {field: encoded[field] for field in fields}

            features = []
            for key in keys:
                state = self._reserve_image_slot(key)
                assert state is not None
                self._images[key] = state
                # Later promotions can spill this state in place before cat.
                features.append({field: tuple(state[field]) for field in fields})
            return {
                field: [torch.cat(level, dim=0) for level in zip(*(f[field] for f in features), strict=True)]
                for field in fields
            }

    def _encode_batch_text(self, captions: tuple[str, ...]) -> dict[str, Any]:
        return self._model.backbone.forward_text(list(captions), device=self._device)

    def _infer_text(
        self,
        request: _PreparedRequest,
    ) -> SegmentationResult:
        job = request.source
        assert isinstance(job.query, TextQuery)
        state = self._new_prompt_state(request)
        with self._inference_context():
            if self._torch is None:
                output = self._processor.set_text_prompt(prompt=job.query.text, state=state)
            else:
                state["backbone_out"].update(self._text(job.query.text))
                # The processor resizes every candidate to full resolution.
                # Select first and resize only the winner in the native dtype.
                outputs = self._model.forward_grounding(
                    backbone_out=state["backbone_out"], find_input=self._processor.find_stage,
                    geometric_prompt=self._model._get_dummy_prompt(), find_target=None,
                )
                h, w = request.image_shape
                boxes = outputs["pred_boxes_xyxy"][0]
                scores = outputs["pred_logits"].sigmoid() * outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
                return self._select_result(
                    masks=outputs["pred_masks"][0], scores=scores[0],
                    boxes=boxes * boxes.new_tensor([w, h, w, h]), min_score=job.min_score,
                    image_shape=request.image_shape, text_mode="single",
                )
        return self._select_result(
            masks=output.get("masks"),
            scores=output.get("scores"),
            boxes=output.get("boxes"),
            min_score=job.min_score,
            image_shape=request.image_shape,
        )

    def _can_batch_points_on_predictor(self, state: dict[str, Any], predictor: Any) -> bool:
        if self._torch is None or predictor is None:
            return False
        if not (hasattr(predictor, "_prep_prompts") and hasattr(predictor, "_predict") and hasattr(predictor, "model")):
            return False
        backbone_out = state.get("backbone_out")
        return isinstance(backbone_out, dict) and isinstance(backbone_out.get("sam2_backbone_out"), dict)

    def _prepared_inst_features(self, state: dict[str, Any], predictor: Any) -> dict[str, Any]:
        inst_feats = state.get("_inst_features")
        if inst_feats is not None:
            return inst_feats
        sam2_backbone_out = state["backbone_out"]["sam2_backbone_out"]
        with self._inference_context():
            _, vision_feats, _, _ = predictor.model._prepare_backbone_features(sam2_backbone_out)
            vision_feats = list(vision_feats)
            vision_feats[-1] = vision_feats[-1] + predictor.model.no_mem_embed
            feats = [
                feat.permute(1, 2, 0).view(1, -1, *feat_size).contiguous()
                for feat, feat_size in zip(vision_feats[::-1], predictor._bb_feat_sizes[::-1])
            ][::-1]
        inst_feats = {"image_embed": feats[-1], "high_res_feats": feats[:-1]}
        state["_inst_features"] = inst_feats
        return inst_feats

    def _infer_points_grouped(
        self,
        point_requests: Sequence[_PreparedRequest],
        results: list[SegmentationResult | BaseException | None],
    ) -> None:
        groups: OrderedDict[bytes, list[_PreparedRequest]] = OrderedDict()
        for request in point_requests:
            job = request.source
            assert isinstance(job.query, PointQuery)
            row, col = job.query.point
            height, width = request.image_shape
            if row < 0 or col < 0 or row >= height or col >= width:
                results[request.slot] = InvalidQuery(
                    f"point [row, col] {job.query.point} is outside image shape "
                    f"[{height}, {width}]"
                )
                continue
            digest = hashlib.sha256(job.image_bytes).digest()
            groups.setdefault(digest, []).append(request)

        predictor = getattr(self._model, "inst_interactive_predictor", None)
        for digest, group in groups.items():
            if predictor is None:
                err = RuntimeError("SAM3 instance interactivity is not enabled")
                for req in group:
                    results[req.slot] = err
                continue
            try:
                base_state = self._acquire_image_state(digest, group[0].image)
            except BaseException as exc:  # noqa: BLE001
                for req in group:
                    results[req.slot] = exc
                continue

            if self._can_batch_points_on_predictor(base_state, predictor):
                try:
                    self._infer_point_group_gpu(base_state, predictor, group, results)
                    continue
                except BaseException as exc:  # noqa: BLE001
                    for req in group:
                        if results[req.slot] is None:
                            results[req.slot] = exc
                    continue

            for req in group:
                try:
                    prompt_state = {**base_state, "backbone_out": base_state["backbone_out"].copy()}
                    results[req.slot] = self._infer_point_with_state(req, prompt_state, predictor)
                except BaseException as exc:  # noqa: BLE001 - isolate bad points.
                    results[req.slot] = exc

    def _infer_point_group_gpu(
        self,
        state: dict[str, Any],
        predictor: Any,
        group: Sequence[_PreparedRequest],
        results: list[SegmentationResult | BaseException | None],
    ) -> None:
        assert self._torch is not None
        inst_feats = self._prepared_inst_features(state, predictor)
        orig_h, orig_w = int(state["original_height"]), int(state["original_width"])
        try:
            predictor._features = inst_feats
            predictor._is_image_set = True
            predictor._is_batch = False
            predictor._orig_hw = [(orig_h, orig_w)]
            for start in range(0, len(group), _POINT_MICROBATCH_SIZE):
                chunk = group[start:start + _POINT_MICROBATCH_SIZE]
                point_coords = np.asarray(
                    [[[req.source.query.point[1], req.source.query.point[0]]] for req in chunk],
                    dtype=np.float32,
                )
                point_labels = np.ones((len(chunk), 1), dtype=np.int64)
                with self._inference_context():
                    mask_input, unnorm_coords, labels, unnorm_box = predictor._prep_prompts(
                        point_coords, point_labels, None, None, True
                    )
                    masks_gpu, scores_gpu, _ = predictor._predict(
                        unnorm_coords,
                        labels,
                        unnorm_box,
                        mask_input,
                        multimask_output=True,
                        return_logits=False,
                    )
                scores_batch = self._as_numpy(scores_gpu)
                if scores_batch.ndim == 1:
                    scores_batch = scores_batch[None, :]
                if masks_gpu.ndim == 3:
                    masks_gpu = masks_gpu.unsqueeze(0)
                for index, req in enumerate(chunk):
                    try:
                        results[req.slot] = self._select_result(
                            masks=masks_gpu[index], scores=scores_batch[index], boxes=None,
                            min_score=req.source.min_score, image_shape=req.image_shape,
                        )
                    except BaseException as exc:  # noqa: BLE001
                        results[req.slot] = exc
        finally:
            predictor._features = None
            predictor._is_image_set = False
            if hasattr(predictor, "_orig_hw"):
                predictor._orig_hw = None
            if hasattr(predictor, "_is_batch"):
                predictor._is_batch = False

    def _infer_point_with_state(
        self,
        request: _PreparedRequest,
        state: dict[str, Any],
        predictor: Any,
    ) -> SegmentationResult:
        job = request.source
        row, col = job.query.point
        point_coords = np.asarray([[col, row]], dtype=np.float32)
        point_labels = np.asarray([1], dtype=np.int64)
        try:
            with self._inference_context():
                masks, scores, _ = self._model.predict_inst(
                    state, point_coords=point_coords, point_labels=point_labels,
                    multimask_output=True,
                )
        finally:
            # 0.1.4 only releases these transient fields on successful inference.
            predictor._features = None
            predictor._is_image_set = False
        return self._select_result(
            masks=masks, scores=scores, boxes=None, min_score=job.min_score,
            image_shape=request.image_shape,
        )

    def _new_prompt_state(
        self,
        request: _PreparedRequest,
    ) -> dict[str, Any]:
        digest = hashlib.sha256(request.source.image_bytes).digest()
        state = self._acquire_image_state(digest, request.image)
        # Prompt decoding mutates these two dictionaries. Image tensors are read-only.
        return {**state, "backbone_out": state["backbone_out"].copy()}

    def _encode_text(self, caption: str) -> dict[str, Any]:
        return self._model.backbone.forward_text([caption], device=self._device)

    def _collect_text_results(
        self,
        outputs: dict[str, Any],
        requests: Sequence[_PreparedRequest],
    ) -> list[SegmentationResult | BaseException]:
        boxes = outputs["pred_boxes"]
        masks = outputs["pred_masks"]
        probabilities = outputs["pred_logits"].sigmoid()
        presence = outputs["presence_logit_dec"].sigmoid().unsqueeze(1)
        scores = (probabilities * presence).squeeze(-1)
        if any(value.shape[0] != len(requests) for value in (scores, masks, boxes)):
            raise RuntimeError(
                "SAM3 returned an unexpected text batch shape: "
                f"scores={tuple(scores.shape)}, batch={len(requests)}"
            )
        results: list[SegmentationResult | BaseException] = []
        for index, request in enumerate(requests):
            try:
                results.append(self._select_result(
                    masks=masks[index], scores=scores[index], boxes=boxes[index],
                    min_score=request.source.min_score, image_shape=request.image_shape,
                    text_mode="batch",
                ))
            except Exception as exc:
                # A malformed candidate belongs to its request, not its neighbors.
                results.append(exc)
        return results

    @staticmethod
    def _scale_box(
        box: Any,
        *,
        height: int,
        width: int,
    ) -> tuple[float, float, float, float]:
        cx, cy, box_width, box_height = box
        return (
            (cx - box_width / 2) * width,
            (cy - box_height / 2) * height,
            (cx + box_width / 2) * width,
            (cy + box_height / 2) * height,
        )

    @staticmethod
    def _as_numpy(value: Any) -> np.ndarray:
        return value if isinstance(value, np.ndarray) else value.detach().float().cpu().numpy()

    def _select_result(
        self, *, masks: Any, scores: Any, boxes: Any, min_score: float,
        image_shape: tuple[int, int], text_mode: Literal["single", "batch"] | None = None,
    ) -> SegmentationResult:
        if masks is None or scores is None:
            raise RuntimeError("SAM3 omitted candidate masks or scores")
        scores_arr = self._as_numpy(scores).reshape(-1)
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.ndim == 2:
            masks = masks[None]
        if masks.ndim != 3 or masks.shape[0] != scores_arr.size:
            raise RuntimeError(
                f"unexpected SAM3 candidate shapes: "
                f"masks={tuple(masks.shape)}, scores={scores_arr.shape}"
            )
        if boxes is not None and tuple(boxes.shape) != (scores_arr.size, 4):
            raise RuntimeError(f"unexpected SAM3 box shape: {tuple(boxes.shape)}")
        if not np.isfinite(scores_arr).all() or np.any((scores_arr < 0) | (scores_arr > 1)):
            raise RuntimeError("SAM3 candidate scores must be finite probabilities")
        # The pinned processor removes zero-score text candidates before selection.
        if scores_arr.size == 0 or (text_mode and not np.any(scores_arr > 0)):
            return SegmentationResult(status="no_match", reason="SAM3 returned no candidate")

        # All native paths use the same stable top -> threshold -> empty-mask policy.
        index = int(np.argmax(scores_arr))
        score = float(scores_arr[index])
        box = None
        if boxes is not None:
            box = tuple(float(value) for value in self._as_numpy(boxes[index]))
            if text_mode == "batch":
                box = self._scale_box(box, height=image_shape[0], width=image_shape[1])
        if score < min_score:
            return SegmentationResult(
                status="below_threshold", score=score, box_xyxy=box,
                reason=f"top score {score:.3f} is below min_score {min_score:.3f}",
            )
        # Copy only the selected mask to CPU, including the native batched text path.
        selected = masks[index]
        if text_mode:
            assert self._torch is not None
            if text_mode == "batch":
                selected = selected.float()
            selected = self._torch.nn.functional.interpolate(
                selected[None, None], image_shape,
                mode="bilinear", align_corners=False,
            )[0, 0]
            if not self._torch.isfinite(selected).all().item():
                raise RuntimeError("SAM3 mask logits must be finite")
            selected = selected.sigmoid()
        # The point predictor returns boolean masks. Keep the transfer byte-sized.
        if (self._torch is not None and not isinstance(selected, np.ndarray)
                and selected.dtype == self._torch.bool):
            mask_values = selected.detach().cpu().numpy()
        else:
            mask_values = self._as_numpy(selected)
        if mask_values.shape != image_shape or not np.isfinite(mask_values).all():
            raise RuntimeError("SAM3 mask must be finite and match the source image shape")
        mask = mask_values > (0.5 if text_mode else 0)
        if not mask.any():
            return SegmentationResult(
                status="empty_mask", score=score, box_xyxy=box,
                reason="SAM3 returned an empty mask",
            )
        return SegmentationResult(
            status="matched", score=score, box_xyxy=box, mask=mask,
        )
