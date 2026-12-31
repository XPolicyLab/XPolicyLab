"""Encode historical images and pool their tokens for the planner."""

from __future__ import annotations

import inspect
import time
from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache
from types import MethodType
from typing import Any

import torch
import torch.nn.functional as F
import transformers
from packaging.version import Version

from ...processing.history import VisualMemoryConfig, validate_memory

if Version(transformers.__version__) >= Version("5.14.0"):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        ALL_ATTENTION_FUNCTIONS,
        apply_rotary_pos_emb_vision,
        eager_attention_forward,
    )

FEATURES_KEY = "_visual_memory_features"


@lru_cache(maxsize=32)
def _vision_grid_metadata(shape, side, merge, dtype):
    """Immutable CPU geometry, independent of pixels and learned embeddings."""
    from transformers.vision_utils import get_vision_bilinear_indices_and_weights, get_vision_position_ids

    # An inference request may populate this cache before a training forward.
    with torch.inference_mode(False):
        grid = torch.tensor([shape], dtype=torch.int64)
        indices, weights = get_vision_bilinear_indices_and_weights(grid, side, merge)
        return indices, weights, get_vision_position_ids(grid, merge)


def _vision_metadata(backbone: torch.nn.Module, grid: torch.Tensor, modality: str) -> dict[str, torch.Tensor]:
    from transformers.vision_utils import get_vision_cu_seqlens

    visual = backbone.visual
    parts = [
        _vision_grid_metadata(
            tuple(shape), visual.num_grid_per_side, visual.spatial_merge_size, torch.get_default_dtype()
        )
        for shape in grid.tolist()
    ]
    return {
        f"{modality}_bilinear_indices": torch.cat([part[0] for part in parts], dim=1),
        f"{modality}_bilinear_weights": torch.cat([part[1] for part in parts], dim=1),
        f"{modality}_position_ids": torch.cat([part[2] for part in parts]),
        f"{modality}_cu_seqlens": get_vision_cu_seqlens(grid),
    }


def _move_qwen_tensors(
    values: dict[str, Any], device: torch.device | str, cpu_grids: set[str]
) -> dict[str, Any]:
    device = torch.device(device)
    for key, value in values.items():
        if not torch.is_tensor(value) or key in cpu_grids:
            continue
        if value.device.type == "cpu" and device.type == "cuda" and not value.is_pinned():
            value = value.pin_memory()
        values[key] = value.to(device, non_blocking=True)
    return values


def move_qwen_image_inputs(
    backbone: torch.nn.Module,
    pixels: torch.Tensor,
    grid: torch.Tensor,
    device: torch.device | str,
    *,
    staging_capacity_numel: int | None = None,
) -> dict[str, Any]:
    """Prepare a MEM vision chunk using its real (not pooled MRoPE) grid.

    Qwen3.5 accepts the same image-prefixed metadata at get_image_features
    as at forward. Other backbones retain their native device-side preparation.
    No feature is detached and chunk boundaries/precision remain unchanged.
    """

    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    values = {
        "pixel_values": _stage_image_pixels(
            backbone, pixels, device, capacity_numel=staging_capacity_numel
        ),
        "image_grid_thw": grid,
    }
    cpu_grids = set()
    if type(backbone).__name__ == "Qwen3_5Model" and grid.device.type == "cpu":
        # A bounded device cache avoids repeating CPU geometry, pinning and
        # transfers for common chunk layouts. Eviction cannot invalidate tensors
        # still retained by checkpoint backward. Never cache pixels/features.
        visual = backbone.visual
        namespace = (
            torch.device(device),
            torch.get_default_dtype(),
            visual.num_grid_per_side,
            visual.spatial_merge_size,
            # Geometry transfers on the prepared copy stream must not wait
            # for unrelated compute (e.g. VAE) just to reuse an older cache.
            # Only reuse metadata allocated on this same stream.
            torch.cuda.current_stream(device).cuda_stream if device.type == "cuda" else None,
        )
        if getattr(backbone, "_memory_metadata_namespace", None) != namespace:
            backbone._memory_metadata_namespace = namespace
            backbone._memory_metadata_cache = OrderedDict()
        cache = backbone._memory_metadata_cache
        key = tuple(tuple(shape) for shape in grid.tolist())
        metadata = cache.get(key)
        if metadata is None:
            with torch.inference_mode(False):
                metadata = _move_qwen_tensors(_vision_metadata(backbone, grid, "image"), device, set())
            size = sum(value.numel() * value.element_size() for value in metadata.values())
            # Bound both entry count and retained bytes for larger image grids.
            if size <= 16 * 1024**2:
                while cache and (
                    len(cache) >= 16
                    or size
                    + sum(v.numel() * v.element_size() for entry in cache.values() for v in entry.values())
                    > 16 * 1024**2
                ):
                    cache.popitem(last=False)
                cache[key] = metadata
        else:
            cache.move_to_end(key)
        values.update(metadata)
        cpu_grids.add("image_grid_thw")
        if getattr(backbone.visual, "_memory_cpu_length_enabled", False):
            # Native vision attention consumes one sequence per temporal slice.
            # Keep this an immutable per-call int so checkpoint recomputation
            # cannot accidentally use the length of a later vision chunk.
            values["memory_max_seqlen"] = int((grid[:, 1] * grid[:, 2]).max())
    return _move_qwen_tensors(values, device, cpu_grids)


def _stage_image_pixels(backbone, pixels, device, *, capacity_numel: int | None = None):
    """Reuse two pinned CPU chunks; GPU inputs remain owned by each forward."""
    parts = tuple(pixels) if isinstance(pixels, (tuple, list)) else (pixels,)
    if not parts:
        raise ValueError("A vision chunk must contain pixels")
    if len(parts) == 1:
        pixels = parts[0]
        if pixels.device.type != "cpu" or device.type != "cuda" or pixels.requires_grad or pixels.is_pinned():
            return pixels
    if device.type != "cuda":
        return torch.cat(parts)
    if any(part.device.type != "cpu" or part.requires_grad for part in parts):
        raise ValueError("Segmented image staging requires CPU pixels without gradients")
    if any(part.shape[1:] != parts[0].shape[1:] or part.dtype != parts[0].dtype for part in parts):
        raise ValueError("Segmented image staging requires matching patch shape and dtype")
    size = sum(part.numel() for part in parts)
    shape = (sum(len(part) for part in parts), *parts[0].shape[1:])
    dtype = parts[0].dtype
    slots = getattr(backbone, "_memory_pixel_staging", None)
    if slots is None:
        slots = backbone._memory_pixel_staging = [None, None]
        backbone._memory_pixel_staging_index = 0
    index = backbone._memory_pixel_staging_index
    previous = slots[index]
    if previous is not None and not previous[1].query():
        previous[1].synchronize()  # Never overwrite an in-flight H2D source.
    if previous is None or previous[0].numel() < size or previous[0].dtype != dtype or previous[2] != device:
        # Reserve a full configured chunk even when this slot first receives
        # only a tail. Round to 16-MiB capacity buckets, never shrink live slots.
        # Storage remains bounded by two chunk buffers, not the queued batches.
        capacity = max(size, capacity_numel or size)
        quantum = 16 * 1024**2 // parts[0].element_size()
        capacity = ((capacity + quantum - 1) // quantum) * quantum
        with torch.inference_mode(False):
            buffer = torch.empty(capacity, dtype=dtype, pin_memory=True)
        previous = (buffer, torch.cuda.Event(), device)
        slots[index] = previous
    staging = previous[0][:size].view(shape)
    cursor = 0
    for part in parts:
        staging[cursor : cursor + len(part)].copy_(part)
        cursor += len(part)
    result = staging.to(device, non_blocking=True)
    previous[1].record(torch.cuda.current_stream(device))
    backbone._memory_pixel_staging_index = 1 - index
    return result


def _memory_vision_attention_forward(
    self, hidden_states, cu_seqlens, position_embeddings=None, *, memory_max_seqlen=None, **kwargs
):
    """Qwen3.5 native FA2 math with a CPU-precomputed sequence length.

    Adapted from Transformers' Qwen3_5VisionAttention.forward (Apache-2.0).
    Only MEM calls supply the length; ordinary calls retain native behavior.
    The override remains installed for non-reentrant checkpoint recomputation.
    """
    if memory_max_seqlen is None or self.config._attn_implementation != "flash_attention_2":
        return self._memory_native_forward(
            hidden_states, cu_seqlens, position_embeddings=position_embeddings, **kwargs
        )
    if not isinstance(memory_max_seqlen, int) or memory_max_seqlen <= 0:
        raise ValueError("MEM vision max sequence length must be a positive CPU integer")

    seq_length = hidden_states.shape[0]
    query, key, value = (
        self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    )
    cos, sin = position_embeddings
    query, key = apply_rotary_pos_emb_vision(query, key, cos, sin)
    attention = ALL_ATTENTION_FUNCTIONS.get_interface("flash_attention_2", eager_attention_forward)
    output, _ = attention(
        self,
        query.transpose(0, 1).unsqueeze(0),
        key.transpose(0, 1).unsqueeze(0),
        value.transpose(0, 1).unsqueeze(0),
        attention_mask=None,
        scaling=self.scaling,
        dropout=0.0 if not self.training else self.attention_dropout,
        cu_seq_lens_q=cu_seqlens,
        cu_seq_lens_k=cu_seqlens,
        max_length_q=memory_max_seqlen,
        max_length_k=memory_max_seqlen,
        is_causal=False,
        **kwargs,
    )
    return self.proj(output.reshape(seq_length, -1).contiguous())


def compress_memory_tokens(inputs, history_counts, current_counts, config, image_token_id, pad_id, merge):
    """Compact image spans using CPU geometry only, independent of vision features."""
    grids = inputs["image_grid_thw"]
    source_lengths = (grids.prod(-1) // merge**2).tolist()
    counts = [h + c for h, c in zip(history_counts, current_counts, strict=True)]
    grid_rows = []
    cursor = 0
    for count, history_count in zip(counts, history_counts, strict=True):
        logical = grids[cursor : cursor + count].clone()
        logical[:history_count] = logical.new_tensor(
            [1, config.pool_grid[0] * merge, config.pool_grid[1] * merge]
        )
        grid_rows.append(logical)
        cursor += count
    if cursor != len(grids):
        raise ValueError("Visual-memory image grids do not match the sample image counts")
    ids, attention = inputs["input_ids"], inputs["attention_mask"]
    aligned = {key: inputs[key] for key in ("mm_token_type_ids", "token_type_ids") if key in inputs}
    rows, aligned_rows, removed = [], {key: [] for key in aligned}, []
    image_cursor = 0
    token_rows, valid_rows = ids.tolist(), attention.bool().tolist()
    for row, (count, history_count) in enumerate(zip(counts, history_counts, strict=True)):
        valid = [position for position, keep in enumerate(valid_rows[row]) if keep]
        tokens = token_rows[row]
        kept, image_index, offset = [], 0, 0
        while offset < len(valid):
            position = valid[offset]
            if tokens[position] != image_token_id:
                kept.append(position)
                offset += 1
                continue
            if image_index >= count:
                raise ValueError("Unexpected image placeholder in visual-memory prompt")
            source_length = source_lengths[image_cursor + image_index]
            positions = valid[offset : offset + source_length]
            if len(positions) != source_length or any(
                tokens[position] != image_token_id for position in positions
            ):
                raise ValueError("Image placeholders do not match their encoding grid")
            length = config.tokens_per_frame if image_index < history_count else source_length
            kept.extend(positions[:length])
            offset += source_length
            image_index += 1
        if image_index != count:
            raise ValueError("Missing image span in visual-memory prompt")
        rows.append(ids[row, kept])
        removed.append(len(valid) - len(kept))
        for key, values in aligned.items():
            aligned_rows[key].append(values[row, kept])
        image_cursor += image_index
    width = max(len(row) for row in rows)
    packed = ids.new_full((len(rows), width), int(pad_id))
    packed_attention = attention.new_zeros(packed.shape)
    packed_fields = {key: values.new_zeros(packed.shape) for key, values in aligned.items()}
    for index, row in enumerate(rows):
        packed[index, -len(row) :] = row
        packed_attention[index, -len(row) :] = 1
        for key in aligned:
            packed_fields[key][index, -len(row) :] = aligned_rows[key][index]
    inputs["input_ids"], inputs["attention_mask"] = packed, packed_attention
    inputs.update(packed_fields)
    inputs["image_grid_thw"] = torch.cat(grid_rows)
    for key in ("position_ids", "cache_position"):
        inputs.pop(key, None)
    return inputs, attention.new_tensor(removed)


class PlannerMemory:
    """Request-local feature reuse, deliberately not an nn.Module/checkpoint owner."""

    def __init__(self, config: VisualMemoryConfig, interface):
        self.config = config
        self.interface = interface
        self.cache = None
        self.metrics = {}
        if getattr(interface.model.config, "model_type", None) != "qwen3_5":
            raise ValueError("Pooled visual memory currently requires Qwen3.5")
        self.image_token_id = int(interface.model.config.image_token_id)
        # Per-instance opt-in, not a process-wide Transformers patch. The
        # original path is used for old builds and calls without MEM metadata.

        visual = interface.model.model.visual
        if Version(transformers.__version__) >= Version("5.14.0"):
            for block in visual.blocks:
                attention = block.attn
                if not hasattr(attention, "_memory_native_forward"):
                    attention._memory_native_forward = attention.forward
                    attention.forward = MethodType(_memory_vision_attention_forward, attention)
            visual._memory_cpu_length_enabled = True

    @contextmanager
    def request(self):
        if self.cache is not None:
            raise RuntimeError("Nested visual-memory requests are unsupported")
        self.cache = {}
        self.metrics = {
            "vision_images": 0,
            "vision_chunks": 0,
            "history_frames": 0,
            "vision_enqueue_seconds": 0.0,
            "prefix_tokens_max": 0,
        }
        try:
            yield
        finally:
            self.cache = None

    def _encode(self, pixels, grids):
        model = self.interface.model.model
        device = next(model.visual.parameters()).device
        lengths = grids.prod(-1).tolist()
        output = []
        cursor = 0
        for start in range(0, len(lengths), self.config.encode_chunk_size):
            chunk_lengths = lengths[start : start + self.config.encode_chunk_size]
            end = cursor + sum(chunk_lengths)
            vision_inputs = move_qwen_image_inputs(
                model, pixels[cursor:end], grids[start : start + len(chunk_lengths)], device
            )
            result = model.get_image_features(**vision_inputs, return_dict=True)
            self.metrics["vision_chunks"] = self.metrics.get("vision_chunks", 0) + 1
            features = result.pooler_output
            # Some vendor Qwen builds return a single concatenated tensor.
            if torch.is_tensor(features):
                merge = int(model.visual.spatial_merge_size)
                features = features.split([n // merge**2 for n in chunk_lengths])
            output.extend(features)
            cursor = end
        return output

    def _pool_features(self, features, samples):
        merge = int(self.interface.model.model.visual.spatial_merge_size)
        groups = {}
        cursor = 0
        for sample_grids, history_count in samples:
            for index, (temporal, height, width) in enumerate(sample_grids[:history_count].tolist()):
                if temporal != 1:
                    raise ValueError("Each visual-memory observation must encode one image")
                height, width = height // merge, width // merge
                if height < self.config.pool_grid[0] or width < self.config.pool_grid[1]:
                    raise ValueError("Visual-memory pooling must not upsample the source feature grid")
                groups.setdefault((height, width), []).append(cursor + index)
            cursor += len(sample_grids)
        for (height, width), indices in groups.items():
            images = torch.stack([features[index].reshape(height, width, -1) for index in indices])
            # Match the original per-frame NCHW pooling kernel; a batched
            # channels-last input selects different BF16 accumulation.
            pooled = F.adaptive_avg_pool2d(images.permute(0, 3, 1, 2).contiguous(), self.config.pool_grid)
            pooled = pooled.permute(0, 2, 3, 1).reshape(len(indices), self.config.tokens_per_frame, -1)
            for index, feature in zip(indices, pooled.unbind(0), strict=True):
                features[index] = feature

    def prepare(self, inputs, examples, current_counts):
        """Compress native image spans and return removed-token counts per row."""
        if self.cache is None:
            raise RuntimeError("Visual memory preparation must run inside a request")
        if inputs.get("pixel_values_videos") is not None:
            raise ValueError("Pooled visual memory expects image inputs, not video processor inputs")
        grids = inputs["image_grid_thw"]
        pixels = inputs["pixel_values"]
        merge = int(self.interface.model.model.visual.spatial_merge_size)
        pixel_lengths = grids.prod(-1).tolist()
        feature_rows, history_counts = [], []
        sample_keys, pending = [], {}
        grid_cursor = pixel_cursor = 0
        for example, current_count in zip(examples, current_counts, strict=True):
            histories, _ = validate_memory(example, self.config)
            history_count = len(histories)
            count = history_count + current_count
            sample_grids = grids[grid_cursor : grid_cursor + count]
            pixel_end = pixel_cursor + sum(pixel_lengths[grid_cursor : grid_cursor + count])
            # Scheduled sampling's no-grad generation must not poison the
            # differentiable physical forward's feature cache.
            key = (id(example), torch.is_grad_enabled())
            if key not in self.cache and key not in pending:
                pending[key] = (sample_grids, pixel_cursor, pixel_end, history_count)
            sample_keys.append(key)
            history_counts.append(history_count)
            grid_cursor += count
            pixel_cursor = pixel_end
        if grid_cursor != len(grids) or pixel_cursor != len(pixels):
            raise ValueError("Visual-memory image grids do not match the packed images")

        if pending:
            started = time.perf_counter()
            count = sum(len(item[0]) for item in pending.values())
            # The usual merged physical/semantic batch is all misses. Reuse
            # its contiguous processor storage; only gather for partial hits
            # or duplicate samples within an inference request.
            if count == len(grids):
                missing_pixels, missing_grids = pixels, grids
            else:
                missing_pixels = torch.cat([pixels[start:end] for _, start, end, _ in pending.values()])
                missing_grids = torch.cat([item[0] for item in pending.values()])
            features = self._encode(missing_pixels, missing_grids)
            if len(features) != count:
                raise ValueError("Qwen image-feature count does not match the visual-memory batch")
            # Pool equal-sized history grids together. Current images keep their
            # native features; indices restore the exact original sample order.
            self._pool_features(features, ((g, n) for g, _, _, n in pending.values()))
            cursor = 0
            for key, (sample_grids, _, _, history_count) in pending.items():
                self.cache[key] = features[cursor : cursor + len(sample_grids)]
                cursor += len(sample_grids)
                self.metrics["history_frames"] += history_count
            self.metrics["vision_images"] += count
            self.metrics["vision_enqueue_seconds"] += time.perf_counter() - started
        feature_rows = [self.cache[key] for key in sample_keys]

        tokenizer = self.interface.prompt.tokenizer
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        inputs, removed = compress_memory_tokens(
            inputs, history_counts, current_counts, self.config, self.image_token_id, pad_id, merge
        )
        self.metrics["prefix_tokens_max"] = max(
            self.metrics["prefix_tokens_max"], inputs["input_ids"].shape[1]
        )
        inputs[FEATURES_KEY] = torch.cat([feature for row in feature_rows for feature in row])
        inputs.pop("pixel_values", None)
        return inputs, removed

    @contextmanager
    def inject(self, inputs):
        """Inject precomputed image embeddings; let native Qwen build MRoPE.

        During cached decoding the embedding input is shorter than the prefix.
        In training-mode generation caching can be disabled by checkpointing;
        in that case the growing full prefix is injected on every forward.
        """
        clean = dict(inputs)
        features = clean.pop(FEATURES_KEY)
        # 5.14 uses explicit modality IDs; 5.2 infers them from image tokens
        # and rejects the newer keyword in generate(). Keep them during all
        # sequence edits, and only remove unsupported fields at this boundary.
        forward_parameters = inspect.signature(self.interface.model.forward).parameters
        for key in ("mm_token_type_ids", "token_type_ids"):
            if key not in forward_parameters:
                clean.pop(key, None)
        mask = clean["input_ids"].eq(self.image_token_id) & clean["attention_mask"].bool()
        if int(mask.sum()) != len(features):
            raise ValueError("Pooled image features and logical image-token spans do not align")
        rows, columns = mask.nonzero(as_tuple=True)
        prefix_length = mask.shape[1]

        def hook(_module, _args, output):
            if output.shape[1] < prefix_length:
                return output
            if output.shape[0] != mask.shape[0]:
                raise ValueError("Visual-memory generation requires num_beams=1 and one sequence per sample")
            # Positions are known on CPU. Boolean CUDA indexing would run
            # nonzero and synchronize even though the output size is fixed.
            indices = (rows * output.shape[1] + columns).to(output.device, non_blocking=True)
            result = output.clone(memory_format=torch.contiguous_format)
            result.view(-1, output.shape[-1]).index_copy_(
                0, indices, features.to(device=output.device, dtype=output.dtype)
            )
            return result

        handle = self.interface.model.get_input_embeddings().register_forward_hook(hook)
        try:
            yield clean
        finally:
            handle.remove()
