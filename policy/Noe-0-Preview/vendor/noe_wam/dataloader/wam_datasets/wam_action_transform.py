"""Action transforms for standalone FastWAM datasets.

Provenance:
    Internal source: archived NOE extraction (F035).
    Source SHA256: 889f8c768fcf1ec05610a077a31c92c1aa18d003255cd422466e2776b7ec264e.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F035 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from __future__ import annotations

import logging
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch

from noe_wam.dataloader.lingbot_va_datasets.lerobot_action_processing import (
    _flat_indices_from_slices,
    _transform_source_action_for_slices,
    transform_source_action,
)

from .wam_processor import _meta_indices, _select_last_dim

logger = logging.getLogger(__name__)


RAW_ACTION_TRANSFORM = "raw"
LINGBOT_RELATIVE_ACTION_TRANSFORM = "lingbot_relative"
# Stored next-frame EEF pose as the target, unchanged; see
# apply_absolute_eef_action_transform_with_mask.
ABSOLUTE_EEF_ACTION_TRANSFORM = "absolute_eef"
# Transforms normalized with statistics of sampled, validity-masked chunks
# (Lance pooled group stats); each reads ``norm_stats[<type>]``.
POOLED_STATS_ACTION_TRANSFORMS = (
    LINGBOT_RELATIVE_ACTION_TRANSFORM,
    ABSOLUTE_EEF_ACTION_TRANSFORM,
)
ABSOLUTE_EEF_POSE_WIDTH = 7
# ``action_transform.position_anchor``: absolute EEF xyz (targets and state) minus
# each arm's xyz at the episode's first frame; see subtract_position_anchor.
FIRST_FRAME_POSITION_ANCHOR = "first_frame"


def normalize_action_transform_config(
    cfg: Optional[Dict[str, Any]], *, action_size: int
) -> Dict[str, Any]:
    """Return a plain action-transform config with stable defaults.

    Provenance:
        Extracted from archived NOE source::normalize_action_transform_config; see module
        provenance (F035).
    """

    out = dict(cfg or {})
    out.setdefault("type", RAW_ACTION_TRANSFORM)
    out["type"] = str(out["type"])
    out.setdefault("chunk_size_steps", int(action_size))
    out.setdefault("compute_stats_if_missing", False)
    out.setdefault("stats_compute_workers", 1)
    out.setdefault("relative_pose_frame", "local_frame")
    out.setdefault("quaternion_order", "wxyz")
    out.setdefault("action_passthrough_slices", [])
    out.setdefault("relative_pose_groups", [])
    out.setdefault("norm_stats", {})
    # Unset and "none" are the same transform, so neither enters the identity.
    if out.get("position_anchor") in (None, "none"):
        out.pop("position_anchor", None)
    return out


def action_transform_type(cfg: Dict[str, Any]) -> str:
    """Retain the source ``action_transform_type`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::action_transform_type; see module provenance
        (F035).
    """
    return str(cfg.get("type", RAW_ACTION_TRANSFORM))


def is_lingbot_relative_transform(cfg: Dict[str, Any]) -> bool:
    """Retain the source ``is_lingbot_relative_transform`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::is_lingbot_relative_transform; see module
        provenance (F035).
    """
    return action_transform_type(cfg) == LINGBOT_RELATIVE_ACTION_TRANSFORM


def is_absolute_eef_transform(cfg: Dict[str, Any]) -> bool:
    """Retain the source ``is_absolute_eef_transform`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::is_absolute_eef_transform; see module provenance
        (F035).
    """
    return action_transform_type(cfg) == ABSOLUTE_EEF_ACTION_TRANSFORM


def resolve_position_anchor(cfg: Dict[str, Any]) -> Optional[str]:
    """Validated ``position_anchor``: ``first_frame`` or None (absolute xyz).

    Provenance:
        Extracted from archived NOE source::resolve_position_anchor; see module provenance
        (F035).
    """
    anchor = cfg.get("position_anchor")
    if anchor in (None, "none"):
        return None
    if anchor != FIRST_FRAME_POSITION_ANCHOR:
        raise ValueError(
            f"action_transform.position_anchor must be {FIRST_FRAME_POSITION_ANCHOR!r} "
            f"or none, got {anchor!r}"
        )
    if not is_absolute_eef_transform(cfg):
        raise ValueError(
            "action_transform.position_anchor needs type absolute_eef, "
            f"got {action_transform_type(cfg)}"
        )
    return str(anchor)


def uses_pooled_action_stats(cfg: Dict[str, Any]) -> bool:
    """Whether normalization comes from sampled, validity-masked action chunks.

    Provenance:
        Extracted from archived NOE source::uses_pooled_action_stats; see module provenance
        (F035).
    """
    return action_transform_type(cfg) in POOLED_STATS_ACTION_TRANSFORMS


def resolve_absolute_pose_groups(
    cfg: Dict[str, Any], action_dim: int
) -> List[List[int]]:
    """Validate ``pose_groups`` of an ``absolute_eef`` transform.

    Each group is one arm: ``pose_slice`` (7 channels, xyz + quaternion in the
    stored order) and an optional 1-channel ``gripper_slice``. Returns the
    channels each group covers. ``relative_pose_groups`` is not read.

    Provenance:
        Extracted from archived NOE source::resolve_absolute_pose_groups; see module provenance
        (F035).
    """
    groups = cfg.get("pose_groups")
    if not isinstance(groups, (list, tuple)) or not groups:
        raise ValueError(
            "action_transform.type=absolute_eef requires a non-empty pose_groups list"
        )
    covered: set[int] = set()
    resolved = []
    for index, group in enumerate(groups):
        if not isinstance(group, dict) or "pose_slice" not in group:
            raise ValueError(
                f"action_transform.pose_groups[{index}] needs a pose_slice"
            )
        unknown = set(group) - {"pose_slice", "gripper_slice"}
        if unknown:
            raise ValueError(
                f"action_transform.pose_groups[{index}] has unknown keys {sorted(unknown)}"
            )
        dims = _slice_dims(group["pose_slice"])
        if len(dims) != ABSOLUTE_EEF_POSE_WIDTH:
            raise ValueError(
                f"action_transform.pose_groups[{index}].pose_slice must cover "
                f"{ABSOLUTE_EEF_POSE_WIDTH} channels (xyz + quaternion), got {len(dims)}"
            )
        if "gripper_slice" in group:
            gripper = _slice_dims(group["gripper_slice"])
            if len(gripper) != 1:
                raise ValueError(
                    f"action_transform.pose_groups[{index}].gripper_slice must cover 1 channel"
                )
            dims = dims + gripper
        if any(dim < 0 or dim >= int(action_dim) for dim in dims):
            raise ValueError(
                f"action_transform.pose_groups[{index}] exceeds action dim {int(action_dim)}"
            )
        if covered.intersection(dims):
            raise ValueError(
                f"action_transform.pose_groups[{index}] overlaps another group"
            )
        covered.update(dims)
        resolved.append(dims)
    return resolved


def position_anchor_dims(cfg: Dict[str, Any], action_dim: int) -> List[int]:
    """The xyz channels of every ``pose_groups`` arm.

    Provenance:
        Extracted from archived NOE source::position_anchor_dims; see module provenance (F035).
    """
    return [
        dim
        for dims in resolve_absolute_pose_groups(cfg, action_dim)
        for dim in dims[:3]
    ]


def subtract_position_anchor(
    values: torch.Tensor, anchor: torch.Tensor, dims: List[int]
) -> torch.Tensor:
    """``values`` with each arm's xyz minus the same arm's anchor xyz.

    Map axes, no rotation: the quaternion and gripper channels are unchanged.
    ``values`` is ``[..., D]`` and ``anchor`` is ``[D]`` in the same layout.

    Provenance:
        Extracted from archived NOE source::subtract_position_anchor; see module provenance
        (F035).
    """
    if anchor.shape != values.shape[-1:]:
        raise ValueError(
            f"position anchor shape {tuple(anchor.shape)} must be [{int(values.shape[-1])}]"
        )
    index = torch.as_tensor(dims, dtype=torch.long, device=values.device)
    out = values.clone()
    out[..., index] = values[..., index] - anchor.to(values).index_select(0, index)
    return out


def read_first_frame_rows(store, local_episode_idx: int):
    """The episode's first transition row (state at frame 0) with its validity columns.

    Provenance:
        Extracted from archived NOE source::read_first_frame_rows; see module provenance
        (F035).
    """
    reader = getattr(store, "get_episode_data_for_stats", None)
    if callable(reader):
        # Lance windows and stats reads skip frame 0; read it on its own.
        data, _ = reader(int(local_episode_idx), [0], 1)
    else:
        data = store.get_episode_data(int(local_episode_idx))
    return data.iloc[:1].reset_index(drop=True)


def first_frame_position_anchor(
    first_rows,
    action_meta: Dict[str, Any],
    state_meta: Dict[str, Any],
    action_valid_mask_builder,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Frame-0 state in the action layout (``[D]``) and its validity, or None.

    The validity is the frame's state QC (or structural presence), the same mask
    that gates a relative chunk's state anchor.

    Provenance:
        Extracted from archived NOE source::first_frame_position_anchor; see module provenance
        (F035).
    """
    state_key = (
        f"observation.state.{state_meta['key']}"
        if state_meta["key"] != "default"
        else "observation.state"
    )
    action_key = (
        f"action.{action_meta['key']}" if action_meta["key"] != "default" else "action"
    )
    anchor = torch.tensor(
        np.stack(first_rows[state_key].tolist()[:1]), dtype=torch.float32
    )
    anchor = _select_last_dim(anchor, _meta_indices(state_meta))[0]
    valid = build_state_valid_mask(
        first_rows,
        [0],
        torch.zeros(1, dtype=torch.bool),
        action_meta,
        len(first_rows.iloc[0][action_key]),
        action_valid_mask_builder,
    )
    return anchor, None if valid is None else valid[0].to(dtype=torch.bool)


def _anchor_target(
    action: torch.Tensor,
    mask: torch.Tensor,
    cfg: Dict[str, Any],
    position_anchor: Optional[torch.Tensor],
    position_anchor_valid: Optional[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ``position_anchor`` to absolute targets; an invalid anchor masks its xyz.

    Provenance:
        Extracted from archived NOE source::_anchor_target; see module provenance (F035).
    """
    if resolve_position_anchor(cfg) is None:
        if position_anchor is not None:
            raise ValueError(
                "position_anchor given but action_transform.position_anchor is unset"
            )
        return action, mask
    if position_anchor is None:
        raise ValueError(
            "action_transform.position_anchor=first_frame needs the episode's frame-0 state"
        )
    dims = position_anchor_dims(cfg, int(action.shape[-1]))
    action = subtract_position_anchor(action, position_anchor, dims)
    if position_anchor_valid is not None:
        anchor_valid = torch.ones(
            action.shape[-1], dtype=torch.bool, device=mask.device
        )
        index = torch.as_tensor(dims, dtype=torch.long, device=mask.device)
        anchor_valid[index] = (
            torch.as_tensor(position_anchor_valid, device=mask.device)
            .to(dtype=torch.bool)
            .index_select(0, index)
        )
        mask = mask & anchor_valid
    return action, mask


def relative_stats_cache_filename(action_dim: int, chunk_size_steps: int) -> str:
    """Retain the source ``relative_stats_cache_filename`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::relative_stats_cache_filename; see module
        provenance (F035).
    """
    return (
        f"wam_lingbot_relative{int(action_dim)}_chunk{int(chunk_size_steps)}"
        "_state_anchor_xyzw.json"
    )


def _positive_int(value: Any, field_name: str) -> int:
    """Retain the source ``_positive_int`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_positive_int; see module provenance (F035).
    """
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a positive integer, got {value!r}."
        ) from exc
    if parsed <= 0:
        raise ValueError(f"{field_name} must be a positive integer, got {parsed}.")
    return parsed


def resolve_stats_sampling_config(
    action_transform: Optional[Dict[str, Any]], *, default_stride: int = 1
) -> Dict[str, Any]:
    """Resolve FastWAM relative-stats sampling config.

    Backward compatibility:
    - legacy ``stats_sample_stride`` maps to ``method=stride``.
    - new ``stats_sampling`` is mutually exclusive with the legacy key.
    - ``method=fixed`` currently selects deterministic evenly spaced starts.
      ``seed`` is reserved for a future seeded strategy and is intentionally
      not applied to the current evenly spaced selection.

    Provenance:
        Extracted from archived NOE source::resolve_stats_sampling_config; see module
        provenance (F035).
    """

    cfg = dict(action_transform or {})
    has_legacy_stride = cfg.get("stats_sample_stride") is not None
    raw_sampling = cfg.get("stats_sampling")
    has_stats_sampling = raw_sampling is not None
    if has_legacy_stride and has_stats_sampling:
        raise ValueError(
            "action_transform.stats_sampling and legacy action_transform.stats_sample_stride "
            "are mutually exclusive; configure only one stats sampling method."
        )

    if not has_stats_sampling:
        return {
            "method": "stride",
            "stride": _positive_int(
                cfg.get("stats_sample_stride", default_stride),
                "action_transform.stats_sample_stride",
            ),
        }

    if not isinstance(raw_sampling, dict):
        raise ValueError("action_transform.stats_sampling must be a mapping.")

    method = str(raw_sampling.get("method", "")).strip().lower()
    if method == "stride":
        if raw_sampling.get("stride") is None:
            raise ValueError(
                "action_transform.stats_sampling.method=stride requires stride."
            )
        return {
            "method": "stride",
            "stride": _positive_int(
                raw_sampling.get("stride"),
                "action_transform.stats_sampling.stride",
            ),
        }

    if method == "fixed":
        sample_count = _positive_int(
            raw_sampling.get("sample_count"),
            "action_transform.stats_sampling.sample_count",
        )
        min_sample_count = _positive_int(
            raw_sampling.get("min_sample_count", sample_count),
            "action_transform.stats_sampling.min_sample_count",
        )
        if min_sample_count > sample_count:
            raise ValueError(
                "action_transform.stats_sampling.min_sample_count must be <= sample_count, "
                f"got min_sample_count={min_sample_count}, sample_count={sample_count}."
            )
        try:
            seed = int(raw_sampling.get("seed", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"action_transform.stats_sampling.seed must be an integer, got {raw_sampling.get('seed')!r}."
            ) from exc
        return {
            "method": "fixed",
            "sample_count": sample_count,
            "min_sample_count": min_sample_count,
            "seed": seed,
        }

    raise ValueError(
        "Unsupported action_transform.stats_sampling.method="
        f"{raw_sampling.get('method')!r}; expected 'stride' or 'fixed'."
    )


def _evenly_spaced_global_indices(total_count: int, sample_count: int) -> List[int]:
    """Return deterministic, timeline-even global indices.

    Provenance:
        Extracted from archived NOE source::_evenly_spaced_global_indices; see module
        provenance (F035).
    """

    total_count = _positive_int(total_count, "total_count")
    sample_count = _positive_int(sample_count, "sample_count")
    if sample_count >= total_count:
        return list(range(total_count))
    if sample_count == 1:
        return [0]

    last = total_count - 1
    denom = sample_count - 1
    indices: List[int] = []
    seen = set()
    for i in range(sample_count):
        # Python's round is deterministic; the endpoints are always preserved.
        idx = int(round(i * last / denom))
        if idx not in seen:
            indices.append(idx)
            seen.add(idx)

    if len(indices) < sample_count:
        # This is only a safety net for unusual integer-rounding collisions.
        # Fill deterministically without randomness so report diffs stay stable.
        for idx in range(total_count):
            if idx in seen:
                continue
            indices.append(idx)
            seen.add(idx)
            if len(indices) == sample_count:
                break
        indices.sort()
    return indices


def build_stats_sample_starts_by_episode(
    episode_lengths: Iterable[int], stats_sampling: Dict[str, Any]
) -> tuple[List[List[int]], Dict[str, Any]]:
    """Build per-episode start offsets for relative-stats sampling.

    Provenance:
        Extracted from archived NOE source::build_stats_sample_starts_by_episode; see module
        provenance (F035).
    """

    lengths = [max(int(length), 0) for length in episode_lengths]
    total_frames = int(sum(lengths))
    sampling = resolve_stats_sampling_config(
        {"stats_sampling": dict(stats_sampling)}, default_stride=1
    )
    method = sampling["method"]
    starts_by_episode: List[List[int]] = []

    if method == "stride":
        stride = int(sampling["stride"])
        store_frame_offset = 0
        for ep_len in lengths:
            episode_start = store_frame_offset
            episode_end = episode_start + ep_len
            first_offset = episode_start % stride
            first_global = (
                episode_start
                if first_offset == 0
                else episode_start + stride - first_offset
            )
            starts_by_episode.append(
                [
                    global_idx - episode_start
                    for global_idx in range(first_global, episode_end, stride)
                ]
            )
            store_frame_offset = episode_end
        sampled_count = int(sum(len(starts) for starts in starts_by_episode))
        return starts_by_episode, {
            "method": "stride",
            "stride": stride,
            "available_start_count": total_frames,
            "candidate_sampled_count": sampled_count,
        }

    sample_count = int(sampling["sample_count"])
    min_sample_count = int(sampling["min_sample_count"])
    if total_frames < min_sample_count:
        raise ValueError(
            "FastWAM fixed stats sampling found too few available starts: "
            f"available_start_count={total_frames}, min_sample_count={min_sample_count}, "
            f"sample_count={sample_count}."
        )
    target_count = min(sample_count, total_frames)
    # TODO: Introduce a separately named seeded sampling strategy if random
    # selection is needed. Keep ``seed`` reserved and intentionally inactive
    # for the current deterministic evenly spaced policy.
    selected_global = _evenly_spaced_global_indices(total_frames, target_count)
    selected_pos = 0
    episode_start = 0
    for ep_len in lengths:
        episode_end = episode_start + ep_len
        episode_starts = []
        while (
            selected_pos < len(selected_global)
            and selected_global[selected_pos] < episode_end
        ):
            if selected_global[selected_pos] >= episode_start:
                episode_starts.append(selected_global[selected_pos] - episode_start)
            selected_pos += 1
        starts_by_episode.append(episode_starts)
        episode_start = episode_end

    sampled_count = int(sum(len(starts) for starts in starts_by_episode))
    if sampled_count != target_count:
        raise RuntimeError(
            "FastWAM fixed stats sampling internal error: "
            f"target_count={target_count}, sampled_count={sampled_count}."
        )
    return starts_by_episode, {
        "method": "fixed",
        "sample_count": sample_count,
        "min_sample_count": min_sample_count,
        "seed": int(sampling.get("seed", 0)),
        "available_start_count": total_frames,
        "candidate_sampled_count": sampled_count,
    }


def resolve_store_stats_path(
    dataset_root: Path,
    cache_spec: Optional[str],
    *,
    action_dim: int,
    chunk_size_steps: int,
) -> Path:
    """Resolve per-dataset stats cache under a LeRobot root.

    Provenance:
        Extracted from archived NOE source::resolve_store_stats_path; see module provenance
        (F035).
    """

    if cache_spec:
        path = Path(str(cache_spec))
    else:
        path = (
            Path("meta")
            / "fastwam_stats"
            / relative_stats_cache_filename(action_dim, chunk_size_steps)
        )
    if path.is_absolute():
        return path
    if len(path.parts) == 1:
        return dataset_root / "meta" / "fastwam_stats" / path
    return dataset_root / path


def _slice_dims(bounds: Iterable[int]) -> List[int]:
    """Retain the source ``_slice_dims`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_slice_dims; see module provenance (F035).
    """
    start, end = [int(v) for v in bounds]
    if end <= start:
        raise ValueError(f"Invalid action slice [{start}, {end}]")
    return list(range(start, end))


def _group_output_dims(group: Dict[str, Any]) -> List[int]:
    """Retain the source ``_group_output_dims`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_group_output_dims; see module provenance (F035).
    """
    dims: List[int] = []
    for key in ("pose_slice", "joint_slice", "velocity_slice"):
        if key in group:
            dims.extend(_slice_dims(group[key]))
            break
    if "gripper_slice" in group:
        dims.extend(_slice_dims(group["gripper_slice"]))
    return dims


def _group_anchor_dims(group: Dict[str, Any]) -> List[int]:
    """Retain the source ``_group_anchor_dims`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_group_anchor_dims; see module provenance (F035).
    """
    dims: List[int] = []
    for key in ("pose_slice", "joint_slice", "velocity_slice"):
        if key in group:
            dims.extend(_slice_dims(group[key]))
            break
    if not dims and "gripper_slice" in group:
        dims.extend(_slice_dims(group["gripper_slice"]))
    return dims


def _collapse_group_valid(
    action_valid_mask: Optional[torch.Tensor],
    group: Dict[str, Any],
    *,
    seq_len: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Retain the source ``_collapse_group_valid`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_collapse_group_valid; see module provenance
        (F035).
    """
    if action_valid_mask is None:
        return None
    dims = _group_anchor_dims(group)
    if not dims:
        return torch.ones(seq_len, dtype=torch.bool, device=device)
    valid = torch.as_tensor(action_valid_mask, device=device, dtype=torch.bool)
    idx = torch.as_tensor(dims, device=device, dtype=torch.long)
    return valid.index_select(-1, idx).all(dim=-1)


def _chunk_has_valid(
    valid: Optional[torch.Tensor],
    seq_len: int,
    chunk_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Retain the source ``_chunk_has_valid`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_chunk_has_valid; see module provenance (F035).
    """
    if valid is None:
        return torch.ones(seq_len, dtype=torch.bool, device=device)
    out = torch.zeros(seq_len, dtype=torch.bool, device=valid.device)
    chunk_size = max(1, int(chunk_size))
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        if bool(valid[start:end].any().item()):
            out[start:end] = True
    return out


def _chunk_base_is_valid(
    valid: Optional[torch.Tensor],
    seq_len: int,
    chunk_size: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Return row mask whose chunks are kept only when their first row is valid.

    Provenance:
        Extracted from archived NOE source::_chunk_base_is_valid; see module provenance (F035).
    """
    if valid is None:
        return torch.ones(seq_len, dtype=torch.bool, device=device)
    valid = valid.to(dtype=torch.bool, device=device)
    out = torch.zeros(seq_len, dtype=torch.bool, device=device)
    chunk_size = max(1, int(chunk_size))
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        if bool(valid[start].item()):
            out[start:end] = True
    return out


def _base_valid_for_slices(
    valid: Optional[torch.Tensor],
    action_slices: List[slice],
    row_indices: torch.Tensor,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Row mask for gathered sliding-window rows, using each slice's first row.

    Provenance:
        Extracted from archived NOE source::_base_valid_for_slices; see module provenance
        (F035).
    """
    if valid is None:
        return torch.ones(row_indices.shape[0], dtype=torch.bool, device=device)
    valid = valid.to(dtype=torch.bool, device=device)
    parts = []
    for cur_slice in action_slices:
        start = 0 if cur_slice.start is None else int(cur_slice.start)
        stop = start if cur_slice.stop is None else int(cur_slice.stop)
        length = max(0, stop - start)
        base_valid = bool(valid[start].item()) if length > 0 else False
        parts.append(torch.full((length,), base_valid, dtype=torch.bool, device=device))
    if not parts:
        return torch.empty((0,), dtype=torch.bool, device=device)
    return torch.cat(parts, dim=0)


def _single_group_config(
    base_cfg: Dict[str, Any], group: Dict[str, Any]
) -> Dict[str, Any]:
    """Retain the source ``_single_group_config`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_single_group_config; see module provenance (F035).
    """
    cfg = {
        "relative_pose_frame": base_cfg.get("relative_pose_frame", "local_frame"),
        "quaternion_order": base_cfg.get("quaternion_order", "wxyz"),
        "chunk_grouping_start_from_one": False,
        "relative_pose_groups": [dict(group)],
        "action_passthrough_slices": [],
    }
    return cfg


def apply_lingbot_relative_action_transform(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    cfg: Dict[str, Any],
) -> torch.Tensor:
    """Retain the source ``apply_lingbot_relative_action_transform`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::apply_lingbot_relative_action_transform; see module
        provenance (F035).
    """
    transformed, _valid_mask = apply_lingbot_relative_action_transform_with_mask(
        action,
        state,
        action_valid_mask,
        cfg,
    )
    return transformed


def build_state_valid_mask(
    ep,
    indices: List[int],
    is_pad: torch.Tensor,
    meta: Dict[str, Any],
    raw_dim: int,
    builder,
) -> Optional[torch.Tensor]:
    """Reuse validity rules with independently aligned state QC, if provided.

    Legacy stores have no state_validity columns and retain their old behavior.

    Provenance:
        Extracted from archived NOE source::build_state_valid_mask; see module provenance
        (F035).
    """
    prefix = "state_validity."
    columns = [column for column in ep.columns if column.startswith(prefix)]
    if not columns:
        from .wam_video_dataset import build_structural_valid_mask

        structural = build_structural_valid_mask(ep, indices, meta, raw_dim)
        return None if structural is None else structural.float()
    state_ep = ep.copy(deep=False)
    for column in columns:
        state_ep[column[len(prefix) :]] = ep[column]
    return builder(state_ep, indices, is_pad, meta, raw_dim)


def _mask_relative_base(out_mask, dims, group, base_valid, separate_state):
    """Retain the source ``_mask_relative_base`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_mask_relative_base; see module provenance (F035).
    """
    if not separate_state:
        return out_mask & base_valid
    # Absolute gripper targets do not depend on the relative pose anchor.
    anchor_dims = (
        set(_group_anchor_dims(group))
        if any(key in group for key in ("pose_slice", "joint_slice"))
        else set()
    )
    dependent = torch.tensor(
        [dim in anchor_dims for dim in dims], device=out_mask.device, dtype=torch.bool
    )
    return out_mask & (~dependent | base_valid)


def apply_lingbot_relative_action_transform_with_mask(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    cfg: Dict[str, Any],
    state_valid_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Apply LingBot-style state-anchored relative action transform.

    The helper in ``lerobot_action_processing`` accepts one step-level validity
    mask for all groups. FastWAM validity is per channel, so this wrapper calls
    the helper per action group with an independently collapsed group mask. The
    returned mask combines target validity with the chunk's state-anchor validity.
    Explicit state masks gate relative channels only; absolute gripper channels
    do not depend on that anchor. Legacy callers keep the shared-mask behavior.

    Provenance:
        Extracted from archived NOE source::apply_lingbot_relative_action_transform_with_mask;
        see module provenance (F035).
    """

    if action.ndim != 2 or state.ndim != 2:
        raise ValueError(
            f"FastWAM action/state transform expects [T,D], got {tuple(action.shape)} and {tuple(state.shape)}"
        )
    if tuple(action.shape) != tuple(state.shape):
        raise ValueError(
            "FastWAM relative action transform requires state shape to match action shape, "
            f"got {tuple(state.shape)} vs {tuple(action.shape)}"
        )

    if state_valid_mask is not None and state_valid_mask.shape != state.shape:
        raise ValueError("state_valid_mask must match state shape")

    groups = [dict(g) for g in cfg.get("relative_pose_groups", [])]
    if not groups:
        raise ValueError(
            "action_transform.type=lingbot_relative requires relative_pose_groups."
        )

    seq_len = int(action.shape[0])
    chunk_size = int(cfg.get("chunk_size_steps", seq_len))
    outputs = []
    output_masks = []
    for group in groups:
        group_valid = _collapse_group_valid(
            action_valid_mask,
            group,
            seq_len=seq_len,
            device=action.device,
        )
        anchor_valid = (
            group_valid
            if state_valid_mask is None
            else _collapse_group_valid(
                state_valid_mask, group, seq_len=seq_len, device=action.device
            )
        )
        group_cfg = _single_group_config(cfg, group)
        transformed = transform_source_action(
            action,
            group_cfg,
            action_chunk_step_size=chunk_size,
            chunk_grouping_start_from_one=False,
            prefix_step_size=1,
            action_valid_mask=anchor_valid,
            source_state=state,
        )
        if not torch.is_tensor(transformed):
            transformed = torch.as_tensor(
                transformed, dtype=action.dtype, device=action.device
            )
        transformed = transformed.to(dtype=action.dtype, device=action.device)

        dims = _group_output_dims(group)
        if len(dims) != transformed.shape[-1]:
            raise ValueError(
                "relative_pose_groups output dims do not match transform output: "
                f"dims={dims}, output={tuple(transformed.shape)}"
            )
        idx = torch.as_tensor(dims, dtype=torch.long, device=action.device)
        if action_valid_mask is None:
            out_mask = torch.ones_like(transformed, dtype=torch.bool)
        else:
            out_mask = torch.as_tensor(
                action_valid_mask,
                device=action.device,
                dtype=torch.bool,
            ).index_select(-1, idx)
        chunk_valid = _chunk_has_valid(
            anchor_valid,
            seq_len,
            chunk_size,
            device=action.device,
        ).unsqueeze(-1)
        base_valid = _chunk_base_is_valid(
            anchor_valid,
            seq_len,
            chunk_size,
            device=action.device,
        ).unsqueeze(-1)
        out_mask = _mask_relative_base(
            out_mask,
            dims,
            group,
            chunk_valid & base_valid,
            state_valid_mask is not None,
        )
        transformed = transformed.masked_fill(~out_mask, 0.0)
        outputs.append(transformed)
        output_masks.append(out_mask)

    result = torch.cat(outputs, dim=-1)
    result_mask = torch.cat(output_masks, dim=-1)
    expected_dim = int(action.shape[-1])
    if result.shape[-1] != expected_dim:
        raise ValueError(
            f"LingBot relative transform returned dim {result.shape[-1]} but FastWAM action dim is {expected_dim}."
        )
    return result, result_mask.to(dtype=torch.float32)


def apply_lingbot_relative_action_transform_for_windows(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    starts: List[int],
    window_size: int,
    cfg: Dict[str, Any],
) -> torch.Tensor:
    """Retain the source ``apply_lingbot_relative_action_transform_for_windows`` implementation with documented adaptations.

    Provenance:
        Extracted from
        archived NOE source::apply_lingbot_relative_action_transform_for_windows; see module
        provenance (F035).
    """
    transformed, _valid_mask = (
        apply_lingbot_relative_action_transform_with_mask_for_windows(
            action,
            state,
            action_valid_mask,
            starts,
            window_size,
            cfg,
        )
    )
    return transformed


def apply_lingbot_relative_action_transform_with_mask_for_windows(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    starts: List[int],
    window_size: int,
    cfg: Dict[str, Any],
    state_valid_mask: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same relative transform for many fixed-size windows.

    This is used by stats computation to avoid calling the LingBot helper once
    per sampled start. ``action``/``state`` should already include any tail rows
    needed for padded windows, while ``action_valid_mask`` marks padded targets
    invalid. Independent state masks gate relative channels using the window's
    base state; legacy callers retain shared target/base mask behavior.

    Provenance:
        Extracted from
        archived NOE source::apply_lingbot_relative_action_transform_with_mask_for_windows; see
        module provenance (F035).
    """

    if not starts:
        raise ValueError("starts must be non-empty for windowed relative transform.")
    if action.ndim != 2 or state.ndim != 2:
        raise ValueError(
            f"FastWAM windowed action/state transform expects [T,D], got {tuple(action.shape)} "
            f"and {tuple(state.shape)}"
        )
    if tuple(action.shape) != tuple(state.shape):
        raise ValueError(
            "FastWAM windowed relative action transform requires state shape to match action shape, "
            f"got {tuple(state.shape)} vs {tuple(action.shape)}"
        )

    window_size = int(window_size)
    action_slices = [slice(int(start), int(start) + window_size) for start in starts]
    row_indices = _flat_indices_from_slices(action_slices, device=action.device)
    if state_valid_mask is not None and state_valid_mask.shape != state.shape:
        raise ValueError("state_valid_mask must match state shape")

    groups = [dict(g) for g in cfg.get("relative_pose_groups", [])]
    if not groups:
        raise ValueError(
            "action_transform.type=lingbot_relative requires relative_pose_groups."
        )

    outputs = []
    output_masks = []
    seq_len = int(action.shape[0])
    for group in groups:
        group_valid = _collapse_group_valid(
            action_valid_mask,
            group,
            seq_len=seq_len,
            device=action.device,
        )
        anchor_valid = (
            group_valid
            if state_valid_mask is None
            else _collapse_group_valid(
                state_valid_mask, group, seq_len=seq_len, device=action.device
            )
        )
        group_cfg = _single_group_config(cfg, group)
        transformed = _transform_source_action_for_slices(
            action,
            group_cfg,
            action_slices=action_slices,
            row_indices=row_indices,
            action_valid_mask=anchor_valid,
            source_state=state,
        ).to(dtype=action.dtype, device=action.device)

        dims = _group_output_dims(group)
        if len(dims) != transformed.shape[-1]:
            raise ValueError(
                "relative_pose_groups output dims do not match windowed transform output: "
                f"dims={dims}, output={tuple(transformed.shape)}"
            )
        idx = torch.as_tensor(dims, dtype=torch.long, device=action.device)
        if action_valid_mask is None:
            out_mask = torch.ones_like(transformed, dtype=torch.bool)
        else:
            valid = torch.as_tensor(
                action_valid_mask, device=action.device, dtype=torch.bool
            )
            out_mask = valid.index_select(0, row_indices).index_select(-1, idx)
        base_valid = _base_valid_for_slices(
            anchor_valid,
            action_slices,
            row_indices,
            device=action.device,
        ).unsqueeze(-1)
        out_mask = _mask_relative_base(
            out_mask, dims, group, base_valid, state_valid_mask is not None
        )
        transformed = transformed.masked_fill(~out_mask, 0.0)
        outputs.append(transformed.reshape(len(starts), window_size, -1))
        output_masks.append(out_mask.reshape(len(starts), window_size, -1))

    result = torch.cat(outputs, dim=-1)
    result_mask = torch.cat(output_masks, dim=-1)
    expected_dim = int(action.shape[-1])
    if result.shape[-1] != expected_dim:
        raise ValueError(
            f"LingBot windowed relative transform returned dim {result.shape[-1]} "
            f"but FastWAM action dim is {expected_dim}."
        )
    return result, result_mask.to(dtype=torch.float32)


def _target_mask(
    action: torch.Tensor, action_valid_mask: Optional[torch.Tensor]
) -> torch.Tensor:
    """Retain the source ``_target_mask`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_target_mask; see module provenance (F035).
    """
    if action_valid_mask is None:
        return torch.ones_like(action, dtype=torch.bool)
    mask = torch.as_tensor(action_valid_mask, device=action.device).to(dtype=torch.bool)
    if mask.shape != action.shape:
        raise ValueError(
            f"action_valid_mask shape {tuple(mask.shape)} must match action {tuple(action.shape)}"
        )
    return mask


def apply_absolute_eef_action_transform_with_mask(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    cfg: Dict[str, Any],
    state_valid_mask: Optional[torch.Tensor] = None,
    position_anchor: Optional[torch.Tensor] = None,
    position_anchor_valid: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Absolute EEF targets: the stored next-frame pose, unchanged.

    Every channel keeps its stored value and order (per arm xyz, quaternion in
    the stored order, gripper); nothing is reordered or sign-flipped. The mask
    is the target validity (which already excludes padding); the window's state
    and its validity do not gate absolute targets. Invalid targets are zeroed.

    With ``position_anchor: first_frame`` each arm's xyz is relative to that
    arm's xyz at the episode's first frame (``position_anchor``, ``[D]``); an
    invalid anchor (``position_anchor_valid``) masks that arm's xyz targets.

    Provenance:
        Extracted from archived NOE source::apply_absolute_eef_action_transform_with_mask; see
        module provenance (F035).
    """
    del state, state_valid_mask
    if action.ndim != 2:
        raise ValueError(
            f"FastWAM absolute EEF transform expects [T,D], got {tuple(action.shape)}"
        )
    resolve_absolute_pose_groups(cfg, int(action.shape[-1]))
    mask = _target_mask(action, action_valid_mask)
    action, mask = _anchor_target(
        action, mask, cfg, position_anchor, position_anchor_valid
    )
    return action.masked_fill(~mask, 0.0), mask.to(dtype=torch.float32)


def apply_absolute_eef_action_transform_with_mask_for_windows(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    starts: List[int],
    window_size: int,
    cfg: Dict[str, Any],
    state_valid_mask: Optional[torch.Tensor] = None,
    position_anchor: Optional[torch.Tensor] = None,
    position_anchor_valid: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Windowed absolute EEF targets for statistics; same values as per sample.

    Provenance:
        Extracted from
        archived NOE source::apply_absolute_eef_action_transform_with_mask_for_windows; see
        module provenance (F035).
    """
    del state, state_valid_mask
    if not starts:
        raise ValueError(
            "starts must be non-empty for windowed absolute EEF transform."
        )
    if action.ndim != 2:
        raise ValueError(
            f"FastWAM absolute EEF transform expects [T,D], got {tuple(action.shape)}"
        )
    resolve_absolute_pose_groups(cfg, int(action.shape[-1]))
    window_size = int(window_size)
    action_slices = [slice(int(start), int(start) + window_size) for start in starts]
    rows = _flat_indices_from_slices(action_slices, device=action.device)
    mask = _target_mask(action, action_valid_mask).index_select(0, rows)
    values, mask = _anchor_target(
        action.index_select(0, rows), mask, cfg, position_anchor, position_anchor_valid
    )
    values = values.masked_fill(~mask, 0.0)
    shape = (len(starts), window_size, int(action.shape[-1]))
    return values.reshape(shape), mask.reshape(shape).to(dtype=torch.float32)


def apply_action_transform(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    cfg: Dict[str, Any],
) -> torch.Tensor:
    """Retain the source ``apply_action_transform`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::apply_action_transform; see module provenance
        (F035).
    """
    transform_type = action_transform_type(cfg)
    if transform_type == RAW_ACTION_TRANSFORM:
        return action
    if transform_type == LINGBOT_RELATIVE_ACTION_TRANSFORM:
        return apply_lingbot_relative_action_transform(
            action, state, action_valid_mask, cfg
        )
    if transform_type == ABSOLUTE_EEF_ACTION_TRANSFORM:
        return apply_absolute_eef_action_transform_with_mask(
            action, state, action_valid_mask, cfg
        )[0]
    raise ValueError(f"Unsupported FastWAM action_transform.type: {transform_type}")


def apply_action_transform_with_mask(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    cfg: Dict[str, Any],
    state_valid_mask: Optional[torch.Tensor] = None,
    position_anchor: Optional[torch.Tensor] = None,
    position_anchor_valid: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Retain the source ``apply_action_transform_with_mask`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::apply_action_transform_with_mask; see module
        provenance (F035).
    """
    transform_type = action_transform_type(cfg)
    if position_anchor is not None and transform_type != ABSOLUTE_EEF_ACTION_TRANSFORM:
        raise ValueError(
            f"position_anchor is only defined for absolute_eef, got {transform_type}"
        )
    if transform_type == RAW_ACTION_TRANSFORM:
        return action, action_valid_mask
    if transform_type == LINGBOT_RELATIVE_ACTION_TRANSFORM:
        return apply_lingbot_relative_action_transform_with_mask(
            action,
            state,
            action_valid_mask,
            cfg,
            state_valid_mask=state_valid_mask,
        )
    if transform_type == ABSOLUTE_EEF_ACTION_TRANSFORM:
        return apply_absolute_eef_action_transform_with_mask(
            action,
            state,
            action_valid_mask,
            cfg,
            state_valid_mask=state_valid_mask,
            position_anchor=position_anchor,
            position_anchor_valid=position_anchor_valid,
        )
    raise ValueError(f"Unsupported FastWAM action_transform.type: {transform_type}")


def apply_action_transform_with_mask_for_windows(
    action: torch.Tensor,
    state: torch.Tensor,
    action_valid_mask: Optional[torch.Tensor],
    starts: List[int],
    window_size: int,
    cfg: Dict[str, Any],
    state_valid_mask: Optional[torch.Tensor] = None,
    position_anchor: Optional[torch.Tensor] = None,
    position_anchor_valid: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Windowed form of ``apply_action_transform_with_mask`` for statistics.

    Statistics collection has always used the relative transform, including for
    configs that leave ``type`` at its default; only ``absolute_eef`` differs.

    Provenance:
        Extracted from archived NOE source::apply_action_transform_with_mask_for_windows; see
        module provenance (F035).
    """
    if is_absolute_eef_transform(cfg):
        return apply_absolute_eef_action_transform_with_mask_for_windows(
            action,
            state,
            action_valid_mask,
            starts,
            window_size,
            cfg,
            state_valid_mask=state_valid_mask,
            position_anchor=position_anchor,
            position_anchor_valid=position_anchor_valid,
        )
    if position_anchor is not None:
        raise ValueError("position_anchor is only defined for absolute_eef")
    return apply_lingbot_relative_action_transform_with_mask_for_windows(
        action,
        state,
        action_valid_mask,
        starts,
        window_size,
        cfg,
        state_valid_mask=state_valid_mask,
    )


def _stats_from_chunks(
    chunks: List[torch.Tensor],
    *,
    masks: Optional[List[torch.Tensor]] = None,
) -> Dict[str, torch.Tensor]:
    """Retain the source ``_stats_from_chunks`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_stats_from_chunks; see module provenance (F035).
    """
    if not chunks:
        raise ValueError("Cannot compute FastWAM stats from empty chunks.")
    data = torch.cat([c.float() for c in chunks], dim=0)
    if masks is None:
        stepwise_min = data.amin(0)
        stepwise_max = data.amax(0)
        stepwise_q01 = torch.quantile(data, 0.01, dim=0)
        stepwise_q99 = torch.quantile(data, 0.99, dim=0)
        stepwise_mean = data.mean(0)
        stepwise_std = data.std(0, unbiased=False)
    else:
        mask = torch.cat([m.to(dtype=torch.bool) for m in masks], dim=0)
        stepwise_min = torch.empty(data.shape[1:], dtype=torch.float32)
        stepwise_max = torch.empty(data.shape[1:], dtype=torch.float32)
        stepwise_q01 = torch.empty(data.shape[1:], dtype=torch.float32)
        stepwise_q99 = torch.empty(data.shape[1:], dtype=torch.float32)
        stepwise_mean = torch.empty(data.shape[1:], dtype=torch.float32)
        stepwise_std = torch.empty(data.shape[1:], dtype=torch.float32)
        for step in range(data.shape[1]):
            for dim in range(data.shape[2]):
                values = data[:, step, dim][mask[:, step, dim]]
                if values.numel() == 0:
                    values = data[:, step, dim].new_zeros((1,))
                stepwise_min[step, dim] = values.amin()
                stepwise_max[step, dim] = values.amax()
                stepwise_q01[step, dim] = torch.quantile(values.float(), 0.01)
                stepwise_q99[step, dim] = torch.quantile(values.float(), 0.99)
                stepwise_mean[step, dim] = values.mean()
                stepwise_std[step, dim] = values.std(unbiased=False)

    return {
        "stepwise_min": stepwise_min,
        "stepwise_max": stepwise_max,
        "stepwise_q01": stepwise_q01,
        "stepwise_q99": stepwise_q99,
        "global_min": stepwise_min.amin(0),
        "global_max": stepwise_max.amax(0),
        "global_q01": stepwise_q01.amin(0),
        "global_q99": stepwise_q99.amax(0),
        "stepwise_mean": stepwise_mean,
        "stepwise_std": stepwise_std,
        "global_mean": stepwise_mean.mean(0),
        "global_std": stepwise_std.mean(0),
    }


def merge_dataset_stats(stats_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Retain the source ``merge_dataset_stats`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::merge_dataset_stats; see module provenance (F035).
    """
    if not stats_list:
        raise ValueError("Cannot merge empty FastWAM stats list.")

    def _stack(path: tuple[str, str, str]) -> torch.Tensor:
        """Retain the source ``merge_dataset_stats._stack`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::merge_dataset_stats._stack; see module provenance
            (F035).
        """
        group, key, stat = path
        return torch.stack([s[group][key][stat].float() for s in stats_list], dim=0)

    def _sum_sampling_field(field: str) -> int:
        """Retain the source ``merge_dataset_stats._sum_sampling_field`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::merge_dataset_stats._sum_sampling_field; see module
            provenance (F035).
        """
        total = 0
        for stats in stats_list:
            sampling_meta = (stats.get("_meta") or {}).get("stats_sampling", {})
            if isinstance(sampling_meta, dict):
                total += int(sampling_meta.get(field, 0) or 0)
        return total

    merged: Dict[str, Any] = {
        "action": defaultdict(dict),
        "state": defaultdict(dict),
        "num_episodes": sum(int(s.get("num_episodes", 0)) for s in stats_list),
        "num_transition": sum(int(s.get("num_transition", 0)) for s in stats_list),
    }
    for group_name in ("action", "state"):
        keys = set()
        for stats in stats_list:
            keys.update(stats[group_name].keys())
        for key in keys:
            for stat in ("stepwise_min", "global_min", "stepwise_q01", "global_q01"):
                merged[group_name][key][stat] = _stack((group_name, key, stat)).amin(0)
            for stat in ("stepwise_max", "global_max", "stepwise_q99", "global_q99"):
                merged[group_name][key][stat] = _stack((group_name, key, stat)).amax(0)
            for stat in ("stepwise_mean", "global_mean", "stepwise_std", "global_std"):
                merged[group_name][key][stat] = _stack((group_name, key, stat)).mean(0)
    merged["_meta"] = {
        "source": "merged_fastwam_action_transform_stats",
        "num_shards": len(stats_list),
    }
    sampling_metas = [
        (stats.get("_meta") or {}).get("stats_sampling", {}) for stats in stats_list
    ]
    sampling_metas = [meta for meta in sampling_metas if isinstance(meta, dict)]
    if sampling_metas:
        methods = {str(meta.get("method", "")) for meta in sampling_metas}
        first = sampling_metas[0]
        merged_sampling = {
            "method": first.get("method") if len(methods) == 1 else "mixed",
            "num_shards": len(sampling_metas),
            "available_start_count": _sum_sampling_field("available_start_count"),
            "candidate_sampled_count": _sum_sampling_field("candidate_sampled_count"),
            "sampled_start_count": _sum_sampling_field("sampled_start_count"),
            "skipped_missing_validity_start_count": _sum_sampling_field(
                "skipped_missing_validity_start_count"
            ),
            "valid_window_count": _sum_sampling_field("valid_window_count"),
            "dropped_window_count": _sum_sampling_field("dropped_window_count"),
        }
        if merged_sampling["method"] == "stride":
            strides = {int(meta.get("stride", 0) or 0) for meta in sampling_metas}
            if len(strides) == 1:
                merged_sampling["stride"] = strides.pop()
        elif merged_sampling["method"] == "fixed":
            for field in ("sample_count", "min_sample_count", "seed"):
                values = {int(meta.get(field, 0) or 0) for meta in sampling_metas}
                if len(values) == 1:
                    merged_sampling[field] = values.pop()
        merged["_meta"]["stats_sampling"] = merged_sampling
    return merged


def transform_relative_stats_episode(
    ep_data,
    stats_starts,
    shape_meta,
    action_size,
    action_transform,
    action_valid_mask_builder,
    *,
    root="",
    ep_idx=0,
    first_rows=None,
):
    """Transform one sampled episode identically in serial and process workers.

    ``first_rows`` (``read_first_frame_rows``) is required with
    ``position_anchor: first_frame``: targets and states are then relative to it.

    Provenance:
        Extracted from archived NOE source::transform_relative_stats_episode; see module
        provenance (F035).
    """
    action_meta = shape_meta["action"]
    state_meta = shape_meta["state"]
    anchored = resolve_position_anchor(action_transform) is not None
    if anchored and first_rows is None:
        raise ValueError(
            "action_transform.position_anchor=first_frame stats need the episode's "
            f"first frame: root={root} episode={ep_idx}"
        )
    sample_starts = stats_starts
    sample_start_tensor = torch.as_tensor(stats_starts, dtype=torch.long)
    episode_state_chunks: Dict[str, torch.Tensor] = {}
    episode_state_masks = {}
    for meta in state_meta:
        key = meta["key"]
        lerobot_key = (
            f"observation.state.{key}" if key != "default" else "observation.state"
        )
        raw_state = torch.tensor(
            np.stack(ep_data[lerobot_key].tolist()), dtype=torch.float32
        )
        raw_state = _select_last_dim(raw_state, _meta_indices(meta))
        if anchored:
            action_meta_for_state = next(
                (m for m in action_meta if m.get("state_key", m["key"]) == key),
                action_meta[0],
            )
            anchor, _ = first_frame_position_anchor(
                first_rows, action_meta_for_state, meta, action_valid_mask_builder
            )
            raw_state = subtract_position_anchor(
                raw_state,
                anchor,
                position_anchor_dims(action_transform, int(raw_state.shape[-1])),
            )
        episode_state_chunks[key] = raw_state.index_select(
            0, sample_start_tensor
        ).unsqueeze(1)
        from .wam_video_dataset import build_structural_valid_mask

        structural = build_structural_valid_mask(
            ep_data, stats_starts, meta, len(ep_data.iloc[0]["observation.state"])
        )
        episode_state_masks[key] = (
            torch.ones_like(episode_state_chunks[key], dtype=torch.bool)
            if structural is None
            else structural[:, None]
        )

    episode_action_chunks: Dict[str, torch.Tensor] = {}
    episode_action_masks: Dict[str, torch.Tensor] = {}
    episode_valid_windows = 0
    episode_base_invalid_windows = 0
    for meta in action_meta:
        key = meta["key"]
        lerobot_key = f"action.{key}" if key != "default" else "action"
        raw_action_full = torch.tensor(
            np.stack(ep_data[lerobot_key].tolist()), dtype=torch.float32
        )
        state_key = meta.get("state_key", key)
        state_meta_for_action = next(
            (m for m in state_meta if m["key"] == state_key), state_meta[0]
        )
        state_data_key = (
            f"observation.state.{state_meta_for_action['key']}"
            if state_meta_for_action["key"] != "default"
            else "observation.state"
        )
        raw_state_full = torch.tensor(
            np.stack(ep_data[state_data_key].tolist()), dtype=torch.float32
        )
        selected_action = _select_last_dim(raw_action_full, _meta_indices(meta))
        selected_state = _select_last_dim(
            raw_state_full, _meta_indices(state_meta_for_action)
        )
        full_indices = list(range(len(ep_data)))
        try:
            full_valid = action_valid_mask_builder(
                ep_data,
                full_indices,
                torch.zeros(len(ep_data), dtype=torch.bool),
                meta,
                int(raw_action_full.shape[-1]),
            )
        except KeyError as exc:
            logger.warning(
                "Skipping FastWAM relative stats episode with missing action validity: "
                "root=%s episode=%d sampled_starts=%d error=%s",
                root,
                ep_idx,
                len(sample_starts),
                exc,
            )
            return None
        if full_valid is None:
            full_valid = torch.ones_like(selected_action, dtype=torch.bool)
        else:
            full_valid = full_valid.to(dtype=torch.bool)

        state_valid = build_state_valid_mask(
            ep_data,
            full_indices,
            torch.zeros(len(ep_data), dtype=torch.bool),
            meta,
            int(raw_action_full.shape[-1]),
            action_valid_mask_builder,
        )

        pad_count = max(int(action_size) - 1, 0)
        if pad_count > 0:
            selected_action = torch.cat(
                [selected_action, selected_action[-1:].expand(pad_count, -1)],
                dim=0,
            )
            selected_state = torch.cat(
                [selected_state, selected_state[-1:].expand(pad_count, -1)],
                dim=0,
            )
            full_valid = torch.cat(
                [
                    full_valid,
                    torch.zeros((pad_count, full_valid.shape[-1]), dtype=torch.bool),
                ],
                dim=0,
            )

        if state_valid is not None and pad_count > 0:
            state_valid = torch.cat(
                [
                    state_valid,
                    torch.zeros(
                        (pad_count, state_valid.shape[-1]), dtype=state_valid.dtype
                    ),
                ]
            )
        anchor = anchor_valid = None
        if anchored:
            anchor, anchor_valid = first_frame_position_anchor(
                first_rows, meta, state_meta_for_action, action_valid_mask_builder
            )
        transformed, transformed_mask = apply_action_transform_with_mask_for_windows(
            selected_action,
            selected_state,
            full_valid,
            stats_starts,
            action_size,
            action_transform,
            state_valid_mask=state_valid,
            position_anchor=anchor,
            position_anchor_valid=anchor_valid,
        )
        episode_action_chunks[key] = transformed
        episode_action_masks[key] = transformed_mask
        window_has_valid = transformed_mask.to(dtype=torch.bool).any(dim=(1, 2))
        episode_valid_windows += int(window_has_valid.sum().item())
        episode_base_invalid_windows += int((~window_has_valid).sum().item())

    return (
        episode_state_chunks,
        episode_action_chunks,
        episode_action_masks,
        episode_valid_windows,
        episode_base_invalid_windows,
        episode_state_masks,
    )


def _stats_source_label(action_transform: Dict[str, Any], kind: str) -> str:
    """Provenance label of sampled statistics, e.g. fastwam_absolute_eef_sample_shard.

    Provenance:
        Extracted from archived NOE source::_stats_source_label; see module provenance (F035).
    """
    return f"fastwam_{action_transform_type(action_transform)}_{kind}"


def collect_lingbot_relative_samples_for_store(
    store,
    shape_meta: Dict[str, Any],
    action_size: int,
    action_transform: Dict[str, Any],
    action_valid_mask_builder,
    *,
    sample_stride: int = 1,
    stats_sampling: Optional[Dict[str, Any]] = None,
    sample_plan: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Collect deterministic transformed samples for one LeRobot root.

    Provenance:
        Adapted from archived NOE source::collect_lingbot_relative_samples_for_store; see
        module provenance (F035).
    """

    action_meta = shape_meta["action"]
    state_meta = shape_meta["state"]
    action_chunks: Dict[str, List[torch.Tensor]] = defaultdict(list)
    action_masks: Dict[str, List[torch.Tensor]] = defaultdict(list)
    state_chunks: Dict[str, List[torch.Tensor]] = defaultdict(list)
    state_masks = defaultdict(list)
    total_frames = 0
    total_candidate_sampled_starts = 0
    total_sampled_starts = 0
    total_skipped_missing_validity_starts = 0
    total_base_invalid_windows = 0
    total_valid_windows = 0
    if stats_sampling is None:
        resolved_sampling = resolve_stats_sampling_config(
            {"stats_sample_stride": sample_stride}, default_stride=sample_stride
        )
    else:
        resolved_sampling = resolve_stats_sampling_config(
            {"stats_sampling": stats_sampling}, default_stride=sample_stride
        )
    episode_lengths = [
        max(int(ep_meta.get("length", 0)), 0) for ep_meta in store.episodes
    ]
    if sample_plan is None:
        sample_starts_by_episode, sampling_meta = build_stats_sample_starts_by_episode(
            episode_lengths, resolved_sampling
        )
    else:
        if (
            sample_plan["episode_lengths"] != episode_lengths
            or sample_plan["sampling"] != resolved_sampling
        ):
            raise ValueError("Frozen stats candidate plan is stale")
        sample_starts_by_episode = sample_plan["starts"]
        sampling_meta = dict(sample_plan["metadata"])
        if (
            len(sample_starts_by_episode) != len(episode_lengths)
            or any(
                offsets != sorted(set(offsets))
                or any(i < 0 or i >= length for i in offsets)
                for offsets, length in zip(sample_starts_by_episode, episode_lengths)
            )
            or sum(map(len, sample_starts_by_episode))
            != sampling_meta["candidate_sampled_count"]
        ):
            raise ValueError("Frozen stats candidate plan is malformed")
    total_frames = int(sum(episode_lengths))

    selected_episodes = [
        (ep_idx, episode_lengths[ep_idx], sample_starts)
        for ep_idx, sample_starts in enumerate(sample_starts_by_episode)
        if sample_starts
    ]

    anchored = resolve_position_anchor(action_transform) is not None

    def load_episode(item):
        """Retain the source ``collect_lingbot_relative_samples_for_store.load_episode`` implementation with documented adaptations.

        Provenance:
            Adapted from
            archived NOE source::collect_lingbot_relative_samples_for_store.load_episode; see
            module provenance (F035).
        """
        ep_idx, ep_len, sample_starts = item
        stats_starts = sample_starts
        first_rows = None
        stats_reader = getattr(store, "get_episode_data_for_stats", None)
        if callable(stats_reader):

            def read():
                """Retain the source ``collect_lingbot_relative_samples_for_store.load_episode.read`` implementation with documented adaptations.

                Provenance:
                    Extracted from
                    archived NOE source::collect_lingbot_relative_samples_for_store.load_episode.read; see
                    module provenance (F035).
                """
                data = stats_reader(ep_idx, sample_starts, action_size)
                return data, (
                    read_first_frame_rows(store, ep_idx) if anchored else None
                )

            (ep_data, stats_starts), first_rows = read()
        else:
            ep_data = store.get_episode_data(ep_idx)
            if anchored:
                first_rows = ep_data.iloc[:1].reset_index(drop=True)
        return ep_idx, ep_len, sample_starts, ep_data, stats_starts, first_rows

    stats_compute_workers = _positive_int(
        action_transform.get("stats_compute_workers", 1),
        "action_transform.stats_compute_workers",
    )

    def iter_loaded_episodes():
        """Retain the source ``collect_lingbot_relative_samples_for_store.iter_loaded_episodes`` implementation with documented adaptations.

        Provenance:
            Extracted from
            archived NOE source::collect_lingbot_relative_samples_for_store.iter_loaded_episodes;
            see module provenance (F035).
        """
        if stats_compute_workers == 1:
            for item in selected_episodes:
                yield load_episode(item)
            return

        # Keep only a small ordered window in flight.  This overlaps Lance/NFS
        # reads without retaining one DataFrame per episode in memory.
        max_in_flight = stats_compute_workers * 2
        with ThreadPoolExecutor(
            max_workers=stats_compute_workers,
            thread_name_prefix="fastwam-stats",
        ) as executor:
            items = iter(selected_episodes)
            pending = deque()
            for _ in range(max_in_flight):
                try:
                    pending.append(executor.submit(load_episode, next(items)))
                except StopIteration:
                    break
            while pending:
                yield pending.popleft().result()
                try:
                    pending.append(executor.submit(load_episode, next(items)))
                except StopIteration:
                    pass

    logger.info(
        "FastWAM relative stats episode loading: workers=%d selected_episodes=%d",
        stats_compute_workers,
        len(selected_episodes),
    )

    def iter_transformed_episodes():
        """Retain the source ``collect_lingbot_relative_samples_for_store.iter_transformed_episodes`` implementation with documented adaptations.

        Provenance:
            Adapted from
            archived NOE source::collect_lingbot_relative_samples_for_store.iter_transformed_episodes;
            see module provenance (F035).
        """
        process_count = _positive_int(
            action_transform.get("stats_compute_processes", 1),
            "action_transform.stats_compute_processes",
        )
        if process_count > 1:
            raise ValueError("Noe-0-Preview requires stats_compute_processes=1")
        for (
            ep_idx,
            ep_len,
            starts,
            ep_data,
            stats_starts,
            first_rows,
        ) in iter_loaded_episodes():
            result = transform_relative_stats_episode(
                ep_data,
                stats_starts,
                shape_meta,
                action_size,
                action_transform,
                action_valid_mask_builder,
                root=store.root,
                ep_idx=ep_idx,
                first_rows=first_rows,
            )
            yield ep_idx, ep_len, starts, result

    for ep_idx, ep_len, sample_starts, result in iter_transformed_episodes():
        total_candidate_sampled_starts += len(sample_starts)
        if total_candidate_sampled_starts == len(
            sample_starts
        ) or total_candidate_sampled_starts % 5000 < len(sample_starts):
            logger.info(
                "Computing FastWAM relative stats for %s: sampled_starts=%d, episode=%d/%d",
                store.root,
                total_candidate_sampled_starts,
                ep_idx + 1,
                store.num_episodes,
            )
        if result is None:
            total_skipped_missing_validity_starts += len(sample_starts)
            continue
        (
            episode_state_chunks,
            episode_action_chunks,
            episode_action_masks,
            episode_valid_windows,
            episode_base_invalid_windows,
            episode_state_masks,
        ) = result
        total_sampled_starts += len(sample_starts)
        total_valid_windows += episode_valid_windows
        total_base_invalid_windows += episode_base_invalid_windows
        for key, chunk in episode_state_chunks.items():
            state_chunks[key].append(chunk)
            state_masks[key].append(episode_state_masks[key])
        for key, chunk in episode_action_chunks.items():
            action_chunks[key].append(chunk)
        for key, mask in episode_action_masks.items():
            action_masks[key].append(mask)

    if total_sampled_starts == 0:
        raise ValueError(
            f"FastWAM relative stats sampled zero starts from {store.root}; "
            f"total_frames={total_frames}, stats_sampling={resolved_sampling}."
        )

    sampling_meta = dict(sampling_meta)
    sampling_meta["sampled_start_count"] = total_sampled_starts
    sampling_meta["skipped_missing_validity_start_count"] = (
        total_skipped_missing_validity_starts
    )
    sampling_meta["valid_window_count"] = total_valid_windows
    sampling_meta["dropped_window_count"] = total_base_invalid_windows

    samples: Dict[str, Any] = {
        "state": {},
        "action": {},
        "action_valid_mask": {},
        "state_valid_mask": {},
        "num_episodes": store.num_episodes,
        "num_transition": total_frames,
        "num_candidate_sampled_transition": total_candidate_sampled_starts,
        "num_sampled_transition": total_sampled_starts,
        "num_skipped_missing_validity_transition": total_skipped_missing_validity_starts,
        "num_relative_valid_windows": total_valid_windows,
        "num_relative_dropped_windows": total_base_invalid_windows,
        "_meta": {
            "source": _stats_source_label(action_transform, "sample_shard"),
            "action_transform": action_transform,
            "stats_sampling": sampling_meta,
            "relative_stats_filter": (
                "drop output channels/windows whose relative chunk base row is invalid"
                if is_lingbot_relative_transform(action_transform)
                else "drop output channels whose target is invalid"
            ),
        },
    }
    if resolved_sampling["method"] == "stride":
        samples["_meta"]["sample_stride"] = int(resolved_sampling["stride"])
    if getattr(store, "config", {}).get("native_inventory") and getattr(
        store, "qc_validity_columns", True
    ):
        # Native snapshots record full-episode QC counts during offline freeze.
        # A group that reads no QC masks has none to record.
        # These are availability facts, never a replacement for the action mask.
        samples["_meta"]["slam_qc_counts"] = {
            side: {
                field: sum(
                    snapshot["slam_qc_counts"][side][field]
                    for snapshot in store._snapshots
                )
                for field in (
                    "diagnostics_unavailable_frames",
                    "hard_gate_anomaly_frames",
                )
            }
            for side in ("left", "right")
        }
    for meta in state_meta:
        key = meta["key"]
        samples["state"][key] = torch.cat(state_chunks[key], dim=0).contiguous()
        samples["state_valid_mask"][key] = torch.cat(
            state_masks[key], dim=0
        ).contiguous()
    for meta in action_meta:
        key = meta["key"]
        samples["action"][key] = torch.cat(action_chunks[key], dim=0).contiguous()
        samples["action_valid_mask"][key] = (
            torch.cat(action_masks[key], dim=0).to(dtype=torch.bool).contiguous()
        )
    return samples


def compute_lingbot_relative_stats_for_store(
    store,
    shape_meta: Dict[str, Any],
    action_size: int,
    action_transform: Dict[str, Any],
    action_valid_mask_builder,
    *,
    sample_stride: int = 1,
    stats_sampling: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute a dataset_stats.json-compatible shard for one LeRobot root.

    Provenance:
        Extracted from archived NOE source::compute_lingbot_relative_stats_for_store; see
        module provenance (F035).
    """

    samples = collect_lingbot_relative_samples_for_store(
        store,
        shape_meta,
        action_size,
        action_transform,
        action_valid_mask_builder,
        sample_stride=sample_stride,
        stats_sampling=stats_sampling,
    )
    stats: Dict[str, Any] = {
        key: value
        for key, value in samples.items()
        if key not in {"state", "action", "action_valid_mask", "state_valid_mask"}
    }
    stats["state"] = defaultdict(dict)
    stats["action"] = defaultdict(dict)
    stats["_meta"] = dict(samples["_meta"])
    stats["_meta"]["source"] = _stats_source_label(action_transform, "action_transform")
    for meta in shape_meta["state"]:
        key = meta["key"]
        stats["state"][key] = _stats_from_chunks(
            [samples["state"][key]], masks=[samples["state_valid_mask"][key]]
        )
    for meta in shape_meta["action"]:
        key = meta["key"]
        stats["action"][key] = _stats_from_chunks(
            [samples["action"][key]],
            masks=[samples["action_valid_mask"][key]],
        )
    return stats
