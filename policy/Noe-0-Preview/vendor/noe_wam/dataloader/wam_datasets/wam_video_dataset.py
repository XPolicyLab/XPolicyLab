"""Video-centric LeRobot dataset for internal integration FastWAM training.

Provenance:
    Internal source: archived NOE extraction (F039).
    Source SHA256: c4c905448e03941469c7f19a50058f06c4e8206247c953e7290ac2830eed4aba.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F039 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
import tempfile
import time
from array import array
from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torchvision.transforms.functional as TF
from filelock import FileLock
from torch.utils.data import get_worker_info

from .text_cache import T5TextEmbeddingCache, resolve_t5_override
from .wam_action_transform import (
    RAW_ACTION_TRANSFORM,
    action_transform_type,
    apply_action_transform_with_mask,
    build_state_valid_mask,
    compute_lingbot_relative_stats_for_store,
    first_frame_position_anchor,
    is_absolute_eef_transform,
    merge_dataset_stats,
    normalize_action_transform_config,
    position_anchor_dims,
    read_first_frame_rows,
    resolve_position_anchor,
    resolve_stats_sampling_config,
    resolve_store_stats_path,
    subtract_position_anchor,
    uses_pooled_action_stats,
)
from .wam_processor import (
    WAMProcessor,
    _meta_indices,
    _select_last_dim,
    load_dataset_stats_from_json,
    load_or_materialize_dataset_stats,
    save_dataset_stats_to_json,
)
from .wam_video_augmentation import WAMVideoColorJitter
from .wam_video_c2r import WAMVideoC2RAugmentation
from .wam_video_geometry import WAMVideoGeometryAugmentation
from .wam_video_space_aug import WAMSpaceAugmentation

logger = logging.getLogger(__name__)

# Episodes whose first-frame position anchor one dataset copy keeps in memory.
FIRST_FRAME_ANCHOR_CACHE_SIZE = 4096
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


SLAM_EPISODE_VALIDITY_SEMANTICS = "slam_episode_cumulative_v1"


def action_validity_semantics(config: dict[str, Any]) -> str | None:
    """Retain the source ``action_validity_semantics`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::action_validity_semantics; see module provenance
        (F039).
    """
    if not bool(config.get("enabled", False)):
        return None
    columns = [str(rule.get("column", "")) for rule in config.get("rules", [])]
    if any(column.startswith("slam_hard_gate_valid_mask.") for column in columns):
        raise ValueError("SLAM action validity is not part of Noe-0-Preview")
    if any(column.startswith("slam_diagnostics_valid_mask.") for column in columns):
        return SLAM_EPISODE_VALIDITY_SEMANTICS  # Legacy LeRobot asset identity.
    return None


def _env_flag(name: str, default: bool = False) -> bool:
    """Retain the source ``_env_flag`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_env_flag; see module provenance (F039).
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    return str(raw).strip().lower() in {"1", "true", "yes", "on"}


def _elapsed_since(start: float) -> float:
    """Retain the source ``_elapsed_since`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_elapsed_since; see module provenance (F039).
    """
    return max(time.perf_counter() - start, 0.0)


def _normalize_stats_metadata_value(value: Any) -> Any:
    """Retain the source ``_normalize_stats_metadata_value`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_normalize_stats_metadata_value; see module
        provenance (F039).
    """
    if torch.is_tensor(value):
        return _normalize_stats_metadata_value(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return _normalize_stats_metadata_value(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_stats_metadata_value(item)
            for key, item in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_normalize_stats_metadata_value(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(
        f"Unsupported action validity metadata value: {type(value).__name__}"
    )


def _normalize_action_validity_config(
    action_validity: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Retain the source ``_normalize_action_validity_config`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_normalize_action_validity_config; see module
        provenance (F039).
    """
    normalized = _normalize_stats_metadata_value(action_validity or {})
    if not isinstance(normalized, dict):
        raise TypeError("action_validity must be a mapping.")

    rules = []
    raw_rules = normalized.get("rules", []) or []
    if not isinstance(raw_rules, list):
        raise TypeError("action_validity.rules must be a list.")
    for raw_rule in raw_rules:
        if not isinstance(raw_rule, dict):
            raise TypeError("Each action_validity rule must be a mapping.")
        rule = dict(raw_rule)
        rule["column"] = str(rule["column"])
        raw_dims = rule.get("raw_dims", []) or []
        if not isinstance(raw_dims, list):
            raise TypeError("action_validity rule raw_dims must be a list.")
        rule["raw_dims"] = sorted({int(dim) for dim in raw_dims})
        rule["required"] = bool(rule.get("required", True))
        rules.append(rule)

    rules.sort(key=lambda rule: json.dumps(rule, sort_keys=True, separators=(",", ":")))
    normalized["enabled"] = bool(normalized.get("enabled", False))
    normalized["zero_invalid_actions"] = bool(
        normalized.get("zero_invalid_actions", True)
    )
    normalized["rules"] = rules
    return normalized


def _action_validity_stats_meta(
    action_validity: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Retain the source ``_action_validity_stats_meta`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_action_validity_stats_meta; see module
        provenance (F039).
    """
    normalized = _normalize_action_validity_config(action_validity)
    semantics = action_validity_semantics(normalized)
    payload_config = (
        {"config": normalized, "mask_semantics": semantics} if semantics else normalized
    )
    payload = json.dumps(
        payload_config, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return {
        "schema_version": (2 if semantics == SLAM_EPISODE_VALIDITY_SEMANTICS else 3)
        if semantics
        else 1,
        "config": normalized,
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def _stats_action_validity_matches(
    stats: Dict[str, Any], action_validity: Optional[Dict[str, Any]]
) -> bool:
    """Retain the source ``_stats_action_validity_matches`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_stats_action_validity_matches; see module
        provenance (F039).
    """
    metadata = stats.get("_meta")
    if not isinstance(metadata, dict):
        return False
    cached = metadata.get("action_validity")
    if not isinstance(cached, dict):
        return False
    try:
        cached_meta = _action_validity_stats_meta(cached.get("config"))
        current_meta = _action_validity_stats_meta(action_validity)
    except (KeyError, TypeError, ValueError):
        return False
    return (
        cached.get("schema_version")
        == cached_meta["schema_version"]
        == current_meta["schema_version"]
        and cached.get("sha256") == cached_meta["sha256"] == current_meta["sha256"]
    )


def _stats_sampling_matches(
    stats: Dict[str, Any], stats_sampling: Dict[str, Any]
) -> bool:
    """Retain the source ``_stats_sampling_matches`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_stats_sampling_matches; see module
        provenance (F039).
    """
    metadata = stats.get("_meta")
    if not isinstance(metadata, dict):
        return False
    try:
        expected = resolve_stats_sampling_config({"stats_sampling": stats_sampling})
    except ValueError:
        return False
    cached = metadata.get("stats_sampling")
    if not isinstance(cached, dict):
        # Legacy stride-only caches stored only ``sample_stride``.
        if expected.get("method") != "stride":
            return False
        try:
            return int(metadata.get("sample_stride")) == int(expected["stride"])
        except (TypeError, ValueError):
            return False

    if str(cached.get("method", "")).lower() != expected["method"]:
        return False
    if expected["method"] == "stride":
        try:
            return int(cached.get("stride")) == int(expected["stride"])
        except (TypeError, ValueError):
            return False
    try:
        return (
            int(cached.get("sample_count")) == int(expected["sample_count"])
            and int(cached.get("min_sample_count")) == int(expected["min_sample_count"])
            and int(cached.get("seed", 0)) == int(expected.get("seed", 0))
        )
    except (TypeError, ValueError):
        return False


def _relative_stats_transform_identity(
    action_transform: Dict[str, Any],
) -> Dict[str, Any]:
    """Return the action-transform fields that affect relative stats values.

    Provenance:
        Extracted from archived NOE source::_relative_stats_transform_identity; see
        module provenance (F039).
    """
    normalized = _normalize_stats_metadata_value(action_transform)
    if not isinstance(normalized, dict):
        raise TypeError("action_transform must be a mapping.")
    # This flag controls whether a missing cache may be rebuilt; it does not
    # change the values represented by an already materialized cache.
    for key in (
        "compute_stats_if_missing",
        "stats_compute_processes",
        "stats_compute_workers",
    ):
        normalized.pop(key, None)
    return normalized


def _stats_relative_transform_matches(
    stats: Dict[str, Any], action_transform: Dict[str, Any]
) -> bool:
    """Retain the source ``_stats_relative_transform_matches`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_stats_relative_transform_matches; see module
        provenance (F039).
    """
    metadata = stats.get("_meta")
    if not isinstance(metadata, dict):
        return False
    cached = metadata.get("action_transform")
    if not isinstance(cached, dict):
        return False
    try:
        expected = _relative_stats_transform_identity(action_transform)
        actual = _relative_stats_transform_identity(cached)
    except (TypeError, ValueError):
        return False
    return actual == expected


def _save_dataset_stats_atomically(stats: Dict[str, Any], cache_path: Path) -> None:
    """Retain the source ``_save_dataset_stats_atomically`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_save_dataset_stats_atomically; see module
        provenance (F039).
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_path.parent,
            prefix=f".{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        save_dataset_stats_to_json(stats, str(temp_path))
        os.replace(temp_path, cache_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def _save_json_atomically(payload: Dict[str, Any], output_path: Path) -> None:
    """Atomically write JSON with a writer-local temporary path.

    Provenance:
        Extracted from archived NOE source::_save_json_atomically; see module provenance
        (F039).
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
            encoding="utf-8",
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(payload, temp_file, ensure_ascii=False, indent=2)
        os.replace(temp_path, output_path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def build_structural_valid_mask(ep, indices, meta, raw_dim):
    """Hardware availability is independent of QC and temporal padding.

    Provenance:
        Extracted from archived NOE source::build_structural_valid_mask; see module
        provenance (F039).
    """
    if "structural_valid_mask.left" not in ep.columns:
        return None
    if raw_dim != 16:
        raise ValueError("Lance structural availability requires native EEF16")
    rows = np.asarray(indices, dtype=np.int64)
    sides = [
        ep[f"structural_valid_mask.{side}"].to_numpy()[rows].astype(bool)
        for side in ("left", "right")
    ]
    raw = torch.from_numpy(np.stack(sides, axis=-1)).repeat_interleave(8, dim=-1)
    return _select_last_dim(raw, _meta_indices(meta))


def build_action_valid_mask(
    ep,
    action_indices: List[int],
    action_is_pad: torch.Tensor,
    action_meta: Dict[str, Any],
    raw_action_dim: int,
    action_validity: Optional[Dict[str, Any]],
) -> Optional[torch.Tensor]:
    """Build the configured per-channel validity mask without dataset state.

    Provenance:
        Adapted from archived NOE source::build_action_valid_mask; see module provenance
        (F039).
    """

    cfg = dict(action_validity or {})
    structural = build_structural_valid_mask(
        ep, action_indices, action_meta, raw_action_dim
    )
    if not bool(cfg.get("enabled", False)):
        if structural is None:
            return None
        return (structural & (~action_is_pad).unsqueeze(-1)).float()
    indices = _meta_indices(action_meta)
    if indices is None:
        expected_dim = int(action_meta.get("shape", raw_action_dim))
        if expected_dim != raw_action_dim:
            raise ValueError(
                f"shape_meta declares shape={expected_dim} but raw dim is {raw_action_dim}; "
                "set indices explicitly."
            )
        selected_raw_dims = list(range(raw_action_dim))
    else:
        selected_raw_dims = [int(dim) for dim in indices]
        if (
            not selected_raw_dims
            or min(selected_raw_dims) < 0
            or max(selected_raw_dims) >= raw_action_dim
        ):
            raise ValueError(
                f"shape_meta indices {selected_raw_dims} are invalid for raw dim {raw_action_dim}."
            )
        expected_dim = int(action_meta.get("shape", len(selected_raw_dims)))
        if expected_dim != len(selected_raw_dims):
            raise ValueError(
                f"shape_meta shape={expected_dim} does not match len(indices)={len(selected_raw_dims)}."
            )
    raw_dim_to_output_dim = {
        raw_dim: output_dim for output_dim, raw_dim in enumerate(selected_raw_dims)
    }
    mask = torch.ones((len(action_indices), len(selected_raw_dims)), dtype=torch.bool)
    rules = cfg.get("rules", []) or []
    if not rules:
        raise ValueError(
            "datasets.vla_data.action_validity.enabled=true requires non-empty rules."
        )
    for rule in rules:
        column = str(rule["column"])
        if column not in ep.columns:
            if bool(rule.get("required", True)):
                raise KeyError(
                    f"Required action validity column {column} is missing from parquet."
                )
            continue
        output_dims = [
            raw_dim_to_output_dim[int(raw_dim)]
            for raw_dim in rule.get("raw_dims", [])
            if int(raw_dim) in raw_dim_to_output_dim
        ]
        if not output_dims:
            continue
        # SLAM tracking cannot recover within an episode after its first failure.
        # Read the prefix from frame zero, including failures before this chunk.
        if column.startswith(
            ("slam_diagnostics_valid_mask.", "slam_hard_gate_valid_mask.")
        ):
            episode_values = np.asarray(ep[column].tolist())
            if episode_values.ndim != 1 or episode_values.shape[0] != len(ep):
                raise ValueError(
                    f"Action validity column {column} must yield [{len(ep)}] scalar values, "
                    f"got shape {episode_values.shape}."
                )
            try:
                episode_valid = np.asarray(episode_values.astype(np.float32) > 0.5)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Action validity column {column} is not numeric/bool."
                ) from exc
            values = np.logical_and.accumulate(episode_valid)[action_indices]
        else:
            values = np.asarray(ep.iloc[action_indices][column].tolist())
        if values.ndim != 1 or values.shape[0] != len(action_indices):
            raise ValueError(
                f"Action validity column {column} must yield [{len(action_indices)}] scalar values, "
                f"got shape {values.shape}."
            )
        try:
            valid = torch.as_tensor(values.astype(np.float32)) > 0.5
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Action validity column {column} is not numeric/bool."
            ) from exc
        mask[:, output_dims] &= valid.unsqueeze(-1)
    if structural is not None:
        mask &= structural
    mask &= (~action_is_pad).unsqueeze(-1)
    return mask.to(torch.float32)


def resolve_zero_action_loss_on_invalid_chunk(ds_cfg) -> bool:
    """Resolve the training loss switch and reject obsolete sampler switches.

    Provenance:
        Extracted from archived NOE source::resolve_zero_action_loss_on_invalid_chunk;
        see module provenance (F039).
    """
    obsolete = (
        "skip_invalid_action_chunks",
        "max_invalid_action_retries",
    )
    present = [key for key in obsolete if key in ds_cfg]
    if present:
        raise ValueError(
            "Removed datasets.vla_data setting(s): "
            + ", ".join(present)
            + "; use zero_action_loss_on_invalid_chunk instead."
        )
    return bool(ds_cfg.get("zero_action_loss_on_invalid_chunk", True))


def validate_action_loss_video_config(ds_cfg, framework_cfg=None) -> bool:
    """Require a video objective when chunk-level action loss can be suppressed.

    Provenance:
        Extracted from archived NOE source::validate_action_loss_video_config; see module
        provenance (F039).
    """
    enabled = resolve_zero_action_loss_on_invalid_chunk(ds_cfg)
    if (
        enabled
        and framework_cfg
        and not bool(framework_cfg.get("enable_video_prediction", True))
    ):
        raise ValueError(
            "datasets.vla_data.zero_action_loss_on_invalid_chunk=true requires "
            "framework.fastwam.enable_video_prediction=true; disable the new "
            "switch for action-only training."
        )
    return enabled


def _load_subtask_annotation(
    subtask_dir: Path, episode_uuid: str, cache: Dict[str, Optional[dict]]
) -> Optional[dict]:
    """Load and cache ``{subtask_dir}/{uuid}.json`` (LingBot-VA subtask sidecar).

    Provenance:
        Extracted from archived NOE source::_load_subtask_annotation; see module
        provenance (F039).
    """
    if episode_uuid in cache:
        return cache[episode_uuid]
    annotation: Optional[dict] = None
    if episode_uuid:
        path = subtask_dir / f"{episode_uuid}.json"
        if path.is_file():
            try:
                annotation = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Failed to read subtask annotation %s: %s", path, exc)
                annotation = None
    cache[episode_uuid] = annotation
    return annotation


def resolve_english_instruction(
    subtask_dir: Path, episode_meta: dict, cache: Dict[str, Optional[dict]]
) -> str:
    """Resolve the global instruction while preserving the legacy string API.

    Provenance:
        Extracted from archived NOE source::resolve_english_instruction; see module
        provenance (F039).
    """
    return resolve_instruction_with_source(subtask_dir, episode_meta, cache)["text"]


def _nonempty_text(value: Any) -> Optional[str]:
    """Retain the source ``_nonempty_text`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_nonempty_text; see module provenance (F039).
    """
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def resolve_instruction_with_source(
    subtask_dir: Path, episode_meta: dict, cache: Dict[str, Optional[dict]]
) -> Dict[str, Any]:
    """Resolve one episode instruction and expose the exact enabled field.

    The priority is intentionally shared by training, text precompute, and the
    alignment audit:

    ``instruction_annotation_en -> task_annotation -> tasks[0]``.

    Provenance:
        Extracted from archived NOE source::resolve_instruction_with_source; see module
        provenance (F039).
    """
    episode_uuid = str(episode_meta.get("episode_uuid", "") or "")
    annotation = _load_subtask_annotation(subtask_dir, episode_uuid, cache)
    attempts = []
    sidecar_source = f"subtask/{episode_uuid}.json.instruction_annotation_en"
    if isinstance(annotation, dict):
        text = _nonempty_text(annotation.get("instruction_annotation_en"))
    else:
        text = None
    attempts.append({"source": sidecar_source, "enabled": text is not None})
    if text is not None:
        return {"text": text, "source": sidecar_source, "attempts": attempts}

    task_source = "meta/episodes.jsonl.task_annotation"
    text = _nonempty_text(episode_meta.get("task_annotation"))
    attempts.append({"source": task_source, "enabled": text is not None})
    if text is not None:
        return {"text": text, "source": task_source, "attempts": attempts}

    tasks_source = "meta/episodes.jsonl.tasks[0]"
    tasks = episode_meta.get("tasks")
    text = _nonempty_text(tasks[0]) if isinstance(tasks, list) and tasks else None
    attempts.append({"source": tasks_source, "enabled": text is not None})
    return {
        "text": text or "",
        "source": tasks_source if text is not None else None,
        "attempts": attempts,
    }


class _EpisodeParquetStore:
    """Lazy parquet episode loader for one LeRobot dataset directory.

    Provenance:
        Adapted from archived NOE source::_EpisodeParquetStore; see module provenance
        (F039).
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        max_cached_episodes: int = 16,
        allowed_episode_ids: Optional[Sequence[int]] = None,
    ):
        """Retain the source ``_EpisodeParquetStore.__init__`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::_EpisodeParquetStore.__init__; see module
            provenance (F039).
        """
        self.root = Path(root)
        self.max_cached_episodes = max(int(max_cached_episodes), 0)
        self.info = json.loads(
            (self.root / "meta" / "info.json").read_text(encoding="utf-8")
        )
        self.tasks = {}
        task_file = self.root / "meta" / "tasks.jsonl"
        if task_file.exists():
            with task_file.open("r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        self.tasks[int(row["task_index"])] = row["task"]

        self.episodes = []
        with (self.root / "meta" / "episodes.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.episodes.append(json.loads(line))
        if allowed_episode_ids is not None:
            expected = {int(value) for value in allowed_episode_ids}
            self.episodes = [
                episode
                for episode in self.episodes
                if int(episode["episode_index"]) in expected
            ]
            actual = {int(episode["episode_index"]) for episode in self.episodes}
            if actual != expected:
                raise ValueError(
                    f"Frozen episode IDs for {self.root.name} differ from physical metadata: "
                    f"missing={sorted(expected - actual)}"
                )
        self._episode_by_index = {int(ep["episode_index"]): ep for ep in self.episodes}
        self._subtask_dir = self.root / "subtask"
        self._subtask_cache: Dict[str, Optional[dict]] = {}
        self._cache: OrderedDict[int, Any] = OrderedDict()

    @property
    def num_episodes(self) -> int:
        """Retain the source ``_EpisodeParquetStore.num_episodes`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_EpisodeParquetStore.num_episodes; see module
            provenance (F039).
        """
        return len(self.episodes)

    def _episode_chunk(self, episode_index: int) -> int:
        """Retain the source ``_EpisodeParquetStore._episode_chunk`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_EpisodeParquetStore._episode_chunk; see
            module provenance (F039).
        """
        return int(episode_index) // int(self.info.get("chunks_size", 1000))

    def parquet_path(self, episode_index: int) -> Path:
        """Retain the source ``_EpisodeParquetStore.parquet_path`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_EpisodeParquetStore.parquet_path; see module
            provenance (F039).
        """
        chunk = self._episode_chunk(episode_index)
        return (
            self.root
            / "data"
            / f"chunk-{chunk:03d}"
            / f"episode_{episode_index:06d}.parquet"
        )

    def video_path(self, episode_index: int, video_key: str) -> Path:
        """Retain the source ``_EpisodeParquetStore.video_path`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_EpisodeParquetStore.video_path; see module
            provenance (F039).
        """
        chunk = self._episode_chunk(episode_index)
        return (
            self.root
            / "videos"
            / f"chunk-{chunk:03d}"
            / video_key
            / f"episode_{episode_index:06d}.mp4"
        )

    def get_episode_data(self, local_episode_idx: int):
        """Retain the source ``_EpisodeParquetStore.get_episode_data`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_EpisodeParquetStore.get_episode_data; see
            module provenance (F039).
        """
        episode_index = int(self.episodes[local_episode_idx]["episode_index"])
        if episode_index in self._cache:
            episode_data = self._cache.pop(episode_index)
            self._cache[episode_index] = episode_data
            return episode_data

        import pandas as pd

        episode_data = pd.read_parquet(self.parquet_path(episode_index))
        if self.max_cached_episodes > 0:
            self._cache[episode_index] = episode_data
            while len(self._cache) > self.max_cached_episodes:
                self._cache.popitem(last=False)
        return episode_data

    def task_for_row(self, row) -> str:
        """Retain the source ``_EpisodeParquetStore.task_for_row`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_EpisodeParquetStore.task_for_row; see module
            provenance (F039).
        """
        task_idx = int(row.get("task_index", 0))
        if task_idx in self.tasks:
            return self.tasks[task_idx]
        ep_idx = int(row.get("episode_index", 0))
        for ep in self.episodes:
            if int(ep["episode_index"]) == ep_idx and ep.get("tasks"):
                return ep["tasks"][0]
        return ""

    def english_instruction_for_row(self, row) -> str:
        """English instruction for a row, matching LingBot-VA field resolution.

        Provenance:
            Extracted from
            archived NOE source::_EpisodeParquetStore.english_instruction_for_row; see module
            provenance (F039).
        """
        return self.instruction_resolution_for_row(row)["text"]

    def instruction_resolution_for_row(self, row) -> Dict[str, Any]:
        """Global instruction plus exact source/attempt metadata for one row.

        Provenance:
            Extracted from
            archived NOE source::_EpisodeParquetStore.instruction_resolution_for_row; see
            module provenance (F039).
        """
        ep_idx = int(row.get("episode_index", 0))
        episode_meta = self._episode_by_index.get(ep_idx)
        if episode_meta is None:
            return {"text": "", "source": None, "attempts": []}
        return resolve_instruction_with_source(
            self._subtask_dir, episode_meta, self._subtask_cache
        )

    def clear_cache(self):
        """Retain the source ``_EpisodeParquetStore.clear_cache`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_EpisodeParquetStore.clear_cache; see module
            provenance (F039).
        """
        self._cache.clear()


class _MultiDatasetIndex:
    """Compact global-frame index over multiple LeRobot datasets.

    Provenance:
        Adapted from archived NOE source::_MultiDatasetIndex; see module provenance
        (F039).
    """

    def __init__(
        self,
        stores: List[_EpisodeParquetStore],
        obs_size: int,
        val_set_proportion: float,
        is_training_set: bool,
        global_sample_stride: int = 1,
        sample_start_frame_margin: int = 0,
        sample_end_frame_margin: int = 0,
        split_unit: str = "episode",
        val_episode_count: Optional[int] = None,
        validation_seed: int = 42,
        validation_groups: Optional[Sequence[str]] = None,
        store_group_names: Optional[Sequence[Optional[str]]] = None,
        min_val_episodes_per_root: int = 0,
        episode_selection_strategy: str = "global_hash",
    ):
        """Retain the source ``_MultiDatasetIndex.__init__`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::_MultiDatasetIndex.__init__; see module
            provenance (F039).
        """
        self.stores = stores
        self.stride = max(int(global_sample_stride), 1)
        self.sample_start_frame_margin = int(sample_start_frame_margin)
        self.sample_end_frame_margin = int(sample_end_frame_margin)
        if self.sample_start_frame_margin < 0:
            raise ValueError("sample_start_frame_margin must be non-negative.")
        if self.sample_end_frame_margin < 0:
            raise ValueError("sample_end_frame_margin must be non-negative.")
        self._episode_ends = array("Q")
        self._store_indices = array("I")
        self._local_episode_indices = array("I")
        self.split_unit = str(split_unit or "episode")
        self.split_manifest: Dict[str, Any] = {}

        if self.split_unit != "episode":
            raise ValueError("Noe-0-Preview requires validation.split_unit=episode")
        self._build_episode_split_index(
            val_set_proportion=float(val_set_proportion),
            val_episode_count=val_episode_count,
            is_training_set=bool(is_training_set),
            validation_seed=int(validation_seed),
            validation_groups=validation_groups,
            store_group_names=store_group_names,
            min_val_episodes_per_root=int(min_val_episodes_per_root),
            episode_selection_strategy=str(episode_selection_strategy),
        )

    def _candidate_count(self, episode_meta: Mapping[str, Any]) -> int:
        """Retain the source ``_MultiDatasetIndex._candidate_count`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_MultiDatasetIndex._candidate_count; see
            module provenance (F039).
        """
        episode_length = max(int(episode_meta["length"]), 0)
        return max(
            episode_length
            - self.sample_start_frame_margin
            - self.sample_end_frame_margin,
            0,
        )

    @staticmethod
    def _store_identity(store: _EpisodeParquetStore, store_idx: int) -> str:
        """Retain the source ``_MultiDatasetIndex._store_identity`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_MultiDatasetIndex._store_identity; see
            module provenance (F039).
        """
        return str(
            getattr(
                store,
                "source_root",
                getattr(store, "root", getattr(store, "name", store_idx)),
            )
        )

    @staticmethod
    def _episode_order_key(
        seed: int, store_identity: str, store_idx: int, local_ep_idx: int
    ) -> str:
        """Retain the source ``_MultiDatasetIndex._episode_order_key`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_MultiDatasetIndex._episode_order_key; see
            module provenance (F039).
        """
        raw = f"{seed}:{store_identity}:{store_idx}:{local_ep_idx}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _build_episode_split_index(
        self,
        *,
        val_set_proportion: float,
        val_episode_count: Optional[int],
        is_training_set: bool,
        validation_seed: int,
        validation_groups: Optional[Sequence[str]],
        store_group_names: Optional[Sequence[Optional[str]]],
        min_val_episodes_per_root: int,
        episode_selection_strategy: str,
    ) -> None:
        """Retain the source ``_MultiDatasetIndex._build_episode_split_index`` implementation with documented adaptations.

        Provenance:
            Extracted from
            archived NOE source::_MultiDatasetIndex._build_episode_split_index; see module
            provenance (F039).
        """
        if val_episode_count is not None and int(val_episode_count) < 0:
            raise ValueError("val_episode_count must be non-negative.")
        if not 0.0 <= float(val_set_proportion) <= 1.0:
            raise ValueError("val_set_proportion must be in [0, 1].")
        if min_val_episodes_per_root < 0:
            raise ValueError("min_val_episodes_per_root must be non-negative.")
        if episode_selection_strategy not in {"global_hash", "per_root_numpy"}:
            raise ValueError(
                "episode_selection_strategy must be 'global_hash' or "
                f"'per_root_numpy', got {episode_selection_strategy!r}."
            )
        if store_group_names is not None and len(store_group_names) != len(self.stores):
            raise ValueError(
                "store_group_names must match the number of FastWAM dataset stores."
            )

        allowed_groups = (
            {str(group) for group in validation_groups}
            if validation_groups is not None
            else None
        )
        records = []
        eligible_records = []
        for store_idx, store in enumerate(self.stores):
            group = (
                None if store_group_names is None else store_group_names[int(store_idx)]
            )
            root = self._store_identity(store, store_idx)
            for local_ep_idx, ep in enumerate(store.episodes):
                candidate_count = self._candidate_count(ep)
                record = {
                    "store_idx": int(store_idx),
                    "local_episode_idx": int(local_ep_idx),
                    "candidate_count": int(candidate_count),
                    "group": None if group is None else str(group),
                    "root": root,
                }
                records.append(record)
                if candidate_count <= 0:
                    continue
                if allowed_groups is not None and record["group"] not in allowed_groups:
                    continue
                eligible_records.append(record)

        selected_val = []
        selected_ids = set()
        if episode_selection_strategy == "per_root_numpy":
            if val_episode_count not in (None, 0):
                raise ValueError(
                    "per_root_numpy episode selection supports ratio, not "
                    "val_episode_count."
                )
            by_store: Dict[int, List[Dict[str, Any]]] = {}
            for record in eligible_records:
                by_store.setdefault(int(record["store_idx"]), []).append(record)
            for store_idx in sorted(by_store):
                store_records = by_store[store_idx]
                shuffled_indices = np.arange(len(store_records))
                np.random.default_rng(validation_seed).shuffle(shuffled_indices)
                val_count = len(store_records) - int(
                    len(store_records) * (1.0 - val_set_proportion)
                )
                val_count = min(
                    max(val_count, min_val_episodes_per_root), len(store_records)
                )
                for index in shuffled_indices[len(store_records) - val_count :]:
                    record = store_records[int(index)]
                    record_id = (
                        int(record["store_idx"]),
                        int(record["local_episode_idx"]),
                    )
                    selected_ids.add(record_id)
                    selected_val.append(record)
            target_val_episodes = len(selected_val)
        else:
            if val_episode_count is not None and int(val_episode_count) > 0:
                target_val_episodes = min(int(val_episode_count), len(eligible_records))
            elif val_set_proportion > 0.0:
                target_val_episodes = int(
                    round(len(eligible_records) * val_set_proportion)
                )
                if target_val_episodes == 0 and eligible_records:
                    target_val_episodes = 1
                target_val_episodes = min(target_val_episodes, len(eligible_records))
            else:
                target_val_episodes = 0

            ordered_eligible = sorted(
                eligible_records,
                key=lambda record: self._episode_order_key(
                    validation_seed,
                    str(record["root"]),
                    int(record["store_idx"]),
                    int(record["local_episode_idx"]),
                ),
            )
            if target_val_episodes > 0 and min_val_episodes_per_root > 0:
                by_root: Dict[str, List[Dict[str, Any]]] = {}
                for record in ordered_eligible:
                    by_root.setdefault(str(record["root"]), []).append(record)
                for root in sorted(by_root):
                    for record in by_root[root][:min_val_episodes_per_root]:
                        record_id = (
                            int(record["store_idx"]),
                            int(record["local_episode_idx"]),
                        )
                        if record_id in selected_ids:
                            continue
                        selected_ids.add(record_id)
                        selected_val.append(record)
            for record in ordered_eligible:
                if len(selected_val) >= target_val_episodes:
                    break
                record_id = (
                    int(record["store_idx"]),
                    int(record["local_episode_idx"]),
                )
                if record_id in selected_ids:
                    continue
                selected_ids.add(record_id)
                selected_val.append(record)

        selected_val_ids = {
            (int(record["store_idx"]), int(record["local_episode_idx"]))
            for record in selected_val
        }
        total_count = 0
        selected_count = 0
        split_name = "train" if is_training_set else "validation"
        for record in records:
            record_id = (int(record["store_idx"]), int(record["local_episode_idx"]))
            use_episode = (
                record_id not in selected_val_ids
                if is_training_set
                else record_id in selected_val_ids
            )
            if not use_episode:
                continue
            candidate_count = int(record["candidate_count"])
            if candidate_count <= 0:
                continue
            total_count += candidate_count
            selected_count += 1
            self._episode_ends.append(total_count)
            self._store_indices.append(int(record["store_idx"]))
            self._local_episode_indices.append(int(record["local_episode_idx"]))

        self.split_start, self.split_end = 0, total_count
        self._sample_count = (total_count + self.stride - 1) // self.stride
        self.split_manifest = {
            "split_unit": "episode",
            "split": split_name,
            "seed": int(validation_seed),
            "episode_selection_strategy": episode_selection_strategy,
            "validation_groups": sorted(allowed_groups)
            if allowed_groups is not None
            else None,
            "target_val_episodes": int(target_val_episodes),
            "selected_episode_count": int(selected_count),
            "sample_count": int(self._sample_count),
            "candidate_starts": int(total_count),
            "val_episodes": [
                {
                    "root": str(record["root"]),
                    "group": record["group"],
                    "store_idx": int(record["store_idx"]),
                    "local_episode_idx": int(record["local_episode_idx"]),
                    "candidate_count": int(record["candidate_count"]),
                }
                for record in sorted(
                    selected_val,
                    key=lambda item: (
                        str(item["root"]),
                        int(item["local_episode_idx"]),
                    ),
                )
            ],
        }

    def __len__(self) -> int:
        """Retain the source ``_MultiDatasetIndex.__len__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_MultiDatasetIndex.__len__; see module
            provenance (F039).
        """
        return self._sample_count

    def __getitem__(self, idx: int) -> tuple[_EpisodeParquetStore, int, int]:
        """Retain the source ``_MultiDatasetIndex.__getitem__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::_MultiDatasetIndex.__getitem__; see module
            provenance (F039).
        """
        idx = int(idx)
        if idx < 0:
            idx += self._sample_count
        if idx < 0 or idx >= self._sample_count:
            raise IndexError(idx)

        flat_idx = self.split_start + idx * self.stride
        episode_pos = bisect_right(self._episode_ends, flat_idx)
        episode_start = 0 if episode_pos == 0 else self._episode_ends[episode_pos - 1]
        store_idx = self._store_indices[episode_pos]
        local_ep_idx = self._local_episode_indices[episode_pos]
        store = self.stores[store_idx]
        offset = int(flat_idx - episode_start)
        return store, int(local_ep_idx), int(self.sample_start_frame_margin + offset)


def _load_video_frames_pyav(video_path: Path, frame_indices: List[int]) -> torch.Tensor:
    """Retain the source ``_load_video_frames_pyav`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_load_video_frames_pyav; see module
        provenance (F039).
    """
    import av

    container = av.open(str(video_path))
    try:
        max_idx = max(frame_indices) if frame_indices else 0
        frames = []
        for i, frame in enumerate(container.decode(video=0)):
            if i > max_idx:
                break
            if i in frame_indices:
                arr = frame.to_ndarray(format="rgb24")
                frames.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
        if len(frames) < len(frame_indices):
            if not frames:
                raise RuntimeError(f"No frames decoded from {video_path}")
            while len(frames) < len(frame_indices):
                frames.append(frames[-1].clone())
        return torch.stack(frames, dim=0)
    finally:
        container.close()


def _pyav_stream_fps(stream: Any) -> float:
    """Retain the source ``_pyav_stream_fps`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_pyav_stream_fps; see module provenance
        (F039).
    """
    rate = (
        stream.average_rate or stream.base_rate or getattr(stream, "guessed_rate", None)
    )
    if rate:
        return float(rate)
    return 30.0


def _pyav_frame_index(frame: Any, stream: Any, fps: float) -> Optional[int]:
    """Retain the source ``_pyav_frame_index`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_pyav_frame_index; see module provenance
        (F039).
    """
    if frame.pts is None:
        return None
    return int(round(float(frame.pts * stream.time_base) * fps))


def _load_video_frames_pyav_seek(
    video_path: Path, frame_indices: List[int]
) -> torch.Tensor:
    """Load frames with PyAV random seek before decoding the target window.

    The legacy ``pyav`` backend decodes from frame 0 to ``max(frame_indices)``.
    For late windows in long episodes this can mean scanning thousands of
    frames per sample.  This backend seeks to the keyframe immediately before
    the first requested frame and then decodes only the short target window.

    If timestamp-derived frame indices are unavailable or do not cover the
    requested window, fall back to the legacy sequential path for correctness.

    Provenance:
        Extracted from archived NOE source::_load_video_frames_pyav_seek; see module
        provenance (F039).
    """
    import av

    if not frame_indices:
        return _load_video_frames_pyav(video_path, frame_indices)

    wanted = [int(i) for i in frame_indices]
    wanted_set = set(wanted)
    min_idx = min(wanted_set)
    max_idx = max(wanted_set)

    container = av.open(str(video_path))
    try:
        stream = container.streams.video[0]
        fps = _pyav_stream_fps(stream)
        seek_idx = max(min_idx - 2, 0)
        seek_offset = int((seek_idx / fps) / float(stream.time_base))
        container.seek(seek_offset, stream=stream, any_frame=False, backward=True)

        selected: Dict[int, torch.Tensor] = {}
        for frame in container.decode(stream):
            frame_idx = _pyav_frame_index(frame, stream, fps)
            if frame_idx is None:
                continue
            if frame_idx > max_idx:
                break
            if frame_idx in wanted_set and frame_idx not in selected:
                arr = frame.to_ndarray(format="rgb24")
                selected[frame_idx] = (
                    torch.from_numpy(arr).permute(2, 0, 1).contiguous()
                )
    finally:
        container.close()

    if not selected or not wanted_set.issubset(selected.keys()):
        return _load_video_frames_pyav(video_path, frame_indices)

    frames = [selected[idx].clone() for idx in wanted]
    return torch.stack(frames, dim=0)


def _load_video_frames(
    video_path: Path, frame_indices: List[int], backend: str
) -> torch.Tensor:
    """Retain the source ``_load_video_frames`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::_load_video_frames; see module provenance
        (F039).
    """
    if backend == "pyav":
        return _load_video_frames_pyav(video_path, frame_indices)
    if backend in {"pyav_seek", "pyav-seek"}:
        return _load_video_frames_pyav_seek(video_path, frame_indices)
    raise ValueError(f"Unsupported video backend: {backend}")


def _resize_smallest_side(video: torch.Tensor, img_h: int, img_w: int) -> torch.Tensor:
    """Retain the source ``_resize_smallest_side`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_resize_smallest_side; see module provenance
        (F039).
    """
    _, _, orig_h, orig_w = video.shape
    ratio = max(float(img_h) / float(orig_h), float(img_w) / float(orig_w))
    target = [
        max(int(round(orig_h * ratio)), img_h),
        max(int(round(orig_w * ratio)), img_w),
    ]
    return TF.resize(
        video, target, interpolation=TF.InterpolationMode.BICUBIC, antialias=True
    )


def _center_crop(video: torch.Tensor, img_h: int, img_w: int) -> torch.Tensor:
    """Retain the source ``_center_crop`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_center_crop; see module provenance (F039).
    """
    return TF.center_crop(video, [img_h, img_w])


def _normalize_to_neg1_pos1(video: torch.Tensor) -> torch.Tensor:
    """Retain the source ``_normalize_to_neg1_pos1`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::_normalize_to_neg1_pos1; see module
        provenance (F039).
    """
    v = video.to(torch.float32)
    if v.max() > 2.0:
        v = v / 255.0
    return TF.normalize(v, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])


def concat_camera_views(
    video: torch.Tensor | Sequence[torch.Tensor],
    mode: str = "horizontal",
    *,
    camera_sizes: Sequence[Sequence[int]] | None = None,
) -> torch.Tensor:
    """Concatenate stacked per-camera video into a single view.

    Args:
        video: Per-camera ``[T, C, H, W]`` frames, as either a sequence or a
            stacked ``[num_cameras, T, C, H, W]`` tensor.
        mode: One of ``horizontal``, ``vertical`` or ``robotwin``.
        camera_sizes: Configured ``[(H, W), ...]`` sizes after each camera's
            initial resize. Required for ``robotwin`` and validated against
            ``video`` so training/evaluation use the dataset-configured layout.

    ``robotwin`` places the configured first (head) camera above a bottom row
    formed by the configured second/third (left/right wrist) cameras.

    Returns:
        ``[T, C, H, W]`` concatenated video.

    Provenance:
        Extracted from archived NOE source::concat_camera_views; see module provenance
        (F039).
    """
    frames = list(video)
    num_cameras = len(frames)

    if mode == "robotwin":
        if num_cameras != 3:
            raise ValueError(
                "`concat_multi_camera='robotwin'` requires exactly 3 cameras "
                f"(head, left_wrist, right_wrist), got {num_cameras}"
            )
        if camera_sizes is None or len(camera_sizes) != num_cameras:
            raise ValueError(
                "`concat_multi_camera='robotwin'` requires one configured size per "
                f"camera, got {None if camera_sizes is None else len(camera_sizes)}."
            )
        expected_sizes = [tuple(int(v) for v in size) for size in camera_sizes]
        actual_sizes = [tuple(int(v) for v in frame.shape[-2:]) for frame in frames]
        if actual_sizes != expected_sizes:
            raise ValueError(
                "RoboTwin camera frame sizes do not match configured shape_meta: "
                f"actual={actual_sizes}, configured={expected_sizes}."
            )
        cam_top, cam_left, cam_right = frames
        if cam_left.shape[-2] != cam_right.shape[-2]:
            raise ValueError(
                "RoboTwin wrist cameras must have the same configured height, got "
                f"{cam_left.shape[-2]} and {cam_right.shape[-2]}."
            )
        if cam_top.shape[-1] != cam_left.shape[-1] + cam_right.shape[-1]:
            raise ValueError(
                "RoboTwin head width must equal the combined wrist widths, got "
                f"{cam_top.shape[-1]} vs {cam_left.shape[-1]} + {cam_right.shape[-1]}."
            )
        bottom = torch.cat([cam_left, cam_right], dim=-1)
        return torch.cat([cam_top, bottom], dim=-2)

    if num_cameras == 1:
        return frames[0]

    if mode == "horizontal":
        return torch.cat(frames, dim=-1)
    if mode == "vertical":
        return torch.cat(frames, dim=-2)

    raise ValueError(
        f"Invalid concat_multi_camera: {mode}. "
        "Expected one of: horizontal, vertical, robotwin."
    )


class WAMVideoDataset(torch.utils.data.Dataset):
    """LeRobot LIBERO dataset wrapper returning FastWAM-style samples.

    Provenance:
        Adapted from archived NOE source::WAMVideoDataset; see module provenance (F039).
    """

    # Class defaults so instances built without __init__ (audit tools, tests)
    # keep the original video and prompt paths.
    color_jitter = WAMVideoColorJitter()
    prompt_format = "video_instruction"

    def __init__(
        self,
        dataset_dirs,
        shape_meta,
        num_frames=33,
        video_size=[224, 448],
        camera_key=None,
        text_embedding_cache_dir=None,
        t5_override: Optional[Dict[str, Any]] = None,
        context_len=128,
        pretrained_norm_stats=None,
        val_set_proportion=0.0,
        is_training_set=True,
        global_sample_stride=1,
        sample_start_frame_margin: int = 0,
        sample_end_frame_margin: int = 0,
        action_video_freq_ratio: int = 4,
        condition_history_frames: int = 1,
        condition_history_stride: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        zero_action_loss_on_invalid_chunk: bool = True,
        concat_multi_camera: str = "horizontal",
        override_instruction: Optional[str] = None,
        subtask_prob: float = 0.0,
        video_backend: str = "pyav",
        episode_cache_size: int = 16,
        processor_cfg: Optional[Dict[str, Any]] = None,
        action_validity: Optional[Dict[str, Any]] = None,
        action_transform: Optional[Dict[str, Any]] = None,
        dataset_groups: Optional[List[Dict[str, Any]]] = None,
        episode_ids_by_root: Optional[Mapping[str, Sequence[int]]] = None,
        split_unit: str = "episode",
        val_episode_count: Optional[int] = None,
        validation_seed: int = 42,
        validation_groups: Optional[Sequence[str]] = None,
        min_val_episodes_per_root: int = 0,
        episode_selection_strategy: str = "global_hash",
        color_jitter=None,
        c2r_augmentation=None,
        visual_augmentation=None,
        geometry=None,
        space_aug=None,
        prompt_format: str = "video_instruction",
    ):
        """Retain the source ``WAMVideoDataset.__init__`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::WAMVideoDataset.__init__; see module provenance
            (F039).
        """
        if prompt_format not in ("video_instruction", "raw"):
            raise ValueError("prompt_format must be video_instruction or raw")
        if prompt_format == "raw" and t5_override:
            raise ValueError("raw prompts cannot use t5_override")
        self.prompt_format = prompt_format
        self.color_jitter = WAMVideoColorJitter(color_jitter)
        self.c2r_augmentation = None
        if c2r_augmentation is not None and c2r_augmentation is not False:
            self.c2r_augmentation = WAMVideoC2RAugmentation(
                c2r_augmentation,
                color_jitter=color_jitter,
                shape_meta=shape_meta,
                concat_multi_camera=concat_multi_camera,
                video_size=video_size,
            )
        self.geometry = WAMVideoGeometryAugmentation(
            geometry, shape_meta=shape_meta, concat_multi_camera=concat_multi_camera
        )
        self.space_aug = WAMSpaceAugmentation(space_aug)
        visual_config = (
            {} if visual_augmentation in (None, False) else visual_augmentation
        )
        if not isinstance(visual_config, Mapping):
            raise ValueError("visual_augmentation must be a mapping or false")
        if visual_config.get("enabled", False):
            raise ValueError("Noe-0-Preview requires visual_augmentation disabled")
        self.visual_augmentation = SimpleNamespace(enabled=False)
        if dataset_groups:
            raise ValueError("Noe-0-Preview requires direct dataset_dirs")
        self.dataset_dirs = [str(root) for root in dataset_dirs]
        self.shape_meta = shape_meta
        self.num_frames = int(num_frames)
        self.action_video_freq_ratio = int(action_video_freq_ratio)
        self.condition_history_frames = int(condition_history_frames)
        self.condition_history_stride = int(condition_history_stride)
        if self.condition_history_frames not in (1, 4):
            raise ValueError(
                "condition_history_frames must be either 1 (legacy single-frame "
                "conditioning) or 4 (one frozen-Wan-VAE condition latent), got "
                f"{self.condition_history_frames}."
            )
        if self.condition_history_stride < 1:
            raise ValueError(
                "condition_history_stride must be a positive integer, got "
                f"{self.condition_history_stride}."
            )
        self.video_size = list(video_size)
        self.camera_key = camera_key
        self.skip_padding_as_possible = bool(skip_padding_as_possible)
        self.max_padding_retry = int(max_padding_retry)
        self.zero_action_loss_on_invalid_chunk = bool(zero_action_loss_on_invalid_chunk)
        self.is_training_set = bool(is_training_set)
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction, self.t5_override = resolve_t5_override(
            t5_override,
            context_len=int(context_len),
            prompt_template=DEFAULT_PROMPT,
            override_instruction=override_instruction,
        )
        if self.t5_override is not None:
            logger.info(
                "FastWAM T5 override enabled: task=%r path=%s",
                self.override_instruction,
                self.t5_override.path,
            )
        if float(subtask_prob) != 0.0:
            raise ValueError("Noe-0-Preview requires subtask_prob=0")
        self.video_backend = str(video_backend)
        self.episode_cache_size = max(int(episode_cache_size), 0)
        self.global_sample_stride = max(int(global_sample_stride), 1)
        self.sample_start_frame_margin = int(sample_start_frame_margin)
        self.sample_end_frame_margin = int(sample_end_frame_margin)
        self.data_debug_enabled = _env_flag("FASTWAM_DATA_DEBUG", False)
        self.data_debug_max_records = max(
            0, int(os.environ.get("FASTWAM_DATA_DEBUG_MAX_RECORDS", "0"))
        )
        self._data_debug_record_count = 0
        self.alignment_audit_enabled = False
        self.data_debug_min_seconds = max(
            float(os.environ.get("FASTWAM_DATA_DEBUG_MIN_SECONDS", "0.5")),
            0.0,
        )
        self.action_validity = dict(action_validity or {})
        self.action_transform = normalize_action_transform_config(
            action_transform,
            action_size=self.num_frames - 1,
        )
        if self.action_transform.get("stats_sampling") is None:
            self.action_transform.setdefault(
                "stats_sample_stride", self.global_sample_stride
            )
        resolve_stats_sampling_config(
            self.action_transform, default_stride=self.global_sample_stride
        )
        resolve_position_anchor(self.action_transform)
        # LRU of (id(store), local episode) -> (frame-0 anchor [D], validity or
        # None), bounded so every DataLoader worker keeps a small fixed amount.
        self._first_frame_anchor_cache: OrderedDict[tuple, tuple] = OrderedDict()
        if (self.num_frames - 1) % self.action_video_freq_ratio != 0:
            raise ValueError(
                "num_frames-1 must be divisible by action_video_freq_ratio"
            )
        if ((self.num_frames - 1) // self.action_video_freq_ratio) % 4 != 0:
            raise ValueError(
                "video transitions must be divisible by 4 for Wan VAE tokenization"
            )
        self.video_sample_indices = list(
            range(0, self.num_frames, self.action_video_freq_ratio)
        )

        self.text_cache = (
            T5TextEmbeddingCache(text_embedding_cache_dir, context_len)
            if text_embedding_cache_dir
            else None
        )

        frozen_ids = dict(episode_ids_by_root or {})
        self.stores = [
            _EpisodeParquetStore(
                d,
                max_cached_episodes=self.episode_cache_size,
                allowed_episode_ids=frozen_ids.get(Path(d).name),
            )
            for d in self.dataset_dirs
        ]
        missing_roots = set(frozen_ids) - {
            Path(path).name for path in self.dataset_dirs
        }
        if missing_roots:
            raise ValueError(
                f"Frozen episode IDs name unknown roots: {sorted(missing_roots)}"
            )
        self.index = _MultiDatasetIndex(
            self.stores,
            self.num_frames,
            val_set_proportion,
            is_training_set,
            self.global_sample_stride,
            self.sample_start_frame_margin,
            self.sample_end_frame_margin,
            split_unit=split_unit,
            val_episode_count=val_episode_count,
            validation_seed=validation_seed,
            validation_groups=validation_groups,
            store_group_names=None,
            min_val_episodes_per_root=min_val_episodes_per_root,
            episode_selection_strategy=episode_selection_strategy,
        )

        processor_cfg = dict(processor_cfg or {})
        processor_cfg.pop("num_output_cameras", None)
        processor_cfg.setdefault("num_obs_steps", self.num_frames)
        self.processor = WAMProcessor(shape_meta=self.shape_meta, **processor_cfg)
        self._init_normalization(pretrained_norm_stats, is_training_set)
        self.lerobot_dataset = SimpleNamespace(processor=self.processor)

    def _init_normalization(self, pretrained_norm_stats, is_training_set: bool):
        """Retain the source ``WAMVideoDataset._init_normalization`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::WAMVideoDataset._init_normalization; see module
            provenance (F039).
        """
        work_dir = os.environ.get("WAM_WORK_DIR", ".")
        os.makedirs(work_dir, exist_ok=True)
        stats_path = os.path.join(work_dir, "dataset_stats.json")
        missing_error = None
        if not is_training_set:
            missing_error = ValueError(
                "pretrained_norm_stats is required for validation/test datasets without existing stats."
            )
        if uses_pooled_action_stats(self.action_transform):

            def relative_stats_fn(_loaded_stats=None):
                """Retain the source ``WAMVideoDataset._init_normalization.relative_stats_fn`` implementation with documented adaptations.

                Provenance:
                    Extracted from
                    archived NOE source::WAMVideoDataset._init_normalization.relative_stats_fn; see
                    module provenance (F039).
                """
                return self._load_or_compute_relative_stats(is_training_set)

            stats = load_or_materialize_dataset_stats(
                stats_path,
                compute_fn=relative_stats_fn if is_training_set else None,
                validate_fn=relative_stats_fn,
                missing_error=missing_error,
                materialize=is_training_set,
            )
        else:
            raw_stats = self._configured_norm_stats_path("raw") or pretrained_norm_stats
            compute_fn = None
            if not raw_stats and is_training_set:

                def compute_fn():
                    """Retain the source ``WAMVideoDataset._init_normalization.compute_fn`` implementation with documented adaptations.

                    Provenance:
                        Extracted from
                        archived NOE source::WAMVideoDataset._init_normalization.compute_fn; see module
                        provenance (F039).
                    """
                    logger.info("Calculating WAM dataset normalization stats...")
                    return WAMProcessor.compute_dataset_stats(
                        self.stores, self.shape_meta, action_size=self.num_frames - 1
                    )

            stats = load_or_materialize_dataset_stats(
                stats_path,
                source_path=raw_stats,
                compute_fn=compute_fn,
                missing_error=missing_error,
                materialize=is_training_set,
            )
        self.processor.set_normalizer_from_stats(stats)

    def _configured_norm_stats_path(self, key: str) -> Optional[str]:
        """Retain the source ``WAMVideoDataset._configured_norm_stats_path`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._configured_norm_stats_path;
            see module provenance (F039).
        """
        norm_stats = self.action_transform.get("norm_stats", {}) or {}
        value = norm_stats.get(key)
        return None if value in (None, "") else str(value)

    def _load_or_compute_relative_stats(self, is_training_set: bool) -> Dict[str, Any]:
        """Retain the source ``WAMVideoDataset._load_or_compute_relative_stats`` implementation with documented adaptations.

        Provenance:
            Adapted from
            archived NOE source::WAMVideoDataset._load_or_compute_relative_stats; see module
            provenance (F039).
        """
        transform_type = action_transform_type(self.action_transform)
        if not uses_pooled_action_stats(self.action_transform):
            raise ValueError(
                f"_load_or_compute_relative_stats called for action_transform.type={transform_type}"
            )
        if is_absolute_eef_transform(self.action_transform):
            raise ValueError("absolute_eef transform is not part of Noe-0-Preview")
        action_dim = int(self._single_meta("action")["shape"])
        chunk_size_steps = int(
            self.action_transform.get("chunk_size_steps", self.num_frames - 1)
        )
        cache_spec = self._configured_norm_stats_path(transform_type)
        action_validity_meta = _action_validity_stats_meta(self.action_validity)
        stats_list = []
        for store in self.stores:
            stats_sampling = self._resolve_stats_sampling(store)
            stats_root = getattr(store, "cache_root", store.root)
            cache_path = resolve_store_stats_path(
                stats_root,
                cache_spec,
                action_dim=action_dim,
                chunk_size_steps=chunk_size_steps,
            )
            can_compute_missing = is_training_set and bool(
                self.action_transform.get("compute_stats_if_missing", False)
            )

            def load_valid_cache() -> Optional[Dict[str, Any]]:
                """Retain the source ``WAMVideoDataset._load_or_compute_relative_stats.load_valid_cache`` implementation with documented adaptations.

                Provenance:
                    Adapted from
                    archived NOE source::WAMVideoDataset._load_or_compute_relative_stats.load_valid_cache;
                    see module provenance (F039).
                """
                if not cache_path.exists():
                    return None
                try:
                    cached = load_dataset_stats_from_json(str(cache_path))
                except (OSError, ValueError, json.JSONDecodeError):
                    return None
                if (
                    _stats_relative_transform_matches(cached, self.action_transform)
                    and _stats_action_validity_matches(cached, self.action_validity)
                    and _stats_sampling_matches(cached, stats_sampling)
                ):
                    return cached
                return None

            cached_stats = load_valid_cache()
            if cached_stats is not None:
                logger.info("Loading FastWAM relative stats cache: %s", cache_path)
                stats_list.append(cached_stats)
                continue
            if not can_compute_missing:
                if cache_path.exists():
                    raise ValueError(
                        "FastWAM relative action stats cache metadata is stale and "
                        "compute_stats_if_missing is false: "
                        f"{cache_path}"
                    )
                raise FileNotFoundError(
                    "FastWAM relative action stats cache is missing and "
                    f"compute_stats_if_missing is false: {cache_path}"
                )

            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(cache_path) + ".lock"):
                cached_stats = load_valid_cache()
                if cached_stats is not None:
                    stats_list.append(cached_stats)
                    continue
                if cache_path.exists():
                    cached_stats = load_dataset_stats_from_json(str(cache_path))
                    cached_validity_meta = cached_stats.get("_meta", {}).get(
                        "action_validity"
                    )
                    cached_sha256 = (
                        cached_validity_meta.get("sha256")
                        if isinstance(cached_validity_meta, dict)
                        else None
                    )
                    logger.warning(
                        "FastWAM relative stats cache metadata is stale; recomputing in place: "
                        "%s (cached_sha256=%s, current_sha256=%s)",
                        cache_path,
                        cached_sha256,
                        action_validity_meta["sha256"],
                    )

                logger.info("Computing FastWAM relative stats cache: %s", cache_path)
                if stats_sampling["method"] == "stride":
                    logger.info(
                        "FastWAM relative stats sampling for %s: method=stride stride=%d",
                        store.root,
                        stats_sampling["stride"],
                    )
                else:
                    logger.info(
                        "FastWAM relative stats sampling for %s: method=fixed "
                        "selection=evenly_spaced sample_count=%d min_sample_count=%d "
                        "seed=%d (reserved; not applied)",
                        store.root,
                        stats_sampling["sample_count"],
                        stats_sampling["min_sample_count"],
                        stats_sampling.get("seed", 0),
                    )
                stats = compute_lingbot_relative_stats_for_store(
                    store,
                    self.shape_meta,
                    self.num_frames - 1,
                    self.action_transform,
                    self._build_action_valid_mask,
                    stats_sampling=stats_sampling,
                )
                stats.setdefault("_meta", {})["action_validity"] = action_validity_meta
                _save_dataset_stats_atomically(stats, cache_path)
                stats_list.append(stats)
        merged_stats = merge_dataset_stats(stats_list)
        merged_stats.setdefault("_meta", {})["action_validity"] = action_validity_meta
        merged_stats["_meta"]["action_transform"] = _relative_stats_transform_identity(
            self.action_transform
        )
        return merged_stats

    def _resolve_stats_sampling(self, store: _EpisodeParquetStore) -> Dict[str, Any]:
        """Retain the source ``WAMVideoDataset._resolve_stats_sampling`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._resolve_stats_sampling; see
            module provenance (F039).
        """
        return resolve_stats_sampling_config(
            self.action_transform, default_stride=self.global_sample_stride
        )

    def _resolve_stats_sample_stride(self, store: _EpisodeParquetStore) -> int:
        """Retain the source ``WAMVideoDataset._resolve_stats_sample_stride`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._resolve_stats_sample_stride;
            see module provenance (F039).
        """
        sampling = self._resolve_stats_sampling(store)
        if sampling["method"] != "stride":
            raise ValueError(
                "_resolve_stats_sample_stride is only valid for stride stats sampling."
            )
        return int(sampling["stride"])

    def __len__(self):
        """Retain the source ``WAMVideoDataset.__len__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset.__len__; see module
            provenance (F039).
        """
        return len(self.index)

    def _pad_indices(
        self, start: int, horizon: int, ep_len: int
    ) -> tuple[List[int], torch.Tensor]:
        """Retain the source ``WAMVideoDataset._pad_indices`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._pad_indices; see module
            provenance (F039).
        """
        raw = [start + i for i in range(horizon)]
        pad = torch.tensor([i >= ep_len for i in raw], dtype=torch.bool)
        clamped = [min(i, ep_len - 1) for i in raw]
        return clamped, pad

    def _condition_history_indices(self, start: int) -> tuple[List[int], torch.Tensor]:
        """Return causal history ending at ``start`` with left replication.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._condition_history_indices;
            see module provenance (F039).
        """

        raw = [
            start - self.condition_history_stride * offset
            for offset in range(self.condition_history_frames - 1, -1, -1)
        ]
        pad = torch.tensor([index < 0 for index in raw], dtype=torch.bool)
        return [max(index, 0) for index in raw], pad

    def _emits_camera_view_masks(self) -> bool:
        """Whether samples carry per-view masks for the video loss.

        True when any source declares a camera it may lack (an optional camera
        or a source profile). Sources in one mixture share the profile, so
        every sample of a batch has the same keys; datasets without either
        keep the unmasked video loss.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._emits_camera_view_masks; see
            module provenance (F039).
        """
        return any(
            getattr(store, "source_profile", None)
            or getattr(store, "optional_camera_keys", None)
            for store in getattr(self, "stores", ())
        )

    def _camera_video_keys(self, store: _EpisodeParquetStore) -> List[str]:
        """Retain the source ``WAMVideoDataset._camera_video_keys`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._camera_video_keys; see
            module provenance (F039).
        """
        if self.camera_key:
            return [str(self.camera_key)]
        keys = []
        for meta in self.shape_meta.get("images", []):
            key = meta.get("key")
            if key and key.startswith("observation.images."):
                keys.append(key)
            elif key:
                keys.append(f"observation.images.{key}")
        if not keys:
            features = store.info.get("features", {})
            keys = [k for k, v in features.items() if v.get("dtype") == "video"]
        return keys

    def _single_meta(self, group: str) -> Dict[str, Any]:
        """Retain the source ``WAMVideoDataset._single_meta`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._single_meta; see module
            provenance (F039).
        """
        metas = self.shape_meta.get(group, [])
        if not metas:
            raise ValueError(f"shape_meta.{group} must contain at least one entry.")
        if len(metas) != 1:
            raise ValueError(
                f"WAMVideoDataset currently supports one {group} entry, got {len(metas)}."
            )
        return metas[0]

    def _first_frame_anchor(
        self, store, ep_idx, action_meta, state_meta, action_validity
    ):
        """Frame-0 state of the episode (action layout) and its validity, cached.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._first_frame_anchor; see
            module provenance (F039).
        """
        key = (id(store), int(ep_idx))
        cached = self._first_frame_anchor_cache.pop(key, None)
        if cached is None:
            cached = first_frame_position_anchor(
                read_first_frame_rows(store, int(ep_idx)),
                action_meta,
                state_meta,
                lambda frame, indices, pad, meta, dim: build_action_valid_mask(
                    frame, indices, pad, meta, dim, action_validity
                ),
            )
        self._first_frame_anchor_cache[key] = cached
        while len(self._first_frame_anchor_cache) > FIRST_FRAME_ANCHOR_CACHE_SIZE:
            self._first_frame_anchor_cache.popitem(last=False)
        return cached

    def _build_action_valid_mask(
        self,
        ep,
        action_indices: List[int],
        action_is_pad: torch.Tensor,
        action_meta: Dict[str, Any],
        raw_action_dim: int,
        action_validity: Optional[Dict[str, Any]] = None,
    ) -> Optional[torch.Tensor]:
        """Retain the source ``WAMVideoDataset._build_action_valid_mask`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._build_action_valid_mask; see
            module provenance (F039).
        """
        cfg = self.action_validity if action_validity is None else action_validity
        return build_action_valid_mask(
            ep,
            action_indices,
            action_is_pad,
            action_meta,
            raw_action_dim,
            cfg,
        )

    def _new_data_debug_record(
        self, store: _EpisodeParquetStore, ep_idx: int, requested_start: int
    ) -> Optional[dict]:
        """Retain the source ``WAMVideoDataset._new_data_debug_record`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._new_data_debug_record; see
            module provenance (F039).
        """
        if not self.data_debug_enabled:
            return None
        if (
            self.data_debug_max_records
            and self._data_debug_record_count >= self.data_debug_max_records
        ):
            return None
        worker = get_worker_info()
        episode_meta = store.episodes[int(ep_idx)] if store.episodes else {}
        return {
            "rank": int(os.environ.get("RANK", "-1")),
            "local_rank": int(os.environ.get("LOCAL_RANK", "-1")),
            "host": socket.gethostname(),
            "pid": int(os.getpid()),
            "worker_id": int(worker.id) if worker is not None else None,
            "dataset_dir": str(getattr(store, "source_root", store.root)),
            "local_episode_idx": int(ep_idx),
            "episode_index": int(episode_meta.get("episode_index", -1)),
            "episode_uuid": str(episode_meta.get("episode_uuid", "") or ""),
            "requested_start": int(requested_start),
            "start": int(requested_start),
            "video_backend": self.video_backend,
            "camera_keys": [],
            "videos": [],
            "timings": {},
        }

    @staticmethod
    def _add_data_debug_timing(
        record: Optional[dict], key: str, elapsed: float
    ) -> None:
        """Retain the source ``WAMVideoDataset._add_data_debug_timing`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._add_data_debug_timing; see
            module provenance (F039).
        """
        if record is not None:
            record["timings"][key] = float(record["timings"].get(key, 0.0)) + float(
                elapsed
            )

    def _finalize_data_debug_record(
        self, record: Optional[dict], sample_start: float
    ) -> Optional[str]:
        """Retain the source ``WAMVideoDataset._finalize_data_debug_record`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._finalize_data_debug_record;
            see module provenance (F039).
        """
        if record is None:
            return None
        total = _elapsed_since(sample_start)
        record["timings"]["sample_total"] = float(total)
        if total < self.data_debug_min_seconds:
            return ""
        self._data_debug_record_count += 1
        return json.dumps(record, sort_keys=True, separators=(",", ":"))

    def get_episode_sample(self, store_idx: int, local_episode_idx: int, start: int):
        """Load one sample from an explicit episode/start without flat-index lookup.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset.get_episode_sample; see
            module provenance (F039).
        """
        store = self.stores[int(store_idx)]
        return self._get_from_location(store, int(local_episode_idx), int(start))

    def enable_alignment_audit(self) -> None:
        """Attach pre-model tensors to samples for the dedicated audit tool only.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset.enable_alignment_audit; see
            module provenance (F039).
        """
        self.alignment_audit_enabled = True

    def _apply_train_color_jitter(
        self,
        video: torch.Tensor,
        condition_video: Optional[torch.Tensor],
        *,
        for_training: bool,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply one sampled transform to every view and frame in a sample.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._apply_train_color_jitter;
            see module provenance (F039).
        """
        color_jitter = getattr(self, "color_jitter", None)
        c2r_augmentation = getattr(self, "c2r_augmentation", None)
        if c2r_augmentation is not None and c2r_augmentation.enabled:
            color_jitter = c2r_augmentation
        if not for_training or color_jitter is None or not color_jitter.enabled:
            return video, condition_video

        if condition_video is None:
            return color_jitter(video, training=True), None

        prediction_frames = int(video.shape[0])
        combined = color_jitter(
            torch.cat([video, condition_video], dim=0),
            training=True,
        )
        return combined[:prediction_frames], combined[prediction_frames:]

    def _get_from_location(
        self,
        store: _EpisodeParquetStore,
        ep_idx: int,
        start: int,
        *,
        for_training: bool = False,
    ):
        """Retain the source ``WAMVideoDataset._get_from_location`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::WAMVideoDataset._get_from_location; see module
            provenance (F039).
        """
        sample_start = time.perf_counter()
        data_debug = self._new_data_debug_record(store, ep_idx, start)
        action_validity = self.action_validity
        processor = self.processor

        stage_start = time.perf_counter()
        row_offset = 0
        ep = store.get_episode_data(ep_idx)
        ep_len = len(ep)
        load_timing_key = "parquet_load"
        self._add_data_debug_timing(
            data_debug, load_timing_key, _elapsed_since(stage_start)
        )
        start = min(int(start), max(ep_len - 1, 0))
        if data_debug is not None:
            data_debug["start"] = int(start)
            data_debug["episode_length"] = int(ep_len)

        stage_start = time.perf_counter()
        full_video_indices, full_image_is_pad = self._pad_indices(
            start, self.num_frames, ep_len
        )
        video_indices = [full_video_indices[i] for i in self.video_sample_indices]
        use_history_condition = self.condition_history_frames > 1
        condition_history_indices = None
        condition_history_pad_mask = None
        if use_history_condition:
            condition_history_indices, condition_history_pad_mask = (
                self._condition_history_indices(start)
            )
        image_is_pad = full_image_is_pad[self.video_sample_indices]
        action_indices, action_is_pad = self._pad_indices(
            start, self.num_frames - 1, ep_len
        )
        proprio_indices, proprio_is_pad = self._pad_indices(
            start, self.num_frames - 1, ep_len
        )
        self._add_data_debug_timing(
            data_debug, "index_build", _elapsed_since(stage_start)
        )
        if data_debug is not None:
            data_debug["video_indices"] = [int(i) for i in video_indices]
            data_debug["condition_history_frames"] = int(self.condition_history_frames)
            data_debug["condition_history_stride"] = int(self.condition_history_stride)
            if use_history_condition:
                data_debug["condition_history_indices"] = [
                    int(i) for i in condition_history_indices
                ]
                data_debug["condition_history_pad_mask"] = [
                    bool(value) for value in condition_history_pad_mask.tolist()
                ]
            data_debug["action_indices"] = [int(i) for i in action_indices]
            data_debug["proprio_indices"] = [int(i) for i in proprio_indices]

        # Inspect source QC before video decode and coordinate transforms. The
        # transformed loss mask may contain derived invalidity and padding.
        source_mask = None
        suppress_action_loss = False
        if (
            for_training
            and self.zero_action_loss_on_invalid_chunk
            and bool(action_validity.get("enabled", False))
        ):
            action_rows = [index - row_offset for index in action_indices]
            source_mask = self._build_action_valid_mask(
                ep=ep,
                action_indices=action_rows,
                action_is_pad=action_is_pad,
                action_meta=self._single_meta("action"),
                raw_action_dim=len(ep.iloc[action_rows[0]]["action"]),
                action_validity=action_validity,
            )
            present = build_structural_valid_mask(
                ep,
                action_rows,
                self._single_meta("action"),
                len(ep.iloc[action_rows[0]]["action"]),
            )
            invalid = (source_mask < 0.5) & (~action_is_pad).unsqueeze(-1)
            if present is not None:
                invalid &= present
            suppress_action_loss = bool(invalid.any())

        videos = []
        condition_videos = []
        audit_source_videos = []
        audit_training_videos = []
        camera_keys = self._camera_video_keys(store)
        if data_debug is not None:
            data_debug["camera_keys"] = [str(key) for key in camera_keys]
        image_meta = self.shape_meta.get("images", [])
        geometry_context = self.geometry.sample_context(training=self.is_training_set)
        space_aug_context = self.space_aug.sample_context(training=self.is_training_set)
        for camera_idx, video_key in enumerate(camera_keys):
            path = store.video_path(int(ep.iloc[0]["episode_index"]), video_key)
            camera_debug = None
            decode_indices = video_indices
            if use_history_condition:
                decode_indices = sorted(
                    set(video_indices).union(condition_history_indices)
                )
            if data_debug is not None:
                camera_debug = {
                    "camera_key": str(video_key),
                    "video_path": str(path),
                    "frame_indices": [int(i) for i in decode_indices],
                    "timings": {},
                }
            stage_start = time.perf_counter()
            decoded_video = _load_video_frames(path, decode_indices, self.video_backend)
            elapsed = _elapsed_since(stage_start)
            self._add_data_debug_timing(data_debug, "video_decode", elapsed)
            if camera_debug is not None:
                camera_debug["timings"]["video_decode"] = float(elapsed)
            stage_start = time.perf_counter()
            decoded_video = decoded_video.to(torch.float32) / 255.0
            elapsed = _elapsed_since(stage_start)
            self._add_data_debug_timing(data_debug, "video_to_float", elapsed)
            if camera_debug is not None:
                camera_debug["timings"]["video_to_float"] = float(elapsed)

            if space_aug_context.selected:
                decoded_video = self.space_aug.apply_video(
                    decoded_video, camera_key=video_key, context=space_aug_context
                )
            if geometry_context:
                decoded_video = self.geometry.apply_geometry(
                    decoded_video, camera_key=video_key, context=geometry_context
                )

            if camera_idx < len(image_meta):
                _, target_h, target_w = image_meta[camera_idx].get(
                    "shape", [3, self.video_size[0], self.video_size[1]]
                )
                stage_start = time.perf_counter()
                decoded_video = TF.resize(
                    decoded_video,
                    [int(target_h), int(target_w)],
                    interpolation=TF.InterpolationMode.BILINEAR,
                    antialias=True,
                )
                elapsed = _elapsed_since(stage_start)
                self._add_data_debug_timing(data_debug, "camera_resize", elapsed)
                if camera_debug is not None:
                    camera_debug["target_size"] = [int(target_h), int(target_w)]
                    camera_debug["timings"]["camera_resize"] = float(elapsed)
            if use_history_condition:
                frame_position = {
                    frame_index: position
                    for position, frame_index in enumerate(decode_indices)
                }
                cam_video = decoded_video[
                    [frame_position[index] for index in video_indices]
                ]
                cam_condition_video = decoded_video[
                    [frame_position[index] for index in condition_history_indices]
                ]
            else:
                # Preserve the legacy single-frame path exactly: decoded_video is
                # already the requested prediction video and needs no history
                # selection, copy, concatenation, or second transform pipeline.
                cam_video = decoded_video
            if self.alignment_audit_enabled:
                audit_training_videos.append(cam_video.detach().cpu().clone())
                if hasattr(store, "load_video_frames"):
                    source_video = store.load_video_frames(
                        ep_idx, video_key, full_video_indices
                    )
                else:
                    source_video = _load_video_frames(
                        path, full_video_indices, self.video_backend
                    )
                source_video = source_video.to(torch.float32) / 255.0
                if camera_idx < len(image_meta):
                    source_video = TF.resize(
                        source_video,
                        [int(target_h), int(target_w)],
                        interpolation=TF.InterpolationMode.BILINEAR,
                        antialias=True,
                    )
                audit_source_videos.append(source_video.detach().cpu().clone())
            if data_debug is not None:
                data_debug["videos"].append(camera_debug)
            videos.append(cam_video)
            if use_history_condition:
                condition_videos.append(cam_condition_video)
        stage_start = time.perf_counter()
        camera_sizes = [
            tuple(int(v) for v in meta.get("shape", [3, 0, 0])[-2:])
            for meta in image_meta
        ]
        video = concat_camera_views(
            videos,
            self.concat_multi_camera,
            camera_sizes=camera_sizes,
        )
        condition_video = None
        if use_history_condition:
            condition_video = concat_camera_views(
                condition_videos,
                self.concat_multi_camera,
                camera_sizes=camera_sizes,
            )
        self._add_data_debug_timing(
            data_debug, "video_stack_concat", _elapsed_since(stage_start)
        )

        stage_start = time.perf_counter()
        video = _resize_smallest_side(video, self.video_size[0], self.video_size[1])
        if use_history_condition:
            condition_video = _resize_smallest_side(
                condition_video, self.video_size[0], self.video_size[1]
            )
        self._add_data_debug_timing(
            data_debug, "final_resize", _elapsed_since(stage_start)
        )
        stage_start = time.perf_counter()
        video = _center_crop(video, self.video_size[0], self.video_size[1])
        if use_history_condition:
            condition_video = _center_crop(
                condition_video, self.video_size[0], self.video_size[1]
            )
        self._add_data_debug_timing(
            data_debug, "center_crop", _elapsed_since(stage_start)
        )
        audit_concat_video = (
            video.detach().cpu().clone() if self.alignment_audit_enabled else None
        )
        stage_start = time.perf_counter()
        video, condition_video = self._apply_train_color_jitter(
            video, condition_video, for_training=self.is_training_set
        )
        video = _normalize_to_neg1_pos1(video).permute(1, 0, 2, 3).contiguous()
        if use_history_condition:
            condition_video = (
                _normalize_to_neg1_pos1(condition_video)
                .permute(1, 0, 2, 3)
                .contiguous()
            )
        self._add_data_debug_timing(
            data_debug, "normalize_permute", _elapsed_since(stage_start)
        )

        stage_start = time.perf_counter()
        action_rows = [index - row_offset for index in action_indices]
        proprio_rows = [index - row_offset for index in proprio_indices]
        action_raw = torch.tensor(
            np.stack(ep.iloc[action_rows]["action"].to_list()), dtype=torch.float32
        )
        state_raw = torch.tensor(
            np.stack(ep.iloc[proprio_rows]["observation.state"].to_list()),
            dtype=torch.float32,
        )
        action_meta = self._single_meta("action")
        state_meta = self._single_meta("state")
        # Reuse the mask built for the early source-QC check when there is one.
        action_valid_mask = source_mask
        if action_valid_mask is None:
            action_valid_mask = self._build_action_valid_mask(
                ep=ep,
                action_indices=action_rows,
                action_is_pad=action_is_pad,
                action_meta=action_meta,
                raw_action_dim=int(action_raw.shape[-1]),
                action_validity=action_validity,
            )
        # The state anchor has its own validity (QC of the current frame), kept
        # apart from the target mask (QC of the next frame).
        state_valid_mask = build_state_valid_mask(
            ep,
            proprio_rows,
            proprio_is_pad,
            action_meta,
            int(action_raw.shape[-1]),
            lambda frame, indices, pad, meta, dim: build_action_valid_mask(
                frame, indices, pad, meta, dim, action_validity
            ),
        )
        action_raw = _select_last_dim(action_raw, _meta_indices(action_meta))
        state_raw = _select_last_dim(state_raw, _meta_indices(state_meta))
        if space_aug_context.selected:
            home_rows = read_first_frame_rows(store, int(ep_idx))
            home = torch.tensor(
                np.asarray(home_rows.iloc[0]["observation.state"]), dtype=torch.float32
            )
            home = _select_last_dim(home.unsqueeze(0), _meta_indices(state_meta))[0]
            action_raw = self.space_aug.apply_eef(action_raw, home, space_aug_context)
            state_raw = self.space_aug.apply_eef(state_raw, home, space_aug_context)
        position_anchor = None
        anchor_kwargs = {}
        if resolve_position_anchor(self.action_transform) is not None:
            position_anchor, position_anchor_valid = self._first_frame_anchor(
                store, ep_idx, action_meta, state_meta, action_validity
            )
            anchor_kwargs = {
                "position_anchor": position_anchor,
                "position_anchor_valid": position_anchor_valid,
            }
        audit_action_absolute = (
            action_raw.detach().cpu().clone() if self.alignment_audit_enabled else None
        )
        audit_state_absolute = (
            state_raw.detach().cpu().clone() if self.alignment_audit_enabled else None
        )
        audit_source_valid_mask = (
            action_valid_mask.detach().cpu().clone()
            if self.alignment_audit_enabled and action_valid_mask is not None
            else None
        )
        self._add_data_debug_timing(
            data_debug, "action_state_load", _elapsed_since(stage_start)
        )

        stage_start = time.perf_counter()
        if action_transform_type(self.action_transform) != RAW_ACTION_TRANSFORM:
            action_raw, action_valid_mask = apply_action_transform_with_mask(
                action=action_raw,
                state=state_raw,
                action_valid_mask=action_valid_mask,
                cfg=self.action_transform,
                state_valid_mask=state_valid_mask,
                **anchor_kwargs,
            )
        elif action_valid_mask is not None and bool(
            action_validity.get("zero_invalid_actions", True)
        ):
            action_raw = action_raw.masked_fill(action_valid_mask < 0.5, 0.0)
        if position_anchor is not None:
            # The state input uses the same per-arm first-frame xyz anchor.
            state_raw = subtract_position_anchor(
                state_raw,
                position_anchor,
                position_anchor_dims(self.action_transform, int(state_raw.shape[-1])),
            )
        model_eef_mode = self.action_transform.get("model_eef_mode")
        if model_eef_mode is not None:
            from .model_eef import training_eef

            if action_valid_mask is None:
                action_valid_mask = torch.ones_like(action_raw)
            action_raw, state_raw, action_valid_mask = training_eef(
                action_raw,
                state_raw,
                action_valid_mask,
                state_valid_mask,
                model_eef_mode,
            )
        audit_action_transformed = (
            action_raw.detach().cpu().clone() if self.alignment_audit_enabled else None
        )
        audit_transformed_valid_mask = (
            action_valid_mask.detach().cpu().clone()
            if self.alignment_audit_enabled and action_valid_mask is not None
            else None
        )
        self._add_data_debug_timing(
            data_debug, "action_transform", _elapsed_since(stage_start)
        )

        stage_start = time.perf_counter()
        if self.override_instruction is not None:
            task = self.override_instruction
            instruction_resolution = {
                "text": str(task),
                "source": "datasets.vla_data.override_instruction",
                "attempts": [
                    {
                        "source": "datasets.vla_data.override_instruction",
                        "enabled": True,
                    }
                ],
            }
        else:
            instruction_resolution = store.instruction_resolution_for_row(
                ep.iloc[start - row_offset]
            )
            task = str(instruction_resolution["text"])
        self._add_data_debug_timing(
            data_debug, "instruction_resolve", _elapsed_since(stage_start)
        )

        data = {
            "task": task,
            "image_is_pad": image_is_pad,
            "action_is_pad": action_is_pad,
            "state_is_pad": proprio_is_pad,
            "action": {"default": action_raw},
            "state": {"default": state_raw},
        }
        if action_valid_mask is not None:
            data["action_valid_mask"] = action_valid_mask
        structural = build_structural_valid_mask(
            ep, action_rows, action_meta, len(ep.iloc[action_rows[0]]["action"])
        )
        if structural is not None:
            data["action_structural_mask"] = structural
            data["state_structural_mask"] = build_structural_valid_mask(
                ep,
                proprio_rows,
                state_meta,
                len(ep.iloc[proprio_rows[0]]["observation.state"]),
            )
        stage_start = time.perf_counter()
        sample = processor.preprocess(data)
        self._add_data_debug_timing(
            data_debug, "processor_preprocess", _elapsed_since(stage_start)
        )
        instruction_text = sample.pop("instruction", task)
        instruction = DEFAULT_PROMPT.format(task=instruction_text)
        if self.prompt_format == "raw":
            instruction = task
        sample["video"] = video
        view_valid = None
        if self._emits_camera_view_masks():
            if hasattr(store, "camera_valid_for_episode"):
                view_valid = torch.tensor(
                    [
                        store.camera_valid_for_episode(ep_idx, key)
                        for key in camera_keys
                    ],
                    dtype=torch.bool,
                )
            else:
                view_valid = torch.tensor(
                    [
                        key not in getattr(store, "blank_cameras", {})
                        for key in camera_keys
                    ],
                    dtype=torch.bool,
                )
            if not view_valid.any():
                raise RuntimeError("Every configured camera is structurally invalid")
        if view_valid is not None:
            spatial = concat_camera_views(
                [
                    torch.full((1, 3, h, w), float(valid))
                    for (h, w), valid in zip(camera_sizes, view_valid.tolist())
                ],
                self.concat_multi_camera,
                camera_sizes=camera_sizes,
            )
            spatial = _center_crop(
                _resize_smallest_side(spatial, *self.video_size), *self.video_size
            )
            sample["video_spatial_valid_mask"] = spatial[:1, :1].squeeze(0) > 0.999
            sample["image_view_mask"] = view_valid
            # Keep structural blanks black even under color augmentation.
            video = video.masked_fill(~sample["video_spatial_valid_mask"][:, None], -1)
            sample["video"] = video
            if condition_video is not None:
                condition_video = condition_video.masked_fill(
                    ~sample["video_spatial_valid_mask"][:, None], -1
                )
        if use_history_condition:
            sample["condition_video"] = condition_video
            sample["condition_history_indices"] = torch.tensor(
                condition_history_indices, dtype=torch.long
            )
            sample["condition_history_pad_mask"] = (
                condition_history_pad_mask.detach().clone()
            )
        sample["prompt"] = instruction
        if for_training and self.zero_action_loss_on_invalid_chunk:
            sample["action_loss_suppress"] = torch.tensor(suppress_action_loss)
            sample["_action_loss_audit"] = {
                "group": "",
                "dataset_root": str(getattr(store, "source_root", store.root)),
                "episode_index": int(
                    store.episodes[int(ep_idx)].get(
                        "source_episode_index",
                        ep.iloc[start - row_offset].get("episode_index", ep_idx),
                    )
                ),
            }

        # Backward-compat aliases for FastWAM model (reads proprio / action_is_pad[T] / image_is_pad[T])
        sample["proprio"] = sample["state_vec"]
        sample["action_is_pad"] = action_is_pad
        sample["image_is_pad"] = sample["image_valid_mask"] < 0.5

        self._attach_text_context(sample, instruction, data_debug)

        if self.alignment_audit_enabled:
            sample["_alignment_audit"] = {
                "dataset_root": str(getattr(store, "source_root", store.root)),
                "stats_group": None,
                "local_episode_idx": int(ep_idx),
                "episode_index": int(
                    store.episodes[int(ep_idx)].get(
                        "source_episode_index",
                        ep.iloc[start - row_offset].get("episode_index", ep_idx),
                    )
                ),
                "episode_uuid": str(
                    store.episodes[int(ep_idx)].get("episode_uuid", "") or ""
                ),
                "episode_length": int(ep_len),
                "start": int(start),
                "full_video_indices": [int(i) for i in full_video_indices],
                "training_video_indices": [int(i) for i in video_indices],
                "condition_history_frames": int(self.condition_history_frames),
                "condition_history_stride": int(self.condition_history_stride),
                "condition_history_indices": (
                    [int(i) for i in condition_history_indices]
                    if use_history_condition
                    else [int(start)]
                ),
                "condition_history_pad_mask": (
                    condition_history_pad_mask.detach().cpu().clone()
                    if use_history_condition
                    else torch.zeros(1, dtype=torch.bool)
                ),
                "action_indices": [int(i) for i in action_indices],
                "camera_keys": [str(key) for key in camera_keys],
                "source_camera_video": torch.stack(audit_source_videos, dim=0),
                "training_camera_video": torch.stack(audit_training_videos, dim=0),
                "training_concat_video": audit_concat_video,
                "action_absolute_wxyz": audit_action_absolute,
                "state_absolute_wxyz": audit_state_absolute,
                "action_transformed_xyzw": audit_action_transformed,
                "source_action_valid_mask": audit_source_valid_mask,
                "transformed_action_valid_mask": audit_transformed_valid_mask,
                "action_is_pad": action_is_pad.detach().cpu().clone(),
                "state_is_pad": proprio_is_pad.detach().cpu().clone(),
                "image_is_pad": image_is_pad.detach().cpu().clone(),
                "instruction_resolution": instruction_resolution,
            }

        if self.data_debug_enabled:
            sample["_data_debug"] = (
                self._finalize_data_debug_record(data_debug, sample_start) or ""
            )
        return sample

    def _attach_text_context(
        self,
        sample: Dict[str, Any],
        instruction: str,
        data_debug: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Attach the configured fixed or per-prompt T5 context to one sample.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._attach_text_context; see
            module provenance (F039).
        """
        if self.t5_override is not None:
            sample["context"], sample["context_mask"] = self.t5_override()
            if data_debug is not None:
                data_debug["timings"]["text_cache"] = 0.0
        elif self.text_cache is not None:
            stage_start = time.perf_counter()
            context, context_mask = self.text_cache(instruction)
            self._add_data_debug_timing(
                data_debug, "text_cache", _elapsed_since(stage_start)
            )
            sample["context"] = context
            sample["context_mask"] = context_mask
        elif data_debug is not None:
            data_debug["timings"]["text_cache"] = 0.0

    def _get(self, idx):
        """Retain the source ``WAMVideoDataset._get`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset._get; see module provenance
            (F039).
        """
        store, ep_idx, start = self.index[idx]
        return self._get_from_location(
            store, ep_idx, start, for_training=self.is_training_set
        )

    def __getitem__(self, idx):
        # Preserve the verified physical episode and window on any read failure.
        """Retain the source ``WAMVideoDataset.__getitem__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::WAMVideoDataset.__getitem__; see module
            provenance (F039).
        """
        for attempt in range(self.max_padding_retry + 1):
            try:
                sample = self._get(idx)
                break
            except Exception as exc:
                if attempt == self.max_padding_retry:
                    store, local_episode, start = self.index[idx]
                    physical = store.episodes[int(local_episode)]["episode_index"]
                    raise RuntimeError(
                        f"Failed fixed RoboTwin window: {store.root.name} "
                        f"episode={physical} start={start} index={idx}"
                    ) from exc
                logger.warning(
                    "Read failed for fixed RoboTwin window %s (attempt %s); retrying same window",
                    idx,
                    attempt + 1,
                )
        return sample
