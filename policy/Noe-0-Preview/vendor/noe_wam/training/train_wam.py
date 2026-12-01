"""Minimal RoboTwin dataset helpers used by the Noe-0-Preview trainer.

Provenance:
    Internal source: archived NOE extraction (F086).
    Source SHA256: 99d044c358e5838fbc91e04dc8034d29063d22a0d218a65242602d526892b0dc.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F086 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sized
from pathlib import Path
from typing import Any, Iterator

from filelock import FileLock
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import Sampler

from noe_wam.utils.configs.config_tools import load_omega_config_with_base
from noe_wam.utils.logger import Logging


logger = Logging.init_lib_logger("noe_wam.training.train_wam", level="info")


class DeterministicEpochSampler(Sampler[int]):
    """Memory-constant deterministic permutation for each epoch.

    Provenance:
        Adapted from archived NOE source::ResumableEpochSampler; see module provenance (F086).
    """

    _UINT64_MASK = (1 << 64) - 1
    _ROUND_GAMMA = 0x9E3779B97F4A7C15

    def __init__(self, dataset: Sized, seed: int):
        """Retain the source ``ResumableEpochSampler.__init__`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::ResumableEpochSampler.__init__; see module provenance
            (F086).
        """
        self.dataset = dataset
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Retain the source ``ResumableEpochSampler.set_epoch`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::ResumableEpochSampler.set_epoch; see module
            provenance (F086).
        """
        self.epoch = int(epoch)

    @classmethod
    def _mix64(cls, value: int) -> int:
        """Retain the source ``ResumableEpochSampler._mix64`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::ResumableEpochSampler._mix64; see module provenance
            (F086).
        """
        value = (value + cls._ROUND_GAMMA) & cls._UINT64_MASK
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & cls._UINT64_MASK
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & cls._UINT64_MASK
        return value ^ (value >> 31)

    @classmethod
    def _permutation(cls, size: int, seed: int):
        """Retain the source ``ResumableEpochSampler._permutation`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::ResumableEpochSampler._permutation; see module
            provenance (F086).
        """
        if size == 1:
            return lambda position: 0
        domain_bits = max(2, (size - 1).bit_length())
        if domain_bits % 2:
            domain_bits += 1
        half_bits = domain_bits // 2
        half_mask = (1 << half_bits) - 1
        round_keys = [
            cls._mix64(int(seed) + round_idx * cls._ROUND_GAMMA)
            for round_idx in range(4)
        ]

        def permute_domain(value: int) -> int:
            """Retain the source ``ResumableEpochSampler._permutation.permute_domain`` implementation with documented adaptations.

            Provenance:
                Adapted from archived NOE source::ResumableEpochSampler._permutation.permute_domain;
                see module provenance (F086).
            """
            left = value >> half_bits
            right = value & half_mask
            for round_key in round_keys:
                mixed = cls._mix64(right ^ round_key) & half_mask
                left, right = right, left ^ mixed
            return (left << half_bits) | right

        def permute(position: int) -> int:
            """Retain the source ``ResumableEpochSampler._permutation.permute`` implementation with documented adaptations.

            Provenance:
                Adapted from archived NOE source::ResumableEpochSampler._permutation.permute; see
                module provenance (F086).
            """
            value = permute_domain(position)
            while value >= size:
                value = permute_domain(value)
            return value

        return permute

    @classmethod
    def _lazy_permutation(cls, size: int, seed: int, start: int = 0):
        """Retain the source ``ResumableEpochSampler._lazy_permutation`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::ResumableEpochSampler._lazy_permutation; see module
            provenance (F086).
        """
        start = max(int(start), 0)
        if size <= 0 or start >= size:
            return
        permute = cls._permutation(size, seed)
        for position in range(start, size):
            yield permute(position)

    def __iter__(self) -> Iterator[int]:
        """Retain the source ``ResumableEpochSampler.__iter__`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::ResumableEpochSampler.__iter__; see module provenance
            (F086).
        """
        return self._lazy_permutation(
            len(self.dataset),
            self.seed + self.epoch,
        )

    def __len__(self) -> int:
        """Retain the source ``ResumableEpochSampler.__len__`` implementation with documented adaptations.

        Provenance:
            Adapted from archived NOE source::ResumableEpochSampler.__len__; see module provenance
            (F086).
        """
        return len(self.dataset)


def _to_plain(value: Any) -> Any:
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _load_fastwam_config(config_yaml: str) -> DictConfig:
    """Retain the source ``_load_fastwam_config`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::_load_fastwam_config; see module provenance (F086).
    """
    cfg = load_omega_config_with_base(config_yaml)
    dataset_cfg = cfg.datasets.vla_data
    if dataset_cfg.get("dataset_py", "wam_datasets") != "wam_datasets":
        raise ValueError("Noe-0-Preview supports only dataset_py=wam_datasets")
    if dataset_cfg.get("lance"):
        raise ValueError("Noe-0-Preview does not use the Lance data path")
    from noe_wam.dataloader.wam_datasets.wam_video_dataset import (
        resolve_zero_action_loss_on_invalid_chunk,
    )

    dataset_cfg["zero_action_loss_on_invalid_chunk"] = (
        resolve_zero_action_loss_on_invalid_chunk(dataset_cfg)
    )
    return cfg


def _validation_overrides(dataset_cfg, *, is_training_set: bool) -> dict[str, Any]:
    """Retain the source ``_validation_dataset_overrides`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::_validation_dataset_overrides; see module provenance
        (F086).
    """
    validation_cfg = dataset_cfg.validation
    if not bool(validation_cfg.get("enabled", False)):
        raise ValueError("Noe-0-Preview requires the frozen held-out validation split")
    if str(validation_cfg.get("split_unit", "episode")) != "episode":
        raise ValueError("Noe-0-Preview requires validation.split_unit=episode")
    ratio = float(validation_cfg.get("ratio", 0.0) or 0.0)
    count = validation_cfg.get("num_episodes")
    if not 0.0 < ratio <= 1.0 or count not in (None, 0, "0"):
        raise ValueError("Noe-0-Preview requires ratio-only episode validation")
    groups = _to_plain(validation_cfg.get("groups"))
    return {
        "is_training_set": is_training_set,
        "val_set_proportion": ratio,
        "split_unit": "episode",
        "val_episode_count": None,
        "validation_seed": int(validation_cfg.get("seed", 42)),
        "validation_groups": None if groups is None else [str(item) for item in groups],
        "min_val_episodes_per_root": int(
            validation_cfg.get("min_val_episodes_per_root", 0) or 0
        ),
        "episode_selection_strategy": str(
            validation_cfg.get("selection_strategy", "per_root_numpy")
        ),
    }


def _load_episode_ids(path: str | Path) -> dict[str, list[int]]:
    payload = json.loads(Path(path).read_text())
    result = {}
    for root_name, split in payload.items():
        episode_ids = [
            int(value)
            for key in ("train_episode_ids", "val_episode_ids")
            for value in split[key]
        ]
        if len(episode_ids) != len(set(episode_ids)):
            raise ValueError(f"Duplicate frozen episode ID for {root_name}")
        result[str(root_name)] = sorted(episode_ids)
    return result


def _build_wam_dataset(cfg, output_dir: str, overrides: dict[str, Any]):
    """Retain the source ``_build_wam_dataset`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::_build_wam_dataset; see module provenance (F086).
    """
    from noe_wam.dataloader.wam_datasets.wam_video_dataset import (
        WAMVideoDataset,
        validate_action_loss_video_config,
    )

    dataset_cfg = cfg.datasets.vla_data
    episode_ids_path = cfg.get("data", {}).get("episode_ids")
    if not episode_ids_path:
        raise ValueError(
            "data.episode_ids is required for the frozen 31-episode exclusion"
        )
    episode_ids_by_root = _load_episode_ids(episode_ids_path)
    shape_meta = _to_plain(dataset_cfg.shape_meta)
    video_size = list(_to_plain(dataset_cfg.video_size))
    processor_cfg = dict(_to_plain(dataset_cfg.get("processor", {})) or {})
    delta_mask = processor_cfg.get("delta_action_dim_mask")
    if isinstance(delta_mask, dict):
        processor_cfg["delta_action_dim_mask"] = delta_mask.get("default", delta_mask)
    t5_override = dict(_to_plain(dataset_cfg.get("t5_override", {})) or {})
    if dataset_cfg.get("dataset_groups"):
        raise ValueError("Noe-0-Preview requires direct dataset_dirs")
    dataset_dirs = list(_to_plain(dataset_cfg.get("dataset_dirs", [])) or [])
    os.environ["WAM_WORK_DIR"] = output_dir
    return WAMVideoDataset(
        dataset_dirs=dataset_dirs,
        episode_ids_by_root=episode_ids_by_root,
        shape_meta=shape_meta,
        num_frames=dataset_cfg.get("num_frames", 33),
        video_size=video_size,
        action_video_freq_ratio=dataset_cfg.get("action_video_freq_ratio", 4),
        concat_multi_camera=dataset_cfg.get("concat_multi_camera", "horizontal"),
        override_instruction=dataset_cfg.get("override_instruction"),
        text_embedding_cache_dir=dataset_cfg.get("text_embedding_cache_dir"),
        t5_override=t5_override,
        context_len=dataset_cfg.get("context_len", 128),
        video_backend=dataset_cfg.get("video_backend", "pyav"),
        pretrained_norm_stats=dataset_cfg.get("pretrained_norm_stats"),
        processor_cfg=processor_cfg,
        global_sample_stride=dataset_cfg.get("global_sample_stride", 1),
        skip_padding_as_possible=dataset_cfg.get("skip_padding_as_possible", False),
        color_jitter=_to_plain(dataset_cfg.get("color_jitter")),
        c2r_augmentation=_to_plain(dataset_cfg.get("c2r_augmentation")),
        geometry=_to_plain(dataset_cfg.get("geometry")),
        space_aug=_to_plain(dataset_cfg.get("space_aug")),
        visual_augmentation=_to_plain(dataset_cfg.get("visual_augmentation")),
        prompt_format=str(dataset_cfg.get("prompt_format", "video_instruction")),
        action_validity=_to_plain(dataset_cfg.get("action_validity", {})),
        zero_action_loss_on_invalid_chunk=validate_action_loss_video_config(
            dataset_cfg, cfg.get("framework", {}).get("fastwam", {})
        ),
        action_transform=_to_plain(dataset_cfg.get("action_transform", {})),
        subtask_prob=dataset_cfg.get("subtask_prob", 0.0),
        episode_cache_size=dataset_cfg.get("episode_cache_size", 16),
        sample_start_frame_margin=dataset_cfg.get("sample_start_frame_margin", 0),
        sample_end_frame_margin=dataset_cfg.get("sample_end_frame_margin", 0),
        condition_history_frames=dataset_cfg.get("condition_history_frames", 1),
        condition_history_stride=dataset_cfg.get("condition_history_stride", 1),
        **overrides,
    )


def _write_validation_manifest(
    output_dir: str, train_dataset, val_dataset, config
) -> None:
    """Retain the source ``_write_validation_split_manifest`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::_write_validation_split_manifest; see module
        provenance (F086).
    """
    path = Path(output_dir) / str(
        config.get("manifest_name", "validation_split_manifest.json")
    )
    payload = {
        "schema_version": 1,
        "validation": _to_plain(config),
        "train": getattr(train_dataset.index, "split_manifest", {}),
        "validation_split": getattr(val_dataset.index, "split_manifest", {}),
    }
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with FileLock(str(path) + ".lock"):
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()


def _build_train_val_wam_datasets(cfg, output_dir: str):
    """Retain the source ``_build_train_val_wam_datasets`` implementation with documented adaptations.

    Provenance:
        Adapted from archived NOE source::_build_train_val_wam_datasets; see module provenance
        (F086).
    """
    dataset_cfg = cfg.datasets.vla_data
    train_dataset = _build_wam_dataset(
        cfg, output_dir, _validation_overrides(dataset_cfg, is_training_set=True)
    )
    val_dataset = _build_wam_dataset(
        cfg, output_dir, _validation_overrides(dataset_cfg, is_training_set=False)
    )
    _write_validation_manifest(
        output_dir, train_dataset, val_dataset, dataset_cfg.validation
    )
    return train_dataset, val_dataset
