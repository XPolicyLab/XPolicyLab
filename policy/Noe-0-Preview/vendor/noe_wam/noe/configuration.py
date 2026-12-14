"""Recipe and allocation contracts shared by launch and command planning.

Provenance:
    Internal source: archived NOE extraction (F063).
    Source SHA256: a7707bf47209dec9764b2b1a4ea54743e8d0ee6a191703f0aa97d4c7b26f9709.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F063 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .action_projection import ActionProjection
from .actions import ACTION_LAYOUTS
from .model import backbone_spec
from .view_fusion import validate_fusion

WORLD_SIZE = 128
LOCAL_WORLD_SIZE = 8


def validate_world_size(value: int) -> int:
    """The fleet uses full eight-GPU hosts; recipes choose the host count.

    Provenance:
        Extracted from archived NOE source::validate_world_size; see module provenance (F063).
    """
    if type(value) is not int or value < LOCAL_WORLD_SIZE or value % LOCAL_WORLD_SIZE:
        raise ValueError("world_size must be a positive multiple of GPUs per host")
    return value


def require_sha256(value: str) -> str:
    """Retain the source ``require_sha256`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::require_sha256; see module provenance (F063).
    """
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("Expected a pinned SHA-256")
    return value


def absolute_path(value: str | Path) -> Path:
    """Retain the source ``absolute_path`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::absolute_path; see module provenance (F063).
    """
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected an absolute path without traversal: {path}")
    return path


@dataclass(frozen=True)
class LaunchConfig:
    """Retain the source ``LaunchConfig`` class with documented adaptations.

    Provenance:
        Extracted from archived NOE source::LaunchConfig; see module provenance (F063).
    """

    population: str
    population_sha256: str
    normalizer: str
    normalizer_sha256: str
    assets: str
    assets_receipt: str
    assets_sha256: str
    nodes: str
    nodes_sha256: str
    mode: str
    microbatch: int
    accumulation: int
    updates: int
    save_every: int
    seed: int
    checkpoint_layers: int
    compile_blocks: bool
    workers: int
    prefetch: int
    vae_microbatch: int
    text_device: str
    attention_backend: str = "sdpa"
    observation_views: str = "head_wrist_current"
    fa3_root: str | None = None
    fa3_interface_sha256: str | None = None
    fa3_extension_sha256: str | None = None
    zero_overlap_comm: bool = False
    zero_stage: int = 2
    expandable_segments: bool = False
    architecture: str = "mot"
    action_layout: str = "eef16"
    view_fusion: str = "token"
    text_batch_optimized: bool = False
    reuse_head_latent: bool = False
    vae_dtype: str = "float32"
    freeze_initialized_heap: bool = False
    freeze_worker_heap: bool = False
    world_size: int = 128
    backbone: str = "wan21_i2v_14b"
    text_assets: str | None = None
    text_assets_receipt: str | None = None
    text_assets_sha256: str | None = None
    action_projection: dict | None = None
    normalization_recipe: str | None = None
    lr_schedule: str = "cosine"
    run_kind: str = "pretrain"
    template: bool = False
    text_embedding_cache_dir: str | None = None
    text_embedding_cache_manifest: str | None = None
    text_embedding_cache_manifest_sha256: str | None = None
    augmentation: dict | None = None
    initialization_checkpoint: dict | None = None
    action_supervision: str = "all"
    prediction_views: str = "head"
    prompt_format: str = "raw"
    action_backbone_initialization: dict | None = None
    optimizer_schedule_convention: str = "native"
    first_save_at: int | None = None
    resume_save_every: int | None = None
    resume_keep_last: int | None = None

    def __post_init__(self):
        """Retain the source ``LaunchConfig.__post_init__`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::LaunchConfig.__post_init__; see module provenance
            (F063).
        """
        from .augmentation import validate_augmentation
        from .normalization_recipes import RECIPES
        from .prompts import validate_prompt_format

        if self.action_backbone_initialization is not None:
            pin = self.action_backbone_initialization
            if not isinstance(pin, dict) or set(pin) != {"path", "sha256"}:
                raise ValueError(
                    "action_backbone_initialization requires path and sha256"
                )
            absolute_path(pin["path"])
            require_sha256(pin["sha256"])
            if self.architecture != "mot":
                raise ValueError(
                    "Action backbone initialization requires mot architecture"
                )
            if self.initialization_checkpoint is not None:
                raise ValueError(
                    "Choose backbone initialization or a complete initialization checkpoint"
                )

        if self.first_save_at is not None and (
            type(self.first_save_at) is not int
            or not 1 <= self.first_save_at <= self.updates
        ):
            raise ValueError("first_save_at must be inside the training horizon")
        if self.resume_save_every is not None or self.resume_keep_last is not None:
            if (
                type(self.resume_save_every) is not int
                or self.resume_save_every < 1
                or type(self.resume_keep_last) is not int
                or self.resume_keep_last < 2
            ):
                raise ValueError(
                    "Rolling resume requires a positive interval and retention of at least two"
                )
        if self.optimizer_schedule_convention not in ("native", "preupdate"):
            raise ValueError("Unknown optimizer schedule convention")
        validate_augmentation(self.augmentation)
        validate_prompt_format(self.prompt_format)
        if self.prediction_views not in ("head", "all"):
            raise ValueError("prediction_views must be head or all")
        if (
            self.prediction_views == "all"
            and self.observation_views != "head_wrist_current"
        ):
            raise ValueError("Three-view prediction requires three-view observations")
        if self.action_supervision not in ("all", "eef"):
            raise ValueError("action_supervision must be all or eef")
        if self.initialization_checkpoint is not None:
            pin = self.initialization_checkpoint
            if not isinstance(pin, dict) or set(pin) != {"path", "ready_sha256"}:
                raise ValueError(
                    "initialization_checkpoint requires path and ready_sha256"
                )
            absolute_path(pin["path"])
            require_sha256(pin["ready_sha256"])

        if self.lr_schedule not in ("constant", "cosine"):
            raise ValueError("lr_schedule must be constant or cosine")
        if self.run_kind not in ("pretrain", "posttrain"):
            raise ValueError("run_kind must be pretrain or posttrain")
        if type(self.template) is not bool:
            raise ValueError("template must be boolean")
        if self.text_embedding_cache_dir is not None:
            if self.text_embedding_cache_dir == "":
                if not self.template:
                    raise ValueError(
                        "Empty text cache path is only valid in a template"
                    )
            else:
                absolute_path(self.text_embedding_cache_dir)
                if (
                    self.text_embedding_cache_manifest is None
                    or self.text_embedding_cache_manifest_sha256 is None
                ):
                    raise ValueError("Offline text cache requires a pinned manifest")
                absolute_path(self.text_embedding_cache_manifest)
                require_sha256(self.text_embedding_cache_manifest_sha256)
        elif (
            self.text_embedding_cache_manifest is not None
            or self.text_embedding_cache_manifest_sha256 is not None
        ):
            raise ValueError("Text cache manifest requires text_embedding_cache_dir")

        if (
            self.normalization_recipe is not None
            and self.normalization_recipe not in RECIPES
        ):
            raise ValueError("Unknown normalization recipe")
        if self.normalizer_sha256 is None and not self.template:
            raise ValueError(
                "Normalizer assets are not prepared: fit the selected recipe and bind its SHA256 before launch"
            )
        if self.projection.enabled and self.architecture != "mot":
            raise ValueError("action_projection requires the mot architecture")
        spec = backbone_spec(self.backbone)
        if (
            type(self.checkpoint_layers) is not int
            or not 0 <= self.checkpoint_layers <= spec.num_layers
        ):
            raise ValueError("checkpoint_layers exceeds the selected backbone depth")
        text_assets = (
            self.text_assets,
            self.text_assets_receipt,
            self.text_assets_sha256,
        )
        if self.template:
            return
        if type(self.zero_stage) is not int or self.zero_stage not in (1, 2):
            raise ValueError("NOE WAM supports ZeRO stage 1 or 2")
        if self.backbone == "wan22_ti2v_5b":
            if any(value is None for value in text_assets):
                raise ValueError(
                    "Wan2.2 requires pinned Diffusers UMT5/tokenizer assets"
                )
            absolute_path(self.text_assets)
            absolute_path(self.text_assets_receipt)
            require_sha256(self.text_assets_sha256)
        elif any(value is not None for value in text_assets):
            raise ValueError("Wan2.1 already includes its own conditioning assets")
        validate_world_size(self.world_size)
        validate_fusion(self.view_fusion)
        if self.vae_dtype not in {"float32", "bfloat16"} or any(
            type(value) is not bool
            for value in (
                self.text_batch_optimized,
                self.reuse_head_latent,
                self.freeze_initialized_heap,
                self.freeze_worker_heap,
            )
        ):
            raise ValueError("Invalid encoder or GC performance setting")
        if (
            self.view_fusion == "pixel"
            and self.observation_views != "head_wrist_current"
        ):
            raise ValueError("pixel fusion requires head_wrist_current observations")
        for value in (
            self.population,
            self.normalizer,
            self.assets,
            self.assets_receipt,
            self.nodes,
        ):
            absolute_path(value)
        for value in (
            self.population_sha256,
            self.normalizer_sha256,
            self.assets_sha256,
            self.nodes_sha256,
        ):
            require_sha256(value)
        for value, low, high in (
            (self.microbatch, 1, None),
            (self.accumulation, 1, None),
            (self.updates, 1, 10**9),
            (self.save_every, 1, 10**9),
            (self.seed, 0, 2**32 - self.world_size),
            (self.checkpoint_layers, 0, 40),
            (self.workers, 0, None),
            (self.prefetch, 1, None),
            (self.vae_microbatch, 1, None),
        ):
            if (
                type(value) is not int
                or value < low
                or (high is not None and value > high)
            ):
                raise ValueError("Invalid launch integer option")
        if (
            self.mode not in {"mutual", "idm"}
            or self.architecture not in {"mot", "shared"}
            or self.action_layout not in ACTION_LAYOUTS
            or self.text_device not in {"cpu", "cuda"}
            or type(self.compile_blocks) is not bool
            or type(self.zero_overlap_comm) is not bool
            or type(self.expandable_segments) is not bool
            or self.observation_views not in {"head", "head_wrist_current"}
        ):
            raise ValueError("Invalid model, observation or execution setting")
        pins = (self.fa3_root, self.fa3_interface_sha256, self.fa3_extension_sha256)
        if self.attention_backend == "fa3":
            if any(value is None for value in pins):
                raise ValueError(
                    "FA3 requires an explicit runtime path and two SHA-256 pins"
                )
            absolute_path(self.fa3_root)
            require_sha256(self.fa3_interface_sha256)
            require_sha256(self.fa3_extension_sha256)
        elif self.attention_backend not in {"sdpa", "sdpa_flash", "sdpa_split"} or any(
            value is not None for value in pins
        ):
            raise ValueError("Unknown attention backend or unexpected FA3 pins")

    @property
    def projection(self) -> ActionProjection:
        """Retain the source ``LaunchConfig.projection`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::LaunchConfig.projection; see module provenance
            (F063).
        """
        return ActionProjection.from_config(self.action_projection)


def allocator_environment(cfg: LaunchConfig) -> dict[str, str]:
    """Pin both PyTorch allocator variable names to the same recipe choice.

    Provenance:
        Extracted from archived NOE source::allocator_environment; see module provenance
        (F063).
    """
    value = "expandable_segments:True" if cfg.expandable_segments else ""
    return {"PYTORCH_CUDA_ALLOC_CONF": value, "PYTORCH_ALLOC_CONF": value}


def load_config(path: str | Path) -> LaunchConfig:
    """Retain the source ``load_config`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::load_config; see module provenance (F063).
    """
    raw = json.loads(Path(path).read_bytes())
    if raw.pop("format", None) != "open_wam_launch_v1":
        raise ValueError("Unsupported launch config")
    return LaunchConfig(**raw)


def read_pinned_json(path: str | Path, sha: str):
    """Retain the source ``read_pinned_json`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::read_pinned_json; see module provenance (F063).
    """
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Pinned file checksum differs: {path}")
    return json.loads(raw)


def allocation_hosts(cfg: LaunchConfig) -> tuple[str, ...]:
    """Retain the source ``allocation_hosts`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::allocation_hosts; see module provenance (F063).
    """
    rows = read_pinned_json(cfg.nodes, cfg.nodes_sha256)
    if not isinstance(rows, list) or len(rows) != cfg.world_size // LOCAL_WORLD_SIZE:
        raise ValueError("Allocation host count differs from configured world size")
    for key in ("hostname", "private_ip", "port"):
        if len({r[key] for r in rows}) != len(rows):
            raise ValueError(f"Duplicate {key} in node allocation")
    return tuple(r["hostname"] for r in rows)
