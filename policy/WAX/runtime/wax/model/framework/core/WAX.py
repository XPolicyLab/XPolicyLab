# Copyright 2026 starVLA community. Licensed under the MIT License.
"""WAX inference with visual context and an observed state token."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from omegaconf import OmegaConf

from wax.model.framework.share_tools import merge_framework_config
from wax.model.framework.core.WAXMemory import WAXMemoryDefaultConfig, WAXMemoryFramework
from wax.model.modules.action_model.WAXActionDiT import (
    WAXActionCondition,
    WAXActionDiT,
    default_embodiments,
)
from wax.model.modules.mot_model.wax_memory_policy import (
    WAX_JOINT_MODES,
    WAX_VIDEO_MEMORY_MODES,
    wax_memory_rules,
)
from wax.model.modules.mot_model.mot import InteractionRule


@dataclass
class WAXDefaultConfig(WAXMemoryDefaultConfig):
    name: str = "WAX"
    action: dict = field(default_factory=lambda: {"dim": 80, "horizon": 32, "encoding": "unified_80_abs"})
    proprio: dict = field(default_factory=lambda: {"enabled": False, "input_dim": 80})
    action_space: dict = field(
        default_factory=lambda: {
            "sharing": "unified",
            "stage": "full",
            "default_embodiment": None,
            "embodiments": None,
        }
    )


class WAXFramework(WAXMemoryFramework):
    """Condition each action chunk on the observed state at position zero.

    Only the future tokens at positions 1 through H are denoised and decoded.
    Each request carries its own state and embodiment.
    """

    default_config_class = WAXDefaultConfig
    state_as_action_token = True
    manages_action_dimension_mask = True

    def __init__(self, config=None, **kwargs):
        config = merge_framework_config(self.default_config_class, config)
        config.framework.proprio.enabled = False
        dim = config.framework.action.dim
        if dim not in (80, 84) or config.framework.proprio.input_dim != dim:
            raise ValueError("WAX requires matching 80D or 84D state and action transport")
        if config.framework.action.encoding != f"unified_{dim}_abs":
            raise ValueError(f"WAX with {dim}D transport requires unified_{dim}_abs")
        space = config.framework.action_space
        if dim == 80:
            space.embodiments = OmegaConf.merge(default_embodiments(), space.embodiments or {})
        elif not space.embodiments:
            raise ValueError("WAX with 84D transport requires an explicit embodiment registry")
        super().__init__(config, **kwargs)

    def _build_action_expert(self, *, action_dit_config, init_payload_path, device, torch_dtype, init_from_config_only):
        if init_payload_path is not None:
            raise ValueError("WAX requires a full model checkpoint. Leave init_payload unset.")
        space = self.config.framework.action_space
        with torch.device("meta" if init_from_config_only else device):
            expert = WAXActionDiT(
                **action_dit_config,
                sharing=str(space.sharing),
                stage=str(space.stage),
                embodiments=dict(space.embodiments),
            )
        # RoPE frequencies are derived on CPU even when the model starts on the meta device.
        from wax.model.modules.mot_model.dit import precompute_freqs_cis

        with torch.device("cpu"):
            expert.freqs = precompute_freqs_cis(expert.attn_head_dim)
        return expert.to(dtype=torch_dtype)

    def _load_wan_components(self, **kwargs):
        backbone = super()._load_wan_components(**kwargs)
        if any(freq.is_meta for freq in backbone.video_dit.freqs):
            from wax.model.modules.mot_model.dit import precompute_freqs_cis_3d

            with torch.device("cpu"):
                backbone.video_dit.freqs = precompute_freqs_cis_3d(backbone.video_dit.attn_head_dim)
        return backbone

    def _interaction_rules(self, interaction):
        rules = wax_memory_rules(self.variant, interaction)
        rules += [
            InteractionRule("action.state", "action.state", "full"),
            InteractionRule("action.state", "video.current", "full"),
            InteractionRule("action.action", "action.state", "full"),
        ]
        if self.variant not in WAX_VIDEO_MEMORY_MODES:
            rules.append(InteractionRule("action.state", "video.history", "full"))
        if self.variant in WAX_JOINT_MODES:
            rules.append(InteractionRule("video.future", "action.state", "full"))
        # Observed tokens cannot attend to generated video or action tokens.
        return rules


    def _apply_freeze(self):
        super()._apply_freeze()
        if self.action_model.shared_only:
            self.action_model.encoders.requires_grad_(False)
            self.action_model.decoders.requires_grad_(False)


    def _schema(self, example, device):
        body = example.get("embodiment_id") or self.config.framework.action_space.default_embodiment
        if body in (None, "__unified__") and self.action_model.sharing == "unified":
            return "__unified__", torch.ones(self.action_dim, dtype=torch.bool, device=device)
        if not isinstance(body, str):
            raise ValueError("Provide embodiment_id or set action_space.default_embodiment.")
        return body, self.action_model.schema_mask(body, device=device)

    def _prepared_examples(self, examples):
        prepared = []
        for example in examples:
            body, schema = self._schema(example, torch.device("cpu"))
            schema = schema.numpy()
            allowed = schema.copy()
            if self.action_model.sharing == "specific_joint":
                # Accept complete observations before masking unused pose channels.
                allowed[list(self.action_model.eef_indices)] = True
            if self.action_model.stage == "eef_gripper":
                # Accept joint values in the input and mask unused channels below.
                allowed[list(self.action_model.joint_indices[body])] = True
            sample = dict(example, embodiment_id=body)
            action_shape = (self.action_horizon, self.action_dim)
            for name, shape in (("state", (1, self.action_dim)), ("action", action_shape)):
                if name not in sample and name == "action":
                    continue
                value = np.asarray(sample.get(name), dtype=np.float32)
                mask = np.asarray(sample.get(name + "_dim_mask"), dtype=bool)
                if value.shape != shape or mask.shape != shape:
                    raise ValueError(f"WAX requires {name} and {name}_dim_mask with shape {shape}")
                outside = mask & ~allowed
                if outside.any() and not self.action_model.shared_only:
                    raise ValueError(f"Sample has valid controls outside embodiment {body!r}'s configured schema")
                mask = mask & schema
                if not np.isfinite(value[mask]).all():
                    raise ValueError(f"Non-finite observed {name} in WAX")
                sample[name] = np.ascontiguousarray(np.where(mask, value, 0))
                sample[name + "_dim_mask"] = mask
            # Inference still needs the H-future active schema, even without labels.
            if "action" not in sample:
                mask = np.asarray(sample.get("action_dim_mask"), dtype=bool)
                if mask.shape != action_shape:
                    raise ValueError(f"WAX inference requires action_dim_mask with shape {action_shape}")
                if (mask & ~allowed).any() and not self.action_model.shared_only:
                    raise ValueError("Inference mask exceeds the selected embodiment schema")
                sample["action_dim_mask"] = mask & schema
            prepared.append(sample)
        return prepared

    def _action_conditioning(self, examples, device, dtype):
        return WAXActionCondition(
            state=torch.as_tensor(np.stack([ex["state"] for ex in examples]), device=device, dtype=dtype),
            state_mask=torch.as_tensor(
                np.stack([ex["state_dim_mask"] for ex in examples]), device=device, dtype=torch.bool
            ),
            action_mask=torch.as_tensor(
                np.stack([ex["action_dim_mask"] for ex in examples]), device=device, dtype=torch.bool
            ),
            embodiment_ids=tuple(ex["embodiment_id"] for ex in examples),
        )

    def _prepare_action_state(self, *args, action_conditioning=None, **kwargs):
        if action_conditioning is None:
            raise ValueError("WAX action preparation requires request-local clean state and body metadata")
        return self.action_model.prepare(*args, condition=action_conditioning, **kwargs)

    def _resolve_inactive_action_mask(self, examples, *, device):
        active = torch.as_tensor(np.stack([ex["action_dim_mask"] for ex in examples]), device=device, dtype=torch.bool)
        return ~active if not bool(active.all()) else None


    def predict_action(self, examples, **kwargs):
        if isinstance(examples, dict):
            examples = [examples]
        return super().predict_action(self._prepared_examples(examples), **kwargs)


    def load_state_dict(self, state_dict, *args, **kwargs):
        signature = state_dict.get("action_model.io_schema")
        expected = torch.tensor(list(self.action_model.expected_schema), dtype=torch.uint8)
        if signature is not None and not torch.equal(signature.cpu(), expected):
            raise ValueError("WAX checkpoint must retain its saved sharing mode and embodiment registry")
        return super().load_state_dict(state_dict, *args, **kwargs)
