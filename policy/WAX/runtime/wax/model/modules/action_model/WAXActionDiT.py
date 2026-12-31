# Copyright 2026 starVLA community. Licensed under the MIT License.
"""WAX action encoder and decoder.

For RoboDojo, the encoder adds the shared end-effector and gripper features
to the robot's joint features. Both heads decode only future tokens.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import torch
from torch import nn

from wax.constants import UNIFIED_ACTION_FIELDS
from wax.observation.unified_84_abs import FIELDS as FIELDS_84
from wax.model.modules.action_model.BaseActionDiT import BaseActionDiT
from wax.model.modules.mot_model.dit import sinusoidal_embedding_1d
from wax.model.modules.mot_model.mot import MoTExpertState, MoTTokenLayout


def default_embodiments() -> dict[str, dict]:
    """Control-schema identities; equal dimensions never imply shared weights."""

    def fields(*names):
        return sorted(i for name in names for i in UNIFIED_ACTION_FIELDS[name].indices)

    arms6 = [*range(6), 16, *range(37, 43), 53]
    return {
        "human_wuji2": {"joint_indices": fields("left_hand_joint", "right_hand_joint", "left_gripper", "right_gripper")},
        "piper": {"joint_indices": arms6},
        "arx_x5a": {"joint_indices": arms6},
        "panda_allegro": {"joint_indices": [*range(17, 33), *range(54, 70)]},
        "rokae_wuji1": {"joint_indices": fields("left_hand_joint", "right_hand_joint")},
        "gr1": {"joint_indices": [*range(7), *range(17, 23), *range(37, 44), *range(54, 60), *range(74, 77)]},
    }


@dataclass(frozen=True)
class WAXActionCondition:
    state: torch.Tensor  # [B,1,D], normalized, masked and always clean
    state_mask: torch.Tensor
    action_mask: torch.Tensor  # [B,H,D], independent of temporal padding
    embodiment_ids: tuple[str, ...]


class WAXActionDiT(BaseActionDiT):
    """Route each sample through its configured action projections."""

    def __init__(self, *, sharing: str, stage: str, embodiments: dict, **kwargs):
        super().__init__(**kwargs)
        if self.action_dim not in (80, 84):
            raise ValueError("WAX requires unified80 or unified84 transport")
        fields = FIELDS_84 if self.action_dim == 84 else UNIFIED_ACTION_FIELDS
        if sharing not in {"unified", "eef_shared", "eef_gripper_shared", "specific", "specific_joint"}:
            raise ValueError("Unsupported WAX action sharing mode")
        stages = {"full"}
        if sharing == "eef_shared":
            stages |= {"eef_only", "eef_gripper"}
        elif sharing == "eef_gripper_shared":
            stages.add("eef_gripper_only")
        if stage not in stages:
            raise ValueError(f"Unsupported WAX stage {stage!r} for sharing {sharing!r}")
        self.sharing, self.stage = sharing, stage
        self.eef_indices = tuple(
            i
            for side in ("left", "right")
            for field in ("eef_position", "eef_rotation")
            for i in fields[f"{side}_{field}"].indices
        )
        self.shared_io = sharing in {"eef_shared", "eef_gripper_shared"}
        self.shared_only = stage in {"eef_only", "eef_gripper_only"}
        self.shared_indices = self.eef_indices
        if sharing == "eef_gripper_shared":
            grippers = [fields[f"{side}_gripper"].start for side in ("left", "right")]
            self.shared_indices = tuple(sorted((*self.eef_indices, *grippers)))
        self.joint_indices = {}
        for name, spec in embodiments.items():
            indices = tuple(spec["joint_indices"])
            if not name or "." in name or len(set(indices)) != len(indices):
                raise ValueError(f"Invalid embodiment definition: {name!r}")
            if any(type(i) is not int or not 0 <= i < self.action_dim or i in self.eef_indices for i in indices):
                raise ValueError(f"Embodiment {name!r} must name distinct non-EEF unified slots")
            self.joint_indices[name] = indices
        if not self.joint_indices:
            raise ValueError("An explicit embodiment registry is required")
        # This wire-format ID is hashed into the frozen action_model.io_schema buffer.
        schema = {"version": "alpha_state0_action1_H_v1", "sharing": sharing, "bodies": self.joint_indices}
        if self.action_dim != 80:
            schema["transport_dim"] = self.action_dim
        if sharing == "eef_gripper_shared":
            schema["shared_indices"] = self.shared_indices
        hand_slots = {
            i
            for field in ("left_gripper", "right_gripper", "left_hand_joint", "right_hand_joint")
            for i in fields[field].indices
        }
        self.gripper_indices = {
            name: tuple(i for i in joints if i in hand_slots) for name, joints in self.joint_indices.items()
        }
        self.full_expected_schema = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).digest()
        if stage == "eef_gripper":
            schema["grippers"] = self.gripper_indices
        self.expected_schema = hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).digest()
        self.register_buffer("io_schema", torch.tensor(list(self.expected_schema), dtype=torch.uint8, device="cpu"))
        if sharing != "unified":
            del self.action_encoder, self.head
            self.encoders, self.decoders = nn.ModuleDict(), nn.ModuleDict()
            if self.shared_io:
                self.eef_encoder = nn.Linear(len(self.shared_indices), self.hidden_dim)
                self.eef_head = nn.Linear(self.hidden_dim, len(self.shared_indices))
            for name in self.joint_indices:
                size = len(self.private_indices(name)) if self.shared_io else len(self.body_indices(name))
                if size:
                    self.encoders[name] = nn.Linear(size, self.hidden_dim)
                    self.decoders[name] = nn.Linear(self.hidden_dim, size)
            if self.shared_only:
                self.encoders.requires_grad_(False)
                self.decoders.requires_grad_(False)

    def private_indices(self, embodiment_id: str) -> tuple[int, ...]:
        if self.sharing == "eef_gripper_shared":
            return tuple(i for i in self.joint_indices[embodiment_id] if i not in self.shared_indices)
        return self.gripper_indices[embodiment_id] if self.stage == "eef_gripper" else self.joint_indices[embodiment_id]

    def body_indices(self, embodiment_id: str) -> tuple[int, ...]:
        """Return the active action slots for the requested embodiment."""
        joints = self.joint_indices[embodiment_id]
        if self.sharing == "specific_joint":
            return joints or self.eef_indices
        return self.shared_indices + (() if self.shared_only else self.private_indices(embodiment_id))

    def schema_mask(self, embodiment_id: str, *, device=None) -> torch.Tensor:
        if self.shared_only:
            indices = self.shared_indices
        elif embodiment_id not in self.joint_indices:
            raise ValueError(f"Unknown embodiment_id {embodiment_id!r}; configure it before model construction")
        else:
            indices = self.body_indices(embodiment_id)
        mask = torch.zeros(self.action_dim, dtype=torch.bool, device=device)
        mask[list(indices)] = True
        return mask

    def _route(self, value, ids, *, decode=False):
        if self.sharing == "unified":
            return self.head(value) if decode else self.action_encoder(value)
        if self.shared_io:
            if decode:
                output = value.new_zeros((*value.shape[:-1], self.action_dim))
                output[..., list(self.shared_indices)] = self.eef_head(value)
            else:
                output = self.eef_encoder(value[..., list(self.shared_indices)])
            if self.shared_only:
                return output
        else:
            output = value.new_zeros((*value.shape[:-1], self.action_dim if decode else self.hidden_dim))
        bank = self.decoders if decode else self.encoders
        used = set()
        for name in dict.fromkeys(ids):
            if name not in bank:
                continue
            rows = [i for i, body in enumerate(ids) if body == name]
            indices = self.private_indices(name)
            if not self.shared_io:
                indices = self.body_indices(name)
            if decode:
                block = output[rows].clone()
                block[..., list(indices)] = bank[name](value[rows])
                output[rows] = block
            else:
                features = bank[name](value[rows][..., list(indices)])
                output[rows] = output[rows] + features
            used.add(name)
        # Keep unused projections connected to the graph with zero contribution.
        for name, module in bank.items():
            if name not in used:
                for parameter in module.parameters():
                    if parameter.requires_grad:
                        output = output + parameter.flatten()[0] * 0
        return output

    def prepare(self, action_tokens, timestep, context, context_mask=None, valid_mask=None, *, condition):
        if action_tokens.ndim != 3 or action_tokens.shape[-1] != self.action_dim:
            raise ValueError(f"WAX future actions must have shape [B,H,{self.action_dim}]")
        batch, horizon, _ = action_tokens.shape
        if condition.state.shape != (batch, 1, self.action_dim) or len(condition.embodiment_ids) != batch:
            raise ValueError("WAX state/embodiment batch mismatch")
        if context.ndim != 3 or context.shape[0] != batch or timestep.shape != (batch,):
            raise ValueError("WAX requires batched context and diffusion timesteps")
        if horizon + 1 > len(self.freqs):
            raise ValueError("WAX action horizon exceeds the temporal RoPE table")
        values = torch.cat((condition.state, action_tokens), dim=1)
        tokens = self._route(values, condition.embodiment_ids)
        token_times = timestep[:, None].expand(batch, horizon + 1).clone()
        token_times[:, 0] = 0
        embedded = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, token_times.flatten()))
        t_mod = self.time_projection(embedded).reshape(batch, horizon + 1, 6, self.hidden_dim)
        if context_mask is None:
            context_mask = torch.ones(context.shape[:2], dtype=torch.bool, device=context.device)
        state_group = torch.zeros((batch, horizon + 1), dtype=torch.bool, device=tokens.device)
        state_group[:, 0] = True
        action_group = ~state_group
        # An all-missing timestep cannot act as an informative attention key.
        state_valid = condition.state_mask.any(dim=-1)
        future_valid = condition.action_mask.any(dim=-1)
        valid = torch.cat((state_valid, future_valid), dim=1)
        if valid_mask is not None:
            if valid_mask.shape != (batch, horizon):
                raise ValueError("WAX valid_mask describes H future actions, excluding state")
            valid[:, 1:] &= valid_mask
        layout = MoTTokenLayout(
            groups={"state": state_group & valid, "action": action_group & valid},
            valid_mask=valid,
            frame_ids=torch.arange(horizon + 1, device=tokens.device)[None].expand(batch, -1),
        )
        payload = {
            "t_mod": t_mod,
            "context": self.text_embedding(context),
            "context_mask": context_mask[:, None].expand(-1, horizon + 1, -1),
            "freqs": self.freqs[: horizon + 1, None].to(tokens.device),
            "embodiment_ids": condition.embodiment_ids,
            "token_timesteps": token_times,
            "observed_state": condition.state,
        }
        return MoTExpertState(tokens=tokens, layout=layout, payload=payload)

    def mot_finalize(self, state: MoTExpertState) -> torch.Tensor:
        return self._route(state.tokens[:, 1:], state.payload["embodiment_ids"], decode=True)
