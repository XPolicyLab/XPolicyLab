"""RoboTwin native xyzw to model wxyz, with optional chunk-start translation.

Provenance:
    Internal source: archived NOE extraction (F033).
    Source SHA256: d3081ac794e5eec9f8def4b385172c856073dcd562d4b7fe8fb48f5a1906f564.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F033 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import torch

XYZ = [0, 1, 2, 8, 9, 10]
QUAT = [3, 4, 5, 6, 11, 12, 13, 14]
NATIVE_TO_MODEL = [0, 1, 2, 6, 3, 4, 5, 7, 8, 9, 10, 14, 11, 12, 13, 15]
MODEL_TO_NATIVE = [0, 1, 2, 4, 5, 6, 3, 7, 8, 9, 10, 12, 13, 14, 11, 15]


def model_state(native, mode):
    """Retain the source ``model_state`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::model_state; see module provenance (F033).
    """
    state = native[..., NATIVE_TO_MODEL].clone()
    for start in (3, 11):
        q = state[..., start : start + 4]
        pivot = q.gather(-1, q.abs().argmax(dim=-1, keepdim=True))
        q.copy_(
            torch.nn.functional.normalize(q, dim=-1) * torch.where(pivot < 0, -1, 1)
        )
    if mode == "chunk_relative_xyz":
        state[..., XYZ] = 0
    return state


def training_eef(action, state, mask, state_mask, mode):
    """Retain the source ``training_eef`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::training_eef; see module provenance (F033).
    """
    native_state = state[0]
    action = action[..., NATIVE_TO_MODEL].clone()
    mask = mask[..., NATIVE_TO_MODEL].clone()
    canonical_state = model_state(state, mode)
    anchor = model_state(state[:1], "absolute_source")[0]
    for start in (3, 11):
        q = action[..., start : start + 4]
        q.copy_(torch.nn.functional.normalize(q, dim=-1))
        previous = anchor[start : start + 4]
        for row in q:
            if torch.dot(previous, row) < 0:
                row.neg_()
            previous = row
    if mode == "chunk_relative_xyz":
        action[..., XYZ] -= native_state[XYZ]
        if state_mask is not None:
            mask[..., XYZ] *= state_mask[0, XYZ].to(mask.dtype)
    action = action.masked_fill(mask < 0.5, 0)
    return action, canonical_state, mask


def controller_action(action, native_state, mode):
    """Retain the source ``controller_action`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::controller_action; see module provenance
        (F033).
    """
    action = action.clone()
    if mode == "chunk_relative_xyz":
        action[..., XYZ] += native_state.reshape(-1, 16)[0, XYZ].to(action)
    return action[..., MODEL_TO_NATIVE]
