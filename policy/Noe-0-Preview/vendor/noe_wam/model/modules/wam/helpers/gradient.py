"""Apply optional non-reentrant activation checkpointing.

Provenance:
    Internal source: archived NOE extraction (F045).
    Source SHA256: 594249b6eb931048e352fd3ffef9b1ac1db9e4fc74659e04216d6b823dd174f3.
    Upstream: FastWAM: src/fastwam/models/wan22/helpers/gradient.py
    Local changes: The gradient-checkpoint helper matches FastWAM and VPP2; the direct source is the archived NOE implementation.
    Audit record: F045 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
    Public comparison revision: FastWAM 7faa71108368fbb3b6885649f112af607427a2d4.
"""

import torch


def create_custom_forward(module):
    """Retain the source ``create_custom_forward`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::create_custom_forward; see module provenance
        (F045). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        This helper is also present in VPP2; it is not VPP2-exclusive.
    """

    def custom_forward(*inputs, **kwargs):
        """Retain the source ``create_custom_forward.custom_forward`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::create_custom_forward.custom_forward; see module
            provenance (F045). FastWAM lineage via internal integration; see the pinned comparison in the
            module record. This helper is also present in VPP2; it is not VPP2-exclusive.
        """
        return module(*inputs, **kwargs)

    return custom_forward


def gradient_checkpoint_forward(
    model,
    use_gradient_checkpointing,
    *args,
    **kwargs,
):
    """Retain the source ``gradient_checkpoint_forward`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::gradient_checkpoint_forward; see module provenance
        (F045). FastWAM lineage via internal integration; see the pinned comparison in the module record.
        This helper is also present in VPP2; it is not VPP2-exclusive.
    """
    if use_gradient_checkpointing:
        model_output = torch.utils.checkpoint.checkpoint(
            create_custom_forward(model),
            *args,
            **kwargs,
            use_reentrant=False,
        )
    else:
        model_output = model(*args, **kwargs)
    return model_output
