"""Initialization-only runtime policies; no global library monkeypatches.

Provenance:
    Internal source: archived NOE extraction (F077).
    Source SHA256: 00074605e09b1f7621f98ebb1563e6c2de4dc6bb32f743248a885679a735e769.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE extracts and narrows the frozen implementation; see the per-symbol mapping for retained and adapted code.
    Audit record: F077 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import hashlib
import inspect
from types import MethodType

# Reviewed call site: this implementation uses input storage on reduction_stream
# without recording its lifetime. New DeepSpeed versions require a fresh review.
_AVERAGE_TENSOR_SHA256 = (
    "fd5200e0e772e38f7ba9aeabefc63f256046e6a25097581c5d879a56deb38fa5"
)


def install_zero2_stream_lifetime(optimizer):
    """Guard the verified DS 0.16.9 CUDA ZeRO2 instance, once, before backward.

    Provenance:
        Extracted from archived NOE source::install_zero2_stream_lifetime; see module
        provenance (F077).
    """
    if not optimizer.overlap_comm:
        return False
    if getattr(optimizer, "_noe_stream_lifetime", False):
        return True
    import deepspeed
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

    method = optimizer.average_tensor
    digest = hashlib.sha256(inspect.getsource(method).encode()).hexdigest()
    if (
        deepspeed.__version__ != "0.16.9"
        or type(optimizer) is not DeepSpeedZeroOptimizer
        or digest != _AVERAGE_TENSOR_SHA256
        or optimizer.reduction_stream is None
    ):
        raise RuntimeError(
            "Unreviewed DeepSpeed ZeRO2 overlap implementation; use overlap OFF"
        )

    def average_with_stream_lifetime(owner, tensor):
        """Retain the source ``install_zero2_stream_lifetime.average_with_stream_lifetime`` implementation with documented adaptations.

        Provenance:
            Extracted from
            archived NOE source::install_zero2_stream_lifetime.average_with_stream_lifetime; see
            module provenance (F077).
        """
        tensor.record_stream(owner.reduction_stream)
        return method(tensor)

    optimizer.average_tensor = MethodType(average_with_stream_lifetime, optimizer)
    optimizer._noe_stream_lifetime = True
    return True
