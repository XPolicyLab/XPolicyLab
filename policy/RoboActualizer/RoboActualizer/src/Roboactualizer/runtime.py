"""Hydra ``_target_`` entry point kept for config compatibility (``Roboactualizer.runtime.create_joint_predict_fm``).

The upstream module also holds the training entry point, which is not part of this inference-only copy.
"""

from .models.roboactualizer.runtime import create_joint_predict_fm  # noqa: F401
