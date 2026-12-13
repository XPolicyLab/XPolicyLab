"""Core 16D grasp-centric object state O_grasp (shared by HarnessState and EpisodeMemory)."""

from __future__ import annotations

import math
from typing import List, Literal

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator


class GraspObjectState(BaseModel):
    """16D grasp-centric core physical vector O_grasp (Principle of Least Action output)."""

    p_obj: List[float] = Field(..., min_length=3, max_length=3)
    dims: List[float] = Field(..., min_length=3, max_length=3)
    main_axis: List[float] = Field(..., min_length=3, max_length=3)
    shape_id: Literal[0, 1, 2, 3, 4]  # 0:sphere, 1:cylinder, 2:box, 3:sheet, 4:irregular
    stiffness: float = Field(..., ge=0.0, le=1.0)
    weight_level: float = Field(..., ge=0.0, le=1.0)
    friction_prior: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    aspect_ratios: List[float] = Field(default_factory=lambda: [1.0, 1.0], min_length=2, max_length=2)

    @field_validator("dims")
    @classmethod
    def _validate_positive_dims(cls, v: List[float]) -> List[float]:
        return [max(float(x), 1e-3) for x in v]

    @field_validator("main_axis")
    @classmethod
    def _normalize_axis(cls, v: List[float]) -> List[float]:
        vec = np.asarray(v, dtype=np.float64)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6 or not np.all(np.isfinite(vec)):
            return [1.0, 0.0, 0.0]
        return (vec / norm).tolist()

    @model_validator(mode="after")
    def _sync_aspect_ratios(self) -> "GraspObjectState":
        length, width, height = self.dims
        w_safe = max(width, 1e-4)
        self.aspect_ratios = [round(length / w_safe, 4), round(height / w_safe, 4)]
        return self

    def yaw_rad(self) -> float:
        return math.atan2(self.main_axis[1], self.main_axis[0])

    def to_vector(self) -> np.ndarray:
        """Flatten to exact 16D float32 vector."""
        return np.array(
            [
                *self.p_obj,
                *self.dims,
                *self.main_axis,
                float(self.shape_id),
                self.stiffness,
                self.weight_level,
                self.friction_prior,
                self.confidence,
                *self.aspect_ratios,
            ],
            dtype=np.float32,
        )

    def to_compact_vector(self) -> np.ndarray:
        """4D physical property summary for Mini-TWM (normalized to [0, 1])."""
        return np.array(
            [self.stiffness, self.weight_level, self.friction_prior, float(self.shape_id) / 4.0],
            dtype=np.float32,
        )
