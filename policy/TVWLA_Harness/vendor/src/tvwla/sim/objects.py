"""Standard 5-class benchmark object definitions for TVWLA v6.0 simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np


@dataclass
class SimObject:
    """Physical tabletop object in robot base coordinates."""

    name: str
    sku_id: str
    shape_id: Literal[0, 1, 2, 3, 4]  # 0:sphere, 1:cylinder, 2:box, 3:sheet, 4:irregular
    position: np.ndarray  # (3,) center in base frame (m)
    dims: np.ndarray  # (3,) (length, width, height) (m)
    yaw_rad: float
    stiffness: float  # [0, 1]
    weight_level: float  # [0, 1]
    friction_prior: float  # [0, 1]
    color_rgb: Tuple[int, int, int] = (200, 80, 70)
    dorsal_slope_deg: float = 0.0  # >0 for sloped ergonomic objects like mice
    com_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    hard_case: bool = False  # True for slippery/perturbed ORL benchmark scenarios
    near_edge: bool = False  # True when push_align helps first

    @property
    def main_axis(self) -> np.ndarray:
        return np.array([math.cos(self.yaw_rad), math.sin(self.yaw_rad), 0.0], dtype=np.float64)

    @property
    def mass_kg(self) -> float:
        return 0.04 + 0.45 * self.weight_level

    @property
    def mu_friction(self) -> float:
        return 0.14 + 0.72 * self.friction_prior


def make_standard_object(
    kind: str,
    rng: Optional[np.random.Generator] = None,
    hard_case: bool = False,
) -> SimObject:
    """Instantiate one of the 5 standard benchmark objects with optional trial perturbation."""
    rng = rng or np.random.default_rng(42)
    dx = float(rng.uniform(-0.04, 0.04))
    dy = float(rng.uniform(-0.07, 0.07))
    dyaw = float(rng.uniform(-0.45, 0.45))

    specs: Dict[str, dict] = {
        "sphere": dict(
            name="red rubber ball",
            sku_id="SKU_SPHERE_01",
            shape_id=0,
            dims=np.array([0.062, 0.062, 0.062]),
            stiffness=0.55,
            weight_level=0.25,
            friction_prior=0.68,
            color_rgb=(215, 65, 55),
            dorsal_slope_deg=0.0,
        ),
        "cylinder": dict(
            name="tall water bottle",
            sku_id="SKU_BOTTLE_02",
            shape_id=1,
            dims=np.array([0.064, 0.064, 0.165]),
            stiffness=0.82,
            weight_level=0.55,
            friction_prior=0.52,
            color_rgb=(55, 130, 215),
            dorsal_slope_deg=0.0,
        ),
        "box": dict(
            name="cardboard gift box",
            sku_id="SKU_BOX_03",
            shape_id=2,
            dims=np.array([0.072, 0.060, 0.058]),
            stiffness=0.88,
            weight_level=0.35,
            friction_prior=0.72,
            color_rgb=(205, 165, 95),
            dorsal_slope_deg=0.0,
        ),
        "sheet": dict(
            name="thin soft snack pouch",
            sku_id="SKU_SHEET_04",
            shape_id=3,
            dims=np.array([0.115, 0.078, 0.014]),
            stiffness=0.18,
            weight_level=0.12,
            friction_prior=0.35 if not hard_case else 0.20,
            color_rgb=(235, 190, 50),
            dorsal_slope_deg=0.0,
        ),
        "irregular_mouse": dict(
            name="ergonomic wireless mouse",
            sku_id="SKU_MOUSE_05",
            shape_id=4,
            dims=np.array([0.105, 0.064, 0.038]),
            stiffness=0.92,
            weight_level=0.30 if not hard_case else 0.48,
            friction_prior=0.45 if not hard_case else 0.22,
            color_rgb=(65, 72, 82),
            dorsal_slope_deg=19.0,
        ),
    }
    if kind not in specs:
        raise ValueError(f"Unknown object kind '{kind}'. Expected one of {list(specs.keys())}")

    s = specs[kind]
    dims = s["dims"].copy()
    pos = np.array([0.42 + dx, dy, 0.5 * dims[2]], dtype=np.float64)
    com_offset = np.zeros(3, dtype=np.float64)
    if hard_case:
        # Unobserved center-of-mass eccentricity makes static nominal grasps slip without tactile PPO
        com_offset = np.array(
            [float(rng.uniform(-0.012, 0.012)), float(rng.uniform(0.008, 0.014)), 0.0],
            dtype=np.float64,
        )

    return SimObject(
        name=s["name"],
        sku_id=s["sku_id"],
        shape_id=s["shape_id"],
        position=pos,
        dims=dims,
        yaw_rad=dyaw,
        stiffness=s["stiffness"],
        weight_level=s["weight_level"],
        friction_prior=s["friction_prior"],
        color_rgb=s["color_rgb"],
        dorsal_slope_deg=s["dorsal_slope_deg"],
        com_offset=com_offset,
        hard_case=hard_case,
    )


def build_benchmark_objects(seed: int = 42, hard_case: bool = False) -> List[SimObject]:
    """Return one instance of all 5 standard object classes."""
    rng = np.random.default_rng(seed)
    return [
        make_standard_object(kind, rng=rng, hard_case=hard_case)
        for kind in ("sphere", "cylinder", "box", "sheet", "irregular_mouse")
    ]
