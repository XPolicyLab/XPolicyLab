"""Core non-privileged observation, scene-element, and receipt data types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ProprioState:
    """Encoder-only robot proprioception (strictly non-privileged)."""

    eef_pos: tuple[float, float, float]
    eef_quat: tuple[float, float, float, float]  # xyzw
    gripper_width: float  # meters (sum of finger openings)
    gripper_cmd: float  # -1.0 OPEN, +1.0 CLOSE
    sim_step: int
    t: float  # monotonic session seconds

    @property
    def gripper_closed(self) -> bool:
        return self.gripper_cmd > 0.0

    @property
    def holding_object(self) -> bool:
        """Proprioceptive grasp check: commanded closed and fingers stopped on an object."""
        return self.gripper_cmd > 0.0 and self.gripper_width > 0.0045


@dataclass
class Frame:
    """Timestamped RGB observation packet inside the continuous observation ring."""

    seq: int
    t: float  # monotonic session seconds
    sim_step: int
    agentview_png: bytes
    wrist_png: bytes | None = None
    width: int = 256
    height: int = 256
    changed: bool = True
    change_score: float = 0.0
    proprio: ProprioState | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    extra_pngs: tuple[bytes, ...] = ()


@dataclass
class SceneElement:
    """Versioned 3D object entry in the non-privileged Scene-Element Table."""

    obj_id: int
    incarnation: int
    label: str
    center_xyz: tuple[float, float, float]
    rim_xyz: tuple[float, float, float]
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    score: float
    measured_t: float
    snapshot_seq: int
    affordances: tuple[str, ...] = ("pregrasp", "grasp", "preplace", "support")
    attached: bool = False
    visible: bool = True
    mask_bbox_px: tuple[int, int, int, int] | None = None  # (x1, y1, x2, y2)
    provenance: str = "measured"  # "measured" | "monocular_prior" | "stereo_verified" | "provisional_release"

    @property
    def ref(self) -> str:
        return f"o{self.obj_id}:{self.incarnation}"

    @property
    def z_top(self) -> float:
        return float(self.bbox_max[2])

    @property
    def z_min(self) -> float:
        return float(self.bbox_min[2])

    def describe(self) -> str:
        cx, cy, cz = self.center_xyz
        rx, ry, rz = self.rim_xyz
        flags = []
        if self.attached:
            flags.append("held")
        elif self.visible:
            flags.append("free")
        else:
            flags.append("occluded")
        aff = ",".join(self.affordances)
        return (
            f"{self.ref} {self.label} @({cx:.3f}, {cy:.3f}, {cz:.3f}) "
            f"z_top={self.z_top:.3f} rim=({rx:.3f}, {ry:.3f}, {rz:.3f}) "
            f"[{','.join(flags)}; {aff}]"
        )


@dataclass
class SceneSnapshot:
    """Immutable versioned snapshot of grounded 3D scene elements."""

    snapshot_id: int
    frame_seq: int
    t: float
    elements: dict[str, SceneElement] = field(default_factory=dict)  # ref -> SceneElement

    def get(self, ref: str) -> SceneElement | None:
        return self.elements.get(ref)

    def by_obj_id(self, obj_id: int) -> SceneElement | None:
        for el in self.elements.values():
            if el.obj_id == obj_id:
                return el
        return None

    def lines(self) -> list[str]:
        return [el.describe() for el in sorted(self.elements.values(), key=lambda e: e.obj_id)]


@dataclass
class ActionReceipt:
    """Execution receipt returned by the physical controller authority."""

    ok: bool
    status: str  # "completed" | "preempted" | "fault" | "denied" | "budget" | "task_done" | "error"
    steps_executed: int = 0
    phys_onset_t: float | None = None
    finished_t: float | None = None
    fault_code: str = ""  # "", "empty_grasp", "proprio_slip", "proprio_stall", "stale_target", "safety_denied"
    detail: str = ""
    rebound_drift_m: float = 0.0
    held_ref: str | None = None
    end_proprio: ProprioState | None = None
    task_success: bool = False
