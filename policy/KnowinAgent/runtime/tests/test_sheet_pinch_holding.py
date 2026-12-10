"""Near-support closed jaws emit observation-only holding_evidence without falsely asserting holding != 'no'."""

from __future__ import annotations

from pathlib import Path

from knowin_agent.agents.context import format_live_context
from knowin_agent.backends.mock import MockBackend
from knowin_agent.perception.types import Mask
from knowin_agent.program.api import ProgramAPI
from knowin_agent.runtime.engine import RobotRuntime
from knowin_agent.runtime.motion import SHEET_PINCH_TIP_GAP_M


class _NoSeg:
    def segment(self, frame, query, *, min_score=0.4) -> list[Mask]:
        return []


def _runtime(tmp_path: Path):
    rt = RobotRuntime(MockBackend(), segmenter=_NoSeg(), depth_source=None, run_dir=tmp_path)
    return rt, ProgramAPI(rt, lambda _: None).namespace()


def test_close_at_support_emits_observation_only_holding_evidence(tmp_path: Path) -> None:
    rt, ns = _runtime(tmp_path)
    sup_z = float(rt.support_z)
    res = ns["move_to"]("right", [0.18, -0.15, sup_z + 0.004], yaw=0.0, pitch=90.0, frame="tip", avoid_obstacles=False)
    assert res["status"] == "tracking_reached"
    assert float(rt.fingertip_point("right")[2]) <= sup_z + SHEET_PINCH_TIP_GAP_M

    closed = rt.motion.set_gripper("right", 0.0, settle_steps=5)
    assert closed["grip_margin"] < 0.004
    # Must stay 'no' so rigid-object tactile probes (e.g. release_supported Stage 0) do not yank thin sheets back up.
    assert closed["holding"] == "no"
    assert closed["holding_evidence"]["state"] == "near_support_unverified"
    ctx = format_live_context(rt)
    assert "near_support_unverified" in ctx

    # Recomputed live from fingertip pose: lifting into open air clears the cue automatically.
    ns["move_to"]("right", [0.18, -0.15, sup_z + 0.06], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    lifted_hold = rt.motion.holding_state("right")
    assert lifted_hold["holding"] == "no"
    assert "holding_evidence" not in lifted_hold


def test_close_in_open_air_has_no_holding_evidence(tmp_path: Path) -> None:
    rt, ns = _runtime(tmp_path)
    sup_z = float(rt.support_z)
    res = ns["move_to"]("right", [0.18, -0.15, sup_z + 0.08], yaw=0.0, pitch=90.0, avoid_obstacles=False)
    assert res["status"] == "tracking_reached"
    closed = rt.motion.set_gripper("right", 0.0, settle_steps=5)
    assert closed["holding"] == "no"
    assert "holding_evidence" not in closed
