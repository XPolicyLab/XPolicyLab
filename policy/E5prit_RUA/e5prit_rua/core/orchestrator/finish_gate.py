"""Terminal completion guard checking homing, scene settling, and optional visual audit."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from e5prit_rua.core.orchestrator.critic import compose_before_after_plate, compose_wrists_plate

if TYPE_CHECKING:
    from e5prit_rua.core.engine.controller import ManipulationEngine

MAX_AUDIT_CALLS = 2
_SETTLE_TICK_FLOOR = 4
_SETTLE_MAD_CEILING = 3.5


def _opening_snapshot(engine: ManipulationEngine) -> dict[str, float]:
    return {aid: round(float(st.gripper_opening), 3) for aid, st in engine.obs.arms.items()}


def _check_homing_state(engine: ManipulationEngine) -> Optional[dict[str, Any]]:
    governor = engine.governor
    if not governor.return_required:
        return None
    if not governor.at_origin():
        return {
            "status": "verification_required",
            "reason": "arms_not_at_initial_pose",
            "origin_distance": governor.origin_distance(),
            "next": (
                "Arms sit beyond the start-pose tolerance while homing remains active. "
                "Call home_arms() via run_code—or pass configure_end_homing(False) where the Official Detail Description "
                "waives returning home—and re-verify."
            ),
        }
    unopened = [aid for aid in engine.obs.arms if not governor.gripper_fully_open(aid)]
    if unopened:
        return {
            "status": "verification_required",
            "reason": "gripper_not_open",
            "arms": unopened,
            "gripper_openings": _opening_snapshot(engine),
            "next": (
                "Both jaws must be open when homing stays active, yet at least one remains closed. "
                "Open both jaws and resolve any obstruction (otherwise call configure_end_homing(False) "
                "only when holding at the end is expressly asked for)."
            ),
        }
    return None


def _check_settle_state(
    settled_ticks: int,
    motion_mad: float,
) -> Optional[dict[str, Any]]:
    if settled_ticks >= _SETTLE_TICK_FLOOR and motion_mad <= _SETTLE_MAD_CEILING:
        return None
    return {
        "status": "verification_required",
        "reason": "scene_not_settled",
        "settled_ticks_since_motion": settled_ticks,
        "scene_motion_mad": round(motion_mad, 2),
        "next": (
            "Run wait(steps=5) in run_code to let contacts come to rest, "
            "review the settled frames, then call complete_episode(status='completed', report=...) again."
        ),
    }


def _collect_audit_images(
    engine: ManipulationEngine,
    has_reference: bool,
) -> tuple[list[Path], list[str], dict[str, Any]]:
    img_dir = (engine.run_dir / "images") if engine.run_dir is not None else Path("/tmp/e5prit_rua_audit")
    img_dir.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    captions: list[str] = []
    cmp_meta: dict[str, Any] = {}
    saw_ref_wrists = False

    if has_reference:
        try:
            cmp_meta, ref_files = engine.verify_goal_visual(focus_camera="head")
            for item in ref_files:
                if not item.is_file():
                    continue
                files.append(item)
                if "wrists" in item.name:
                    saw_ref_wrists = True
                    captions.append(
                        "Side-by-side LIVE LEFT/RIGHT_WRIST vs REFERENCE GOAL LEFT/RIGHT_WRIST (t=100%) "
                        "for detailed seating, alignment, and orientation inspection"
                    )
                else:
                    captions.append("Side-by-side LIVE HEAD FULL + ROI ZOOM vs REFERENCE GOAL FULL + ROI ZOOM")
        except Exception:
            pass
    else:
        ba_plate = compose_before_after_plate(engine, img_dir)
        if ba_plate is not None and ba_plate.is_file():
            files.append(ba_plate)
            captions.append("LIVE HEAD NOW vs INITIAL HEAD (t=0) + CHANGED ROI ZOOM")

    if not saw_ref_wrists:
        wrist_plate = compose_wrists_plate(engine, img_dir)
        if wrist_plate is not None and wrist_plate.is_file():
            files.append(wrist_plate)
            captions.append("LIVE LEFT_WRIST and RIGHT_WRIST close-up views")
    return files, captions, cmp_meta


def _invoke_visual_audit(
    engine: ManipulationEngine,
    auditor: Any,
    motion_tick: int,
    has_reference: bool,
    settled_ticks: int,
    motion_mad: float,
) -> tuple[bool, Optional[dict[str, Any]], list[Path]]:
    """Return ``(handled, rejection_payload, reply_images)`` from the external auditor."""
    files, captions, cmp_meta = _collect_audit_images(engine, has_reference)
    if not files:
        return False, None, []

    engine._last_critic_motion_tick = motion_tick
    run_count = int(getattr(engine, "_critic_calls", 0)) + 1
    engine._critic_calls = run_count
    pace = engine.governor.panel()
    bundle = {
        "attempt": run_count,
        "instruction": engine.backend.detailed_instruction() or engine.backend.instruction() or "",
        "telemetry": {
            "tick": int(engine.tick),
            "demo_reference_ticks": pace.get("demo_reference_ticks"),
            "pace_target_ticks": pace.get("pace_target_ticks"),
            "at_initial_pose": pace.get("at_initial_pose"),
            "gripper_openings": _opening_snapshot(engine),
            "settled_ticks_since_motion": settled_ticks,
            "scene_motion_mad": round(motion_mad, 2),
        },
        "live_clusters_3d": [],
        "demo_3d_invariants": {},
        "image_paths": [str(fp) for fp in files],
        "image_labels": captions,
    }
    decision = auditor(bundle)
    if not isinstance(decision, dict) or type(decision.get("passed")) is not bool:
        return False, None, []

    raw_clauses = decision.get("failed_clauses")
    defects = list(raw_clauses) if isinstance(raw_clauses, list) else []
    if decision["passed"] is True and not defects:
        engine._last_passed_gate_motion_tick = motion_tick
        engine._last_critic_rejection = None
        return True, None, []
    rejection = {
        "status": "critic_rejected",
        "reason": "independent_visual_critic_found_unmet_clauses",
        "critic_attempt": run_count,
        "max_critic_attempts": MAX_AUDIT_CALLS,
        "confidence": decision.get("confidence"),
        "failed_clauses": defects,
        "visual_evidence": decision.get("visual_evidence", ""),
        "fix_plan": decision.get("fix_plan", ""),
        "demo_comparison": cmp_meta or None,
        "next": (
            "Visual review identified unmet clauses listed above. "
            "Inspect the attached plates, address each issue, run home_arms() and "
            "wait(steps=5), then call complete_episode(status='completed', report=...) again."
        ),
    }
    reply_imgs = [fp for fp in files[:2] if fp.is_file()]
    engine._last_critic_rejection = (motion_tick, rejection, reply_imgs)
    return True, rejection, reply_imgs


def _fallback_verification(
    engine: ManipulationEngine,
    motion_tick: int,
    has_reference: bool,
    settled_ticks: int,
    motion_mad: float,
) -> tuple[Optional[dict[str, Any]], list[Path]]:
    lack_ref = has_reference and not bool(engine._compared_demo_goal_after_motion)
    lack_3d = (not has_reference) and not bool(engine._verified_3d_after_motion)
    if not (settled_ticks < _SETTLE_TICK_FLOOR or motion_mad > _SETTLE_MAD_CEILING or lack_ref or lack_3d):
        engine._last_passed_gate_motion_tick = motion_tick
        return None, []
    cmp_meta: dict[str, Any] = {}
    cmp_files: list[Path] = []
    if has_reference:
        try:
            cmp_meta, cmp_files = engine.verify_goal_visual(focus_camera="head")
        except Exception:
            cmp_meta, cmp_files = {}, []
    return {
        "status": "verification_required",
        "reason": "post_motion_visual_and_settle_audit",
        "settled_ticks_since_motion": settled_ticks,
        "compared_demo_goal": bool(cmp_files),
        "verified_3d_after_motion": bool(engine._verified_3d_after_motion),
        "demo_comparison": cmp_meta or None,
        "next": (
            "Inspect the attached comparison plate against each requirement in the Official Detail Description "
            "(depth, 3D pose, facing direction, actuator state, counts, and post-wait(steps=5) stability). "
            "Correct any discrepancy before calling complete_episode(status='completed', report=...) again."
        ),
    }, cmp_files


def evaluate_completion_gate(engine: ManipulationEngine, outcome: str) -> tuple[Optional[dict[str, Any]], list[Path]]:
    """Verify homing, settling, and independent visual evidence before accepting completion."""
    if outcome != "completed":
        return None, []

    motion_tick = int(engine._last_active_motion_tick)
    if getattr(engine, "_last_passed_gate_motion_tick", None) == motion_tick:
        return None, []

    cached_rej = getattr(engine, "_last_critic_rejection", None)
    if isinstance(cached_rej, tuple) and len(cached_rej) == 3 and cached_rej[0] == motion_tick:
        return dict(cached_rej[1]), list(cached_rej[2])

    homing_issue = _check_homing_state(engine)
    if homing_issue is not None:
        return homing_issue, []

    settled_ticks = int(engine._settled_ticks_since_motion)
    motion_mad = float(getattr(engine, "_last_wait_motion_mad", 0.0))
    has_reference = engine.clip_analyzer.available()
    auditor = getattr(engine, "visual_critic", None)
    can_audit = (
        callable(auditor)
        and int(getattr(engine, "_critic_calls", 0)) < MAX_AUDIT_CALLS
        and getattr(engine, "_last_critic_motion_tick", None) != motion_tick
    )

    if can_audit:
        settle_issue = _check_settle_state(settled_ticks, motion_mad)
        if settle_issue is not None:
            return settle_issue, []
        handled, rejection, reply_imgs = _invoke_visual_audit(
            engine, auditor, motion_tick, has_reference, settled_ticks, motion_mad
        )
        if handled:
            return rejection, reply_imgs

    return _fallback_verification(engine, motion_tick, has_reference, settled_ticks, motion_mad)
