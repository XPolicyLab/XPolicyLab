"""Zero-Oracle Pre-Finish Visual, Proprioceptive & Independent Adversarial Critic Audit.

Strictly compliant with RoboDojo Rules 1 & 6:
- NEVER reads evaluator termination, scoring, or hidden simulator internals.
- Operates purely on public ``t=0`` proprioception, live calibrated RGB cameras, and side-by-side
  visual comparison against the official RGB preview demo's terminal frame (``t = 100%``).
- When an independent fresh-context ``visual_critic`` is attached by the host, invokes a zero-history
  skeptical auditor (max 2 audits per episode) to catch premature completion and confirmation bias.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from knowin_agent.agents.visual_critic import build_live_before_after_plate, build_wrists_plate
from knowin_agent.runtime.engine import RobotRuntime

MAX_CRITIC_CALLS = 2


def pre_finish_audit(rt: RobotRuntime, outcome: str) -> tuple[Optional[dict[str, Any]], list[Path]]:
    """Verify terminal engineering hygiene and invoke Independent Zero-History Visual Critic.

    Returns ``(None, [])`` when finish may proceed immediately, or ``(audit_dict, image_paths)``
    requesting corrective action or verification.
    """
    if outcome != "completed" or int(rt.tick) <= 0:
        return None, []

    last_motion = int(rt._last_active_motion_tick)
    if rt._last_gate_motion_tick == last_motion:
        return None, []

    last_hygiene = getattr(rt, "_last_hygiene_key", None)

    gov = rt.governor
    if gov.return_required:
        if not gov.at_origin():
            key = (last_motion, "arms_not_at_initial_pose")
            if last_hygiene != key:
                rt._last_hygiene_key = key
                return {
                    "status": "verification_required",
                    "reason": "arms_not_at_initial_pose",
                    "origin_distance": gov.origin_distance(),
                    "next": (
                        "return_required is True and arms are not within initial-pose tolerance. "
                        "Call return_home() inside exec (or call set_return_required(False) if the "
                        "Official Detail Description waives returning to initial poses), then re-verify."
                    ),
                }, []
        closed_arms = [a for a in rt.obs.arms if not gov.gripper_fully_open(a)]
        if closed_arms:
            key = (last_motion, "gripper_not_open")
            if last_hygiene != key:
                rt._last_hygiene_key = key
                return {
                    "status": "verification_required",
                    "reason": "gripper_not_open",
                    "arms": closed_arms,
                    "gripper_openings": {a: round(float(st.gripper_opening), 3) for a, st in rt.obs.arms.items()},
                    "next": (
                        "One or more grippers are not fully open while return_required is True. "
                        "Open both grippers and clear any snag (or call set_return_required(False) if terminal holding is required)."
                    ),
                }, []

    settled = int(rt._settled_ticks_since_motion)
    still_moving = float(getattr(rt, "_last_wait_motion_mad", 0.0)) > 3.5
    has_demo = rt.demo_analyzer.available()
    critic_fn = getattr(rt, "visual_critic", None)
    critic_active = (
        callable(critic_fn)
        and int(getattr(rt, "_critic_calls", 0)) < MAX_CRITIC_CALLS
        and getattr(rt, "_last_critic_motion_tick", None) != last_motion
    )

    if critic_active and (settled < 4 or still_moving):
        key = (last_motion, "scene_not_settled")
        if last_hygiene != key:
            rt._last_hygiene_key = key
            return {
                "status": "verification_required",
                "reason": "scene_not_settled",
                "settled_ticks_since_motion": settled,
                "scene_motion_mad": round(float(getattr(rt, "_last_wait_motion_mad", 0.0)), 2),
                "next": (
                    "Run wait(ticks=5) inside exec so all manipulated objects physically settle, "
                    "inspect the settled scene, and then call finish('completed') again."
                ),
            }, []

    # Independent Fresh-Context Adversarial Visual Critic (bounded max 2 audits/episode, zero Actor tool overhead).
    if critic_active:
        out_dir = (rt.run_dir / "images") if rt.run_dir is not None else Path("/tmp/knowin_agent_critic")
        out_dir.mkdir(parents=True, exist_ok=True)
        image_paths: list[Path] = []
        image_labels: list[str] = []
        demo_plate_info: dict[str, Any] = {}

        has_demo_wrists = False
        if has_demo:
            try:
                demo_plate_info, d_paths = rt.compare_with_demo_goal(focus_camera="head")
                for p in d_paths:
                    if not p.is_file():
                        continue
                    image_paths.append(p)
                    if "wrists" in p.name:
                        has_demo_wrists = True
                        image_labels.append(
                            "Side-by-side LIVE LEFT/RIGHT_WRIST vs OFFICIAL DEMO GOAL LEFT/RIGHT_WRIST (t=100%) "
                            "for close-up 3D orientation, polarity, edge/feature direction, and seating depth comparison"
                        )
                    else:
                        image_labels.append(
                            "Side-by-side LIVE HEAD FULL + ~3x LIVE CHANGED ROI ZOOM vs OFFICIAL DEMO GOAL FULL + ~3x DEMO GOAL ROI ZOOM"
                        )
            except Exception:
                pass
        else:
            ba_path = build_live_before_after_plate(rt, out_dir)
            if ba_path is not None and ba_path.is_file():
                image_paths.append(ba_path)
                image_labels.append("LIVE HEAD NOW vs INITIAL HEAD (t=0) + ~3x LIVE CHANGED ROI ZOOM")

        if not has_demo_wrists:
            wrists_path = build_wrists_plate(rt, out_dir)
            if wrists_path is not None and wrists_path.is_file():
                image_paths.append(wrists_path)
                image_labels.append("LIVE LEFT_WRIST and RIGHT_WRIST close-up views")

        if image_paths:
            rt._last_critic_motion_tick = last_motion
            rt._critic_calls = int(getattr(rt, "_critic_calls", 0)) + 1
            attempt_idx = int(rt._critic_calls)
            panel = gov.panel()
            evidence = {
                "attempt": attempt_idx,
                "instruction": rt.backend.detailed_instruction() or rt.backend.instruction() or "",
                "proprio": {
                    "tick": int(rt.tick),
                    "demo_reference_ticks": panel.get("demo_reference_ticks"),
                    "pace_target_ticks": panel.get("pace_target_ticks"),
                    "at_initial_pose": panel.get("at_initial_pose"),
                    "gripper_openings": {a: round(float(st.gripper_opening), 3) for a, st in rt.obs.arms.items()},
                    "settled_ticks_since_motion": settled,
                    "scene_motion_mad": round(float(getattr(rt, "_last_wait_motion_mad", 0.0)), 2),
                },
                "live_clusters_3d": [],
                "demo_3d_invariants": {},
                "image_paths": [str(p) for p in image_paths],
                "image_labels": image_labels,
            }
            verdict = critic_fn(evidence)
            if isinstance(verdict, dict) and "passed" in verdict:
                rt._last_gate_motion_tick = last_motion
                failed_clauses = list(verdict.get("failed_clauses") or [])
                if bool(verdict.get("passed")) and not failed_clauses:
                    return None, []
                feedback_imgs = [p for p in image_paths[:2] if p.is_file()]
                return {
                    "status": "critic_rejected",
                    "reason": "independent_visual_critic_found_unmet_clauses",
                    "critic_attempt": attempt_idx,
                    "max_critic_attempts": MAX_CRITIC_CALLS,
                    "confidence": verdict.get("confidence"),
                    "failed_clauses": failed_clauses,
                    "visual_evidence": verdict.get("visual_evidence", ""),
                    "fix_plan": verdict.get("fix_plan", ""),
                    "demo_comparison": demo_plate_info or None,
                    "next": (
                        "An independent zero-history Visual Critic inspected the live multi-view images and "
                        "flagged unmet requirement(s) above. Inspect the attached comparison views carefully: "
                        "fix every concrete defect cleanly, return_home(), wait(ticks=5), "
                        "and call finish('completed') again."
                    ),
                }, feedback_imgs

    # Fallback zero-oracle visual audit when no Critic is configured or Critic was unavailable.
    needs_demo_cmp = has_demo and not bool(rt._compared_demo_goal_after_motion)
    needs_3d_check = (not has_demo) and not bool(rt._verified_3d_after_motion)

    if settled < 4 or still_moving or needs_demo_cmp or needs_3d_check:
        rt._last_gate_motion_tick = last_motion
        plate_info: dict[str, Any] = {}
        plate_paths: list[Path] = []
        if has_demo:
            try:
                plate_info, plate_paths = rt.compare_with_demo_goal(focus_camera="head")
            except Exception:
                plate_info, plate_paths = {}, []
        return {
            "status": "verification_required",
            "reason": "post_motion_visual_and_settle_audit",
            "settled_ticks_since_motion": settled,
            "compared_demo_goal": bool(plate_paths),
            "verified_3d_after_motion": bool(rt._verified_3d_after_motion),
            "demo_comparison": plate_info or None,
            "next": (
                "Inspect the attached live-vs-demo terminal comparison image carefully against every clause "
                "of the Official Detail Description (seating depth, 3D pose and orientation, actuated state, "
                "object counts, and stability after wait(ticks=5)). "
                "If ANY visual discrepancy exists, fix it before finishing; "
                "if everything genuinely matches, call finish('completed') again."
            ),
        }, plate_paths

    return None, []
