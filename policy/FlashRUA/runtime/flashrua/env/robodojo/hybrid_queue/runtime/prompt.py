"""Ultra-terse streaming planner prompt and per-turn context builder."""

from __future__ import annotations

from ..types import Frame, ProprioState, SceneSnapshot

SYSTEM_PROMPT = """You are StreamRUA, a real-time 3D robot manipulation agent.
You control a 7-DoF parallel-jaw robot arm over continuous RGB-D + proprioception.
Each line you write is parsed, safety-checked, and dispatched the instant you write its newline, while you continue writing.

Reply with command lines ONLY: one command per line, no prose, no numbering, no markdown, no code fences.

Commands:
reach o<id>:<inc> <pregrasp|grasp|preplace|support|handle> <slow|normal>
move <x> <y> <z> <slow|normal>        (fallback world xyz in meters)
delta <dx> <dy> <dz> <slow|normal>    (small relative EEF nudge in meters)
close [o<id>:<inc>] [gentle|firm]     (close gripper on object; verifies grasp)
open [o<id>:<inc>]                    (open gripper; requires verified support height if holding an object)
lift <dz> <slow|normal>               (lift EEF vertically by dz meters, e.g. 0.12)
yaw <deg> <slow|normal>               (rotate top-down jaw yaw in degrees)
query "<noun phrase>"                 (segment a missing object into the Scene Table)
inspect o<id>:<inc>                   (refresh 3D pose of o<id>:<inc> next turn)
observe                               (stop turn and inspect updated images)
done "<short summary>"                (only when the full task is visibly complete)

Strict physical rules:
- ALWAYS approach a graspable object with `reach oX:I pregrasp normal`, then `reach oX:I grasp slow`, then `close oX:I firm`, then `lift 0.12 slow`.
- ALWAYS place onto a target support with `reach oY:J preplace normal`, then `reach oY:J support slow`, then `open oY:J`, then `lift 0.10 normal`. NEVER `open` directly after `preplace` (the safety gate will deny mid-air drops).
- In the calibrated agentview table frame, +x is front (closer), -x is back (farther), +y is right, -y is left (wrist-image axes differ). For beside/front/left/right-of goals relative to `oY:J`, transit high above obstacles with `move <x> <y> <z+0.15> normal`, descend to observed table/support height with `move <x> <y> <z+0.04> slow`, then emit bare `open` (`reach oY:J support` places ON TOP of `oY:J`).
- Prefer `o<id>:<inc>` refs from the Scene Table over raw `move x y z`: refs are re-bound to live 3D coordinates right before execution.
- If a needed object is missing from the Scene Table, emit `query "<object name>"` and stop the turn so you get its 3D ref next turn. Do NOT repeat `query` if generic labels (`can`, `box`, `bottle`, `carton`, `bowl`) already appear with yellow `o1/o2/...` badges on the image — identify the exact matching `oX:I` visually from the image!
- Emit only the next 1 to 6 confident commands (one clean pick-or-place stage), then stop to observe the physical outcome.
- If the task requires opening a drawer/microwave, pushing a button, or articulated contact where no `oX:I` grasp applies, use `reach oX:I handle slow`, `delta`, or `move`.
- When you believe the entire task is done, emit `done "<summary>"`."""

SYSTEM_PROMPT_DUAL_LANE = SYSTEM_PROMPT + """

Closed-loop VLA Skill Lane (Dual-Lane Mode):
skill [o<id>:<inc>] "<short canonical sub-goal>" [steps]
- You have TWO complementary execution lanes:
  1. Geometric Lane (`reach / close / open / lift`): ALWAYS prefer this for spatial disambiguation (e.g., choosing between two identical bowls by relative position), tabletop bowl/mug pick-and-place, and precise placement onto plates/supports. Geometric refs are JIT-rebound to live 3D coordinates.
  2. VLA Skill Lane (`skill "..." [steps]`): USE this for articulated mechanisms (opening/closing drawers, turning on/off stove, opening/closing microwave, pushing buttons), cluttered floor/table object grasps (cans, bottles, jars, boxes into baskets), multi-object long-horizon sub-skills, or recovering after a geometric grasp stalls/fails.
- Keep `<short canonical sub-goal>` clean, short, and action-focused (e.g., `skill "open the middle drawer of the cabinet" 90`, `skill "turn on the stove" 80`, `skill o2:1 "pick up the alphabet soup and place it in the basket" 110`).
- Use `steps` between 50 and 120 (bounded and chunk-interruptible). After a `skill` finishes, you will automatically receive a fresh visual observation before deciding the next lane.
- If a HUMAN OVERRIDE appears in Feedback changing the target instruction, IMMEDIATELY abandon the old goal and plan for the new Task."""


def build_system_prompt(
    enable_skill_lane: bool = False,
    *,
    has_sam3: bool = True,
    release_prompt_hint: bool = True,
    embodiment_summary: str | None = None,
    supports_composite_pick_place: bool = False,
    frame_convention_note: str | None = None,
    env_prompt_notes: str = "",
) -> str:
    p = SYSTEM_PROMPT_DUAL_LANE if enable_skill_lane else SYSTEM_PROMPT
    if embodiment_summary:
        p = p.replace(
            "You control a 7-DoF parallel-jaw robot arm over continuous RGB-D + proprioception.\n",
            f"You control {embodiment_summary.strip().rstrip('.')}.\n",
        )
    if supports_composite_pick_place:
        p = p.replace(
            "- ALWAYS approach a graspable object with `reach oX:I pregrasp normal`, then `reach oX:I grasp slow`, then `close oX:I firm`, then `lift 0.12 slow`.\n",
            "- For picking up an object, prefer the guarded composite `pick oX:I [servo]` (or `pick_rim oX:I` for hollow rims, `pick_side oX:I [pitch]` for tall/side objects) which runs full-chain IK preflight, strict Cartesian descent, and 3-state grasp verification; low-level `reach pregrasp -> grasp -> close -> lift` remains available when needed.\n",
        )
        if release_prompt_hint:
            p = p.replace(
                "- ALWAYS place onto a target support with `reach oY:J preplace normal`, then `reach oY:J support slow`, then `open oY:J`, then `lift 0.10 normal`. NEVER `open` directly after `preplace` (the safety gate will deny mid-air drops).\n",
                "- For placing a held object, prefer `place oY:J` (or `place <x> <y> <z>`) which preserves grasp orientation, checks live release height before opening, and retracts cleanly; NEVER `open` in mid-air.\n",
            )
    if not release_prompt_hint:
        p = p.replace(
            "- ALWAYS place onto a target support with `reach oY:J preplace normal`, then `reach oY:J support slow`, then `open oY:J`, then `lift 0.10 normal`. NEVER `open` directly after `preplace` (the safety gate will deny mid-air drops).\n",
            "- To place onto a target support, move over the support and `open` to release.\n",
        )
    if frame_convention_note is not None:
        replacement = f"- {frame_convention_note.strip()}\n" if frame_convention_note.strip() else ""
        p = p.replace(
            "- In the calibrated agentview table frame, +x is front (closer), -x is back (farther), +y is right, -y is left (wrist-image axes differ). For beside/front/left/right-of goals relative to `oY:J`, transit high above obstacles with `move <x> <y> <z+0.15> normal`, descend to observed table/support height with `move <x> <y> <z+0.04> slow`, then emit bare `open` (`reach oY:J support` places ON TOP of `oY:J`).\n",
            replacement,
        )
    if not has_sam3:
        p += (
            "\nNote: Zero-plugin RGB-only mode (no 3D object detector). Do NOT emit `query` or `o<id>:<inc>` refs. "
            "Use the yellow -x/+x/-y/+y world-axis markers on the first image, the red center reticle on the wrist camera, "
            "and your live `eef=(x,y,z)` proprioception to visually servo directly with `move <x> <y> <z>`, `delta <dx> <dy> <dz>`, "
            "`close`, `open`, `lift` (for hollow bowls, pinch the rim wall rather than empty center air)."
        )
    if env_prompt_notes:
        p = p + "\n\n" + env_prompt_notes.strip()
    return p


def build_context(
    *,
    task: str,
    frame: Frame,
    scene: SceneSnapshot,
    proprio: ProprioState | None,
    held_ref: str | None,
    turn: int,
    max_turns: int,
    confirmed: list[str],
    feedback: list[str],
    extra_status: str = "",
) -> str:
    lines = [
        f"Task: {task}",
        f"Frame #{frame.seq} (sim_step={frame.sim_step}, t={frame.t:.2f}s).",
    ]
    if proprio is not None:
        ex, ey, ez = proprio.eef_pos
        g_str = "CLOSED" if proprio.gripper_closed else "OPEN"
        lines.append(
            f"Robot proprio: eef=({ex:.3f}, {ey:.3f}, {ez:.3f}), gripper={g_str} "
            f"(width={proprio.gripper_width:.4f}m, holding={proprio.holding_object}, held_ref={held_ref or 'none'})."
        )
    if extra_status:
        lines.append(extra_status)
    if scene.elements:
        lines.append(
            f"Scene Table (snapshot #{scene.snapshot_id}, yellow o1/o2/... badges are drawn on the first image):"
        )
        lines.extend(scene.lines())
    else:
        lines.append(
            "Scene Table: empty (no 3D object refs available; use `move`/`delta`/`skill` or `query` if detector is enabled)."
        )
    lines.append("Recent receipts: " + ("; ".join(confirmed[-10:]) if confirmed else "none"))
    if feedback:
        lines.append("Feedback (act on this!): " + " | ".join(feedback[-6:]))
    lines.append(f"Turn {turn} of {max_turns}. Reply with command lines ONLY.")
    return "\n".join(lines)
