# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""The system prompt and the task card the model starts from.

The system prompt is loaded from ``prompts/<bench>/*.md`` in file-name order.
The RoboDojo task card is built strictly from public fields of the first live observation:
``obs["instruction"]``, optional ``obs["extra_info"]["detailed_instruction"]``, initial
arm poses from ``obs["state"]``, and the initial RGB camera frames. No task names, seeds,
layouts, step budgets, or per-task files are loaded or injected.
"""

from __future__ import annotations

from riemann_rua.resources import RESOURCE_ROOT
from riemann_rua.robot.control.chain import slide
from riemann_rua.adapters.robodojo.clean.driver import display_angles
from riemann_rua.robot.control.rig import ARMS, GRASP_REACH
from riemann_rua.adapters.robodojo.clean.state import CAMERAS, Snapshot

ROOT = RESOURCE_ROOT
PROMPTS = ROOT / "prompts"


def system_prompt(bench: str, variant: str | None = None) -> str:
    folder = PROMPTS / bench
    parts = [p for p in sorted(folder.glob("*.md")) if "." not in p.stem]
    if not parts:
        raise FileNotFoundError(f"no prompt files in {folder}")
    if variant:
        parts = [
            folder / f"{p.stem}.{variant}.md" if (folder / f"{p.stem}.{variant}.md").exists() else p
            for p in parts
        ]
    return "\n\n".join(p.read_text(encoding="utf-8").strip() for p in parts) + "\n"


def task_card(first: Snapshot, *, with_ladder: bool = False, with_skill: bool = False) -> tuple[str, dict]:
    """Build the initial task card strictly from whitelisted live observation fields.

    Includes both official public observation fields: ``obs["instruction"]`` (required for
    language-conditioned tasks such as pour/stack/classify_by_language whose per-episode
    target order or pairing is only in ``obs["instruction"]``) and optional
    ``obs["extra_info"]["detailed_instruction"]``.
    """
    del with_ladder, with_skill
    instruction_text = (first.instruction or "").strip()
    detailed = getattr(first, "detailed_instruction", None)
    detailed_text = detailed.strip() if isinstance(detailed, str) and detailed.strip() else ""
    has_detailed = bool(detailed_text and detailed_text != instruction_text)
    lines = [
        "# Task card",
        "",
        f"Instruction (from the benchmark; it is authoritative): {first.instruction!r}",
    ]
    lines.append('Start pose of each arm (the evaluator\'s "origin"; robot.home() returns to it):')
    for arm in ARMS:
        reading = first.arms[arm]
        pose = slide(reading.flange, GRASP_REACH)
        p, y, r = display_angles(pose[:3, :3])
        xyz = ", ".join(f"{v:.3f}" for v in pose[:3, 3])
        lines.append(
            f"- {arm}: grasp point ({xyz}), pitch {p:.0f} yaw {y:.0f} roll {r:.0f}, "
            f"gripper {reading.gripper:.2f}"
        )
    shown = [c for c in CAMERAS if c in first.images]
    lines.append(
        f"Pictures 1-{len(shown)} below: {', '.join(shown)} at the start (native resolution); they stay in the conversation."
    )
    if has_detailed:
        lines += ["", "## Official Detail Description", "", detailed_text]
    used = {"detailed_instruction": has_detailed, "ladder": False, "skill": False}
    return "\n".join(lines) + "\n", used
