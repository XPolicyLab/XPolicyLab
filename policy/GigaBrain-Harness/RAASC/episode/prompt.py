"""Text the model receives before its first reply: system prompt and task card.

The system prompt concatenates ``prompts/<bench>/`` basics.md and interface.md and resolves each ``{{format:name}}``
placeholder from code (episode/prompt_numbers.py), so no number quoted there is typed in by hand.  The task card is generated per
episode, using the instruction, arm poses and cameras of the opening Frame.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ..arms.judge import printed_angles
from ..arms.kinematics import advance
from ..core.frames import angles_text
from ..core.observation import CAMERA_NAMES, Frame
from ..core.scene_facts import GRASP_OFFSET, SIDES
from .prompt_numbers import fill

PROMPTS = Path(__file__).resolve().parents[2] / "prompts"
PARTS = ("basics", "interface")


def template(bench: str, part: str) -> str:
    """One part of the system prompt as written, placeholders and all."""
    return (PROMPTS / bench / f"{part}.md").read_text(encoding="utf-8").strip()


@lru_cache(maxsize=4)
def system_prompt(bench: str) -> str:
    """The rendered system prompt; an unresolved placeholder raises prompt_numbers.PromptError."""
    return "\n\n".join(fill(template(bench, part)) for part in PARTS) + "\n"


# -- the task card -----------------------------------------------------------------------------------------
def _start_line(arm: str, first: Frame) -> str:
    reading = first.arms[arm]
    pose = advance(reading.flange, GRASP_OFFSET)
    pitch, yaw, roll = printed_angles(pose[:3, :3])
    xyz = ", ".join(f"{v:.3f}" for v in pose[:3, 3])
    return f"- {arm} arm, gripper at {reading.gripper:.2f}: its grasp point is at ({xyz}) with {angles_text(f'{pitch:.0f}', f'{yaw:.0f}', f'{roll:.0f}')}"


def task_card(first: Frame) -> tuple[str, dict]:
    """Returns the card as text plus a small dict describing it, which goes into the records."""
    task, shown = first.info.get("task_name"), [cam for cam in CAMERA_NAMES if cam in first.images]
    lines = ["# Task card", "", f"Instruction: {first.instruction!r} (the benchmark's own words, and the standard you are judged by)"]
    lines += ["Each arm starts here (robot.go_home() brings it back to this pose):", *(_start_line(arm, first) for arm in SIDES),
              f"Shown below: what {', '.join(shown)} saw at the start, as pictures 1-{len(shown)} (kept for the whole conversation)."]
    return "\n".join(lines) + "\n", {"task": task}
