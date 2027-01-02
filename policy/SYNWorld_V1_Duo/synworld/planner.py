"""Episode-local visual memory and multimodal prompts for the subtask planner."""

import base64
import io
import math
import os
from collections import deque

import numpy as np
from PIL import Image

from . import REPLAN_STRIDE
from .processing.image import CAMERAS

SYSTEM = (
    "Select the immediate robot subtask from the task, time-ordered images and recent arm motion and gripper "
    "states. Each mosaic shows the main view above the left and right wrists. Times are relative to now at 25 "
    "Hz. Gripper states do not prove a grasp. Describe the task and relevant object state briefly in English in "
    "the thinking field. Return <plan>JSON</plan><decision>JSON</decision><instruction>English</instruction>. "
    "The decision includes action, slots and memory. Use NEW for an important event to save, KEEP for the same "
    "event already saved, NONE otherwise. Only NEW saves the current frame."
)
OFFSETS = (50, 32, 20, 12, 6, 0)


def _mosaic(obs: dict) -> str:
    """Build a PNG data URL from the three decoded RGB views, before the WAM crop."""
    canvas = Image.new("RGB", (480, 540))
    for i, name in enumerate(CAMERAS):
        view = Image.fromarray(obs["vision"][name]["color"])
        size = (480, 360) if i == 0 else (240, 180)
        origin = (0, 0) if i == 0 else ((i - 1) * 240, 360)
        canvas.paste(view.resize(size, Image.Resampling.LANCZOS), origin)
    buffer = io.BytesIO()
    canvas.save(buffer, format="PNG", compress_level=1)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _motion(poses: deque, offset: int) -> str:
    """Quantize displacement over up to 16 measured intervals in the robot frame."""
    if len(poses) == 1:
        return "unknown"
    delta = [float(poses[-1][i]) - float(poses[0][i]) for i in range(offset, offset + 3)]
    length = round(math.sqrt(sum(x * x for x in delta)), 6)
    if length < 0.01:
        return "negligible displacement"
    axis = max(range(3), key=lambda i: abs(delta[i]))
    direction = [("left", "right"), ("backward", "forward"), ("down", "up")][axis][delta[axis] > 0]
    size = "small" if length < 0.05 else "medium" if length < 0.15 else "large"
    return f"moving {direction} ({size})"


def _gripper(values: list[float]) -> str:
    """Describe changes in measured opening, including direction reversals."""
    if not all(0 <= x <= 1 for x in values):
        raise ValueError("Expected gripper positions in [0, 1]")
    end = "open" if values[-1] >= 0.90 else "closed" if values[-1] <= 0.10 else "partly open"
    if len(values) == 1:
        return end
    low = high = values[0]
    up = down = False
    for x in values[1:]:
        up |= round(x - low, 4) >= 0.12
        down |= round(high - x, 4) >= 0.12
        low, high = min(low, x), max(high, x)
    change = "changed direction" if up and down else "opened" if up else "closed" if down else "steady"
    return f"{change}, now {end}"


class PlannerHistory:
    """Keep the initial view, recent observations and up to six selected decision frames."""

    def __init__(self) -> None:
        self.poses = deque(maxlen=17)
        self.images: dict[int, str] = {}
        self.memory: deque[int] = deque(maxlen=6)

    def observe(self, obs: dict, tick: int) -> None:
        """Collect measured poses every tick, encoding only images needed by a future prompt."""
        goal = obs.get("instruction", obs.get("instructions"))
        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("Expected a nonempty RoboDojo instruction")
        if tick == 0:
            self.goal = goal.strip()
            detail = (obs.get("extra_info") or {}).get("detailed_instruction")
            # XPolicyLab's synthetic debug client only supplies the short goal.
            if detail is None and os.getenv("EVAL_ENV_TYPE") == "debug":
                self.task = self.goal
            elif isinstance(detail, str) and detail.startswith("## Description\n\n") and "\n\n## Scoring\n\n" in detail:
                self.task = f"{self.goal}\n{detail}"
            else:
                raise ValueError("Expected extra_info.detailed_instruction with Description and Scoring")
        elif goal.strip() != self.goal:
            raise ValueError("Task changed within an episode")

        # The planner uses reported end-effector poses. The WAM computes its own FK.
        state = obs["state"]
        pose = np.concatenate(
            [
                np.asarray(state[f"{side}_{field}"], dtype=np.float32).reshape(width)
                for side in ("left", "right")
                for field, width in (("ee_pose", 7), ("ee_joint_state", 1))
            ]
        )
        if not np.isfinite(pose).all():
            raise ValueError("Expected finite end-effector measurements")
        self.poses.append(pose)
        if any((tick + offset) % REPLAN_STRIDE == 0 for offset in OFFSETS):
            self.images[tick] = _mosaic(obs)
        expired = tick - max(OFFSETS) - 1
        if expired > 0 and expired not in self.memory:
            self.images.pop(expired, None)
        self.tick = tick

    def remember(self) -> None:
        """Save the decision frame, retaining the episode anchor even after FIFO eviction."""
        if len(self.memory) == self.memory.maxlen:
            oldest = self.memory.popleft()
            if oldest and oldest < self.tick - max(OFFSETS):
                del self.images[oldest]
        self.memory.append(self.tick)

    def messages(self) -> list[dict]:
        """Render each selected timestamp once with all its roles in chronological order."""
        content = [{"type": "text", "text": f"Task: {self.task}\nObservation history:\n"}]
        recent = {self.tick - d for d in OFFSETS if self.tick >= d}
        for index in sorted({0, *recent, *self.memory}):
            roles = []
            if index == 0:
                roles.append("initial")
            if index in self.memory:
                roles.append("memory")
            if index in recent:
                roles.append("current" if index == self.tick else "recent")
            content.append({"type": "text", "text": f"dt={index - self.tick} {'+'.join(roles)}\n"})
            content.append({"type": "image_url", "image_url": {"url": self.images[index]}})

        arms = []
        for side, offset in (("Left", 0), ("Right", 8)):
            grip = _gripper([round(float(row[offset + 7]), 4) for row in self.poses])
            arms.append(f"{side} arm {_motion(self.poses, offset)}, gripper {grip}.")
        content.append({"type": "text", "text": "\nRecent robot state: " + " ".join(arms)})
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
