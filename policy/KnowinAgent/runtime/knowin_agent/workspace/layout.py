"""Strict episode-local temporary workspace containing ONLY single-channel task description."""

from __future__ import annotations

from pathlib import Path
import shutil


class EpisodeWorkspace:
    """Isolated temporary directory exposed to the agent container for a single episode."""

    def __init__(self, root: Path, *, detailed_instruction: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "scratch").mkdir(parents=True, exist_ok=True)
        # Single external text channel: Official Detail Description only.
        (self.root / "instruction.md").write_text(
            (detailed_instruction or "").strip() + "\n",
            encoding="utf-8",
        )

    def cleanup(self) -> None:
        if self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
