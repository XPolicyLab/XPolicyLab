"""ProgramSession: executes sandboxed Python programs and manages episode-local skills."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from knowin_agent.core.recorder import RunRecorder
from knowin_agent.program.api import ProgramAPI
from knowin_agent.program.sandbox import Sandbox
from knowin_agent.program.skill_compiler import SkillCompiler
from knowin_agent.runtime.engine import RobotRuntime


class ProgramSession:
    """Owns the live sandbox, orthogonal SDK API, and episode-local skill compiler."""

    def __init__(self, runtime: RobotRuntime, *, recorder: Optional[RunRecorder] = None) -> None:
        self.rt = runtime
        self.recorder = recorder
        self.api = ProgramAPI(runtime, self._lookup_episode_skill)
        self.sandbox = Sandbox(self.api.namespace())
        self.compiler = SkillCompiler(self.sandbox, recorder=recorder)
        self.executions: int = 0
        self._track_cursor: int = 0

    def _lookup_episode_skill(self, name: str):
        skill = self.compiler.get(name)
        return None if skill is None else skill.fn

    def execute(self, code: str) -> tuple[dict[str, Any], list[Path]]:
        """Run one Python program inside the episode sandbox and return ``(receipt, new_images)``."""
        self.executions += 1
        self.api.begin_program()
        # Refresh calibrated support-plane scalars before each run.
        self.sandbox.globals["SUPPORT_Z"] = self.rt.support_z
        self.sandbox.globals["TABLE_Z"] = self.rt.support_z

        ticks_before = self.rt.backend.budget().ticks_used
        self._track_cursor = len(self.rt.executor.tracks)

        outcome = self.sandbox.execute(code)
        ticks_after = self.rt.backend.budget().ticks_used
        new_tracks = self.rt.executor.tracks[self._track_cursor :]
        images = self.rt.pop_pending_images()

        receipt = {
            "ok": outcome["ok"],
            "stop_reason": outcome["stop_reason"],
            "error": outcome["error"],
            "stdout": outcome["stdout"],
            "native_steps": {
                "before": ticks_before,
                "after": ticks_after,
                "used": max(0, ticks_after - ticks_before),
            },
            "calls": dict(self.api.call_counts),
            "tracks": new_tracks,
            "checkpoints": list(self.rt.checkpoints.log),
            "budget_panel": self.rt.governor.panel(),
            "registered_skills": self.compiler.names(),
        }
        return receipt, images

    def synthesize_skill(
        self,
        *,
        name: str,
        summary: str,
        phases: list[str],
        invariants: list[str],
        verification_gates: list[str],
        code: str,
    ) -> dict[str, Any]:
        return self.compiler.register(
            name=name,
            summary=summary,
            phases=phases,
            invariants=invariants,
            verification_gates=verification_gates,
            code=code,
        )

    def cleanup_episode_local(self) -> None:
        self.compiler.clear()
        self.sandbox.reset_user_state()
        self.rt.cleanup_episode_local()
