"""Registry of robot adapters for Galbot-RUA.

Each robot module defines a module-level ``ADAPTER`` describing the robot class,
the host module, and the contract wording.  ``get_adapter(name)`` imports the
module lazily so a robot whose dependencies are missing does not break others.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

ROBOTS: tuple[str, ...] = (
    "robodojo",
    "robodojo_xpl_rgb",
)


@dataclass(frozen=True)
class RobotAdapter:
    """What the host and the prompt need to know about one robot."""

    #: Robot adapter name.
    name: str
    #: The policy-facing robot class (a :class:`galbot_rua.runtime._robot.RobotBase`).
    robot_cls: type
    #: Host module path.
    host: str
    #: Knowledge stem.
    knowledge: str
    #: Short description of the robot.
    blurb: str
    #: Optional guides subdirectory.
    guides_subdir: str = ""
    guide_names: tuple[str, ...] = ()
    #: Example ``robo.show(...)`` calls quoted by the on-demand image note.
    show_examples: str = "`robo.show(<camera>)`"
    #: Services the robot object is bound to besides the simulator, as a
    #: phrase: "a SAM 3.1 segmentation service".
    services: str = ""
    #: The same phrase under the ``no-vla`` primitive set.
    services_novla: str = ""

    @property
    def cameras(self) -> tuple[str, ...]:
        return tuple(getattr(self.robot_cls, "CAMERAS", ()))

    @property
    def live_success(self) -> bool:
        """Whether the benchmark reports task success while the episode runs.

        True when the robot class has ``done`` (and ``terminated`` flags on its
        results).  False when success is judged only after the episode finishes
        (RoboDojo declares ``done`` absent).
        """
        return "done" not in getattr(self.robot_cls, "ABSENT_MEMBERS", ())

    def host_module(self) -> Any:
        return importlib.import_module(self.host)


def get_adapter(name: str) -> RobotAdapter:
    """Return the adapter of robot ``name`` (one of :data:`ROBOTS`)."""

    if name not in ROBOTS:
        raise ValueError(f"unknown robot {name!r}; known: {ROBOTS}")
    module = importlib.import_module(f"galbot_rua.runtime.{name}")
    adapter = getattr(module, "ADAPTER", None)
    if not isinstance(adapter, RobotAdapter):
        raise ImportError(f"galbot_rua.runtime.{name} defines no ADAPTER")
    return adapter


__all__ = ["ROBOTS", "RobotAdapter", "get_adapter"]
