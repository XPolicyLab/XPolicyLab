"""RoboDojo competition adapter, RGB perception, ContactObserver, and compliance guard (v6.5)."""

from tvwla.robodojo.adapter import ArmProprio, NormalizedRoboDojoObs, RoboDojoAdapter
from tvwla.robodojo.agent import RoboDojoAgent, RoboDojoEnvSession, parse_in_episode_demo
from tvwla.robodojo.compliance import (
    CompetitionComplianceGuard,
    ComplianceViolationError,
    SystemFingerprint,
    collect_runtime_prompts,
    compute_system_fingerprint,
)
from tvwla.robodojo.contact_observer import ContactObservation, ContactObserver
from tvwla.robodojo.perception import RGBPerceptionResult, RoboDojoPinholeCamera, RoboDojoRGBPerceptor

__all__ = [
    "ArmProprio",
    "CompetitionComplianceGuard",
    "ComplianceViolationError",
    "ContactObservation",
    "ContactObserver",
    "NormalizedRoboDojoObs",
    "RGBPerceptionResult",
    "RoboDojoAdapter",
    "RoboDojoAgent",
    "RoboDojoEnvSession",
    "RoboDojoPinholeCamera",
    "RoboDojoRGBPerceptor",
    "SystemFingerprint",
    "collect_runtime_prompts",
    "compute_system_fingerprint",
    "parse_in_episode_demo",
]
