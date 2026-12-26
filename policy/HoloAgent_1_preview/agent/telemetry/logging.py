"""holoagent-1-preview logging; level is configured at the CLI boundary."""

import logging


def configure_logging(level: str = "INFO") -> None:
    logger = logging.getLogger("XPolicyLab.policy.HoloAgent_1_preview.agent")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    if not logging.getLogger("XPolicyLab.policy.HoloAgent_1_preview.agent").handlers:
        configure_logging()
    return logging.getLogger(f"XPolicyLab.policy.HoloAgent_1_preview.agent.{name}")
