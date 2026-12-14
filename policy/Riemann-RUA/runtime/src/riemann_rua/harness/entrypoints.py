# SPDX-License-Identifier: Apache-2.0
"""Deployment bridge entry; lifecycle belongs to Riemann-RUA, not a second loop."""
from pathlib import Path

from riemann_rua.core.models.client import ModelClient
from riemann_rua.harness.config import HarnessSettings
from riemann_rua.harness.episode import HarnessEpisode


def play(bridge, info, cfg, result_dir, *, model_factory=None):
    """Run one clean RoboDojo XPolicyLab episode over the public observation bridge."""
    from riemann_rua.adapters.robodojo.xpl.session import RoboDojoSession

    session = RoboDojoSession(bridge, info)
    HarnessEpisode(
        session,
        HarnessSettings.from_config(cfg),
        Path(result_dir),
        model_config=cfg,
        model_factory=model_factory or ModelClient,
    ).run()
