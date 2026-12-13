"""v6.5 residual authority gate: separate *how surprising* a contact is from *how trustworthy* the model is.

    delta_a_t = g_phase * g_confidence * g_risk * pi_theta(z_t)

v6.0 used g(s) = clip((s - s0) / (s1 - s0), g_min, 1): the larger the Mini-TWM prediction error, the larger
the residual authority. But a large error can equally mean the model is outside its training distribution.
The gate below therefore:

* g_phase      : phase-specific authority (no residual in free-space approach/retract, full at grasp/lift)
* g_confidence : decreases with the model's own predicted variance AND with out-of-distribution surprise
* g_risk       : small residual when contact is stable, full authority only for *credible* slip risk
                 (high slip probability while the model is confident)

and classifies each reflex tick into one of four modes:

    STABLE    -> small residual
    CORRECT   -> boosted targeted correction (credible slip risk)
    CAUTIOUS  -> low authority + slow nominal trajectory + request slow-loop verification
    ABORT     -> contact anomaly: preempt and hand over to RSI
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from tvwla.config import ResidualGatingConfig


class GateMode(str, Enum):
    STABLE = "STABLE"
    CORRECT = "CORRECT"
    CAUTIOUS = "CAUTIOUS"
    ABORT = "ABORT"


@dataclass(frozen=True)
class GateDecision:
    scale: float
    mode: GateMode
    g_phase: float
    g_confidence: float
    g_risk: float
    time_scale: float = 1.0


def _ramp_down(x: float, lo: float, hi: float, floor: float) -> float:
    """1 below lo, linearly to `floor` at hi."""
    if hi <= lo:
        return 1.0 if x <= lo else floor
    t = float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))
    return float(1.0 - t * (1.0 - floor))


class ResidualAuthorityGate:
    """Zero-parameter gate combining phase, model confidence and credible risk."""

    def __init__(self, cfg: Optional[ResidualGatingConfig] = None, soft_force_n: float = 12.0, hard_force_n: float = 22.0) -> None:
        self.cfg = cfg or ResidualGatingConfig()
        self.soft_force_n = float(soft_force_n)
        self.hard_force_n = float(hard_force_n)
        self._abort_ticks = 0

    def reset(self) -> None:
        self._abort_ticks = 0

    def confidence(self, surprise: float, mean_log_var: float) -> float:
        c = self.cfg
        g_var = _ramp_down(float(mean_log_var), c.logvar_conf_lo, c.logvar_conf_hi, c.conf_min)
        g_ood = _ramp_down(float(surprise), c.surprise_ood_lo, c.surprise_ood_hi, c.conf_min)
        return float(max(c.conf_min, g_var * g_ood))

    def decide(
        self,
        phase: str,
        surprise: float,
        slip_prob: float,
        mean_log_var: float,
        normal_force_n: float = 0.0,
        enabled: bool = True,
    ) -> GateDecision:
        c = self.cfg
        g_phase = float(c.phase_gains.get(phase, 0.5))
        g_conf = self.confidence(surprise, mean_log_var)
        credible = slip_prob >= c.slip_credible_prob and g_conf >= c.min_conf_for_boost
        if credible:
            g_risk = 1.0
        else:
            # Smoothly grow from stable_gain toward 1 with slip probability, scaled by confidence
            g_risk = float(c.stable_gain + (1.0 - c.stable_gain) * np.clip(slip_prob, 0.0, 1.0) * g_conf)

        # Contact anomaly: extreme surprise together with strong physical evidence (force) for several ticks
        force_thr = self.soft_force_n + c.abort_force_ratio * (self.hard_force_n - self.soft_force_n)
        anomalous = c.abort_enabled and surprise >= c.abort_surprise and normal_force_n >= force_thr and g_phase > 0.0
        self._abort_ticks = self._abort_ticks + 1 if anomalous else 0
        if self._abort_ticks >= c.abort_consecutive_ticks:
            return GateDecision(0.0, GateMode.ABORT, g_phase, g_conf, g_risk, time_scale=0.0)

        if not enabled:
            return GateDecision(0.0, GateMode.STABLE, g_phase, g_conf, g_risk)

        scale = float(np.clip(g_phase * g_conf * g_risk, 0.0, 1.0))
        if g_phase > 0.0 and g_conf < c.cautious_conf:
            return GateDecision(scale, GateMode.CAUTIOUS, g_phase, g_conf, g_risk, time_scale=c.cautious_time_scale)
        if credible and g_phase > 0.0:
            return GateDecision(scale, GateMode.CORRECT, g_phase, g_conf, g_risk)
        return GateDecision(scale, GateMode.STABLE, g_phase, g_conf, g_risk)
