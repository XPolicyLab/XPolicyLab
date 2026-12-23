"""Built-in context policies."""

from XPolicyLab.policy.HoloAgent_1_preview.agent.context.policies.identity import IdentityContextPolicy
from XPolicyLab.policy.HoloAgent_1_preview.agent.context.policies.sliding_window import SlidingWindowPolicy

__all__ = ["IdentityContextPolicy", "SlidingWindowPolicy"]
