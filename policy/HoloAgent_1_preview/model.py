"""Use the upstream HWM0 network and stateless infer_context endpoint."""

from XPolicyLab.policy.HWM0.model import Model as HWM0Model


class Model(HWM0Model):
    """Inherit the ModelTemplate contract and HWM0's context inference RPC."""
