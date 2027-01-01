"""The ``Model`` class XPolicyLab loads for GigaBrain-Harness; each call is forwarded to a PolicyHost in the policy-server process."""

from __future__ import annotations

from XPolicyLab.model_template import ModelTemplate

if __package__:
    # Resolve this policy's RAASC package even if the standalone project is installed.
    from .RAASC.server.policy import PolicyHost
else:
    from RAASC.server.policy import PolicyHost


_SINGLE_ENV = "each policy server of GigaBrain-Harness drives a single environment (eval_batch: false)"


def _no_batches(*_ignored) -> None:
    raise NotImplementedError(_SINGLE_ENV)


class _HostSide(ModelTemplate):
    """Owns the PolicyHost (``model``, also reachable as ``host``) and passes calls on to it by name."""

    def __init__(self, deploy_cfg):
        host = PolicyHost(dict(deploy_cfg))
        super().__init__()  # the template's own setup (it clears ``model``)
        self.model = host

    @property
    def host(self) -> PolicyHost:
        return self.model

    def _forward(self, call: str, *args):
        return getattr(self.host, call)(*args)


class _OneEnvironment:
    """The batched calls, refused: one policy server per environment."""

    def update_obs_batch(self, obs_list):
        _no_batches(obs_list)

    def get_action_batch(self, env_idx_list=None):
        _no_batches(env_idx_list)


class Model(_OneEnvironment, _HostSide):
    """XPolicyLab's calls, each passed on to the PolicyHost (``model``, also reachable as ``host``)."""

    def reset(self):
        return self._forward("reset")

    def update_obs(self, obs):
        return self._forward("update_obs", obs)

    def get_action(self):
        return self._forward("get_action")

    def on_trial_end(self, result=None):
        return self._forward("on_trial_end", result)
