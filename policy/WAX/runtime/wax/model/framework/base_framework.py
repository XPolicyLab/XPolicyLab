"""WAX inference model construction."""
from torch import nn


class baseframework(nn.Module):
    """Base class for the inference-only WAX network."""


def build_framework(cfg):
    from wax.model.framework.core.WAX import WAXFramework

    if cfg.framework.name != "WAX" or cfg.framework.variant != "joint_idm":
        raise ValueError("Expected the WAX joint_idm checkpoint")
    return WAXFramework(cfg)
