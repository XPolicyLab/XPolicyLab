import dataclasses

from omegaconf import OmegaConf


def merge_framework_config(default_config_cls, cfg):
    cfg.framework = OmegaConf.merge(dataclasses.asdict(default_config_cls()), cfg.framework)
    return cfg
