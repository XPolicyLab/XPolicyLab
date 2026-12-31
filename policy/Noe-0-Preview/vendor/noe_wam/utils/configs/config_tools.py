# Configuration Toolbox
# Author: Binhua Zuo

"""Provide the frozen config_tools implementation.

Provenance:
    Internal source: archived NOE extraction (F088).
    Source SHA256: c9456f495890527fb0abbf68996f2b191e7b949f8475469017e4c5ea2f26a944.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F088 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

import importlib
import json
import sys
from pathlib import Path

import yaml
from easydict import EasyDict as edict
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ValidationError

from ..logger import Logging

logger = Logging.init_lib_logger("config_tool")

BASE_KEY = "_BASE_"
BASE_MODEL_KEY = "_BaseModel_"
MODULE_KEY = "_module_"

__all__ = ["setup_config", "load_cfg", "update_config", "load_omega_config_with_base"]


def setup_config(config):
    """Set up config from (json, yaml) file or edict.
    If config contains key of '_BaseModel_', such as _BaseModel_='infer.classify.ClassifyBase',
        it will generate a config of ClassifyBase.

    Args:
        config (str or edict): config file path or config.

    Returns:
        edict or a pydantic model: generated config from file.

    Provenance:
        Extracted from archived NOE source::setup_config; see module provenance (F088).
    """
    if isinstance(config, str):
        if not Path(config).exists():
            logger.error(f"Config file doesn't exist: {config}")
            return
        config = load_cfg(config)
    if BASE_MODEL_KEY in config:
        base_model = config.pop(BASE_MODEL_KEY)
        module, name = base_model.rsplit(".", 1)
        sys.path.append(str(Path(__file__).parents[2]))
        if module.startswith("infer."):
            module = __name__.rsplit(".", 1)[0] + "." + module
        try:
            ConfigModel = getattr(importlib.import_module(module), name)()
            ConfigModel.update_from_dict(config, strict=False)
            config = ConfigModel
        except ModuleNotFoundError:
            logger.warning(
                f"Config module '{module}' not found, will skip setting up a config model."
            )
        except ValidationError as e:
            logger.error(f"Config validation failed: {e}.")
            return
    else:
        logger.warning(
            "Please specify `_BaseModel_` in your config, \
            to generate config from a ConfigModel."
        )

    return config


def load_yaml_with_base(file_path):
    """Load yaml with base file(s) defined in _BASE_.

    Supports single base (str) or multiple bases (list).
    When a list is provided, bases are merged in order (later overrides earlier),
    then the child config overrides everything.

    Examples:
        _BASE_: ../framework/qwen_pi.yaml           # single base
        _BASE_:                                       # multiple bases
          - ../framework/qwen_pi.yaml
          - ../framework/depth_distill.yaml

    Args:
        file_path (str): yaml file path.

    Returns:
        edict: loaded yaml config with all bases merged.

    Provenance:
        Extracted from archived NOE source::load_yaml_with_base; see module provenance (F088).
    """
    cfg = yaml.full_load(Path(file_path).open())
    cfg = edict(cfg)

    if BASE_KEY in cfg:
        base_cfg_files = cfg[BASE_KEY]
        del cfg[BASE_KEY]

        # Normalize to list
        if isinstance(base_cfg_files, str):
            base_cfg_files = [base_cfg_files]

        # Merge bases in order (later bases override earlier ones)
        merged_base = edict()
        for base_file in base_cfg_files:
            if not Path(base_file).exists():
                base_file = str(Path(file_path).parent / base_file)
            base_cfg = load_yaml_with_base(base_file)
            update_dict(merged_base, base_cfg)

        # Child config overrides all bases
        update_dict(merged_base, cfg)
        cfg = merged_base
    return cfg


def _edict_to_dict(obj):
    """Recursively convert edict (EasyDict) to plain dict for OmegaConf compatibility.

    Provenance:
        Extracted from archived NOE source::_edict_to_dict; see module provenance (F088).
    """
    if isinstance(obj, edict):
        return {k: _edict_to_dict(v) for k, v in obj.items()}
    elif isinstance(obj, dict):
        return {k: _edict_to_dict(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_edict_to_dict(item) for item in obj]
    else:
        return obj


def load_omega_config_with_base(file_path) -> DictConfig:
    """Load YAML config with _BASE_ inheritance, returning an OmegaConf DictConfig.

    Resolves _BASE_ chains via load_yaml_with_base(), then converts the result
    to OmegaConf so it's compatible with CLI overrides (OmegaConf.merge).

    Args:
        file_path (str): Path to a YAML config file (may contain _BASE_ key).

    Returns:
        DictConfig: Merged OmegaConf config with base defaults applied.

    Provenance:
        Extracted from archived NOE source::load_omega_config_with_base; see module provenance
        (F088).
    """
    cfg_dict = load_yaml_with_base(file_path)
    # Convert all nested edict objects to plain dict for OmegaConf compatibility
    plain_dict = _edict_to_dict(cfg_dict)
    resolved_config_path = str(Path(file_path).expanduser().resolve())
    plain_dict["__config_path__"] = resolved_config_path
    datasets = plain_dict.get("datasets")
    if isinstance(datasets, dict) and isinstance(datasets.get("vla_data"), dict):
        datasets["vla_data"].setdefault("__config_path__", resolved_config_path)
    return OmegaConf.create(plain_dict)


def load_cfg(file_path, case=""):
    """Load config from a cfg file.

    Args:
        file_path: str, file path for .py or .yaml
        case: str, attribute name to getattr from cfg file.
            defaults:
                '' for .yaml to return yaml.load() directly,
                'config' for .py to get attribute `config` from cfg file.

    Returns:
        configs: edict

    Provenance:
        Extracted from archived NOE source::load_cfg; see module provenance (F088).
    """
    cfg_path = Path(file_path)
    if cfg_path.suffix == ".yaml":
        config = load_yaml_with_base(cfg_path)
        if not case:
            return config
    elif cfg_path.suffix == ".py":
        module_name = file_path[:-3].replace("/", ".")
        config = load_module_from_file(file_path, module_name)
        if not case:
            case = "config"
    elif cfg_path.suffix == ".json":
        config = edict(json.load(Path(file_path).open()))
        if not case:
            return config
    else:
        raise NotImplementedError(f"Unsupported file type {cfg_path.suffix}.")

    if not hasattr(config, case):
        raise AttributeError(f"config file {file_path} has not attribute {case}.")
    return getattr(config, case)


def load_module_from_file(file_path, name="configs.override"):
    """Retain the source ``load_module_from_file`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::load_module_from_file; see module provenance
        (F088).
    """
    spec = importlib.util.spec_from_file_location(name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def update_config(config, new_config):
    """Update config from new_config recursively.

    Args:
        config (dict or BaseModel): original config.
        new_config (dict or BaseModel): new config to be updated into config.

    Returns:
        dict or BaseModel: updated config.

    Provenance:
        Extracted from archived NOE source::update_config; see module provenance (F088).
    """
    if not new_config:
        return config
    if isinstance(config, dict):
        update_dict(config, new_config)
    elif isinstance(config, BaseModel):
        update_model(config, new_config)
    else:
        logger.error(
            f"expected config type as dict or BaseModel, but got {type(config)}."
        )


def update_dict(target_dict, new_dict):
    """Update target_dict from new_dict recursively.

    Args:
        target_dict (dict): original config.
        new_dict (dict): new config to be updated into config.

    Returns:
       dict: updated dict.

    Provenance:
        Extracted from archived NOE source::update_dict; see module provenance (F088).
    """
    for key, value in new_dict.items():
        if key in target_dict and value is None:
            continue
        if key not in target_dict:
            target_dict[key] = value
            continue
        if isinstance(target_dict[key], dict) and isinstance(value, dict):
            update_dict(target_dict[key], value)
        else:
            target_dict[key] = value


def update_model(model, new_dict):
    """Update model from new_dict recursively.

    Args:
        model (BaseModel): original config.
        new_dict (dict): new config to be updated into config.

    Returns:
       BaseModel: updated model.

    Provenance:
        Extracted from archived NOE source::update_model; see module provenance (F088).
    """
    for key, value in new_dict.items():
        if hasattr(model, key) and value is None:
            continue
        if not hasattr(model, key):
            setattr(model, key, value)
            continue
        if isinstance(getattr(model, key), BaseModel) and isinstance(value, dict):
            update_model(getattr(model, key), value)
        else:
            setattr(model, key, value)
