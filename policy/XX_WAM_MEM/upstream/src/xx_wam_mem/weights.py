"""Initialize Action2B and export portable inference bundles from joint weights."""

import json
import os
from pathlib import Path
import shutil

import torch
from omegaconf import OmegaConf

from .weight_resize import _resize_tensor_to_shape, _materialize_compact_tensor
from .checkpoint_compat import (ACTION_FORMAT, ACTION_INIT_FORMAT, GROUNDING_FORMAT,
                                JOINT_FORMAT, BUNDLE_FORMAT, require_format)


def _atomic_save(payload, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    temporary = destination.with_name(destination.name + f".tmp.{os.getpid()}")
    try:
        torch.save(payload, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def initialize_action_expert(action_grounding, config, output, *, expected_step=10000):
    from .models.wan21_14b.action_dit import ActionDiT

    cfg = OmegaConf.load(config)
    model = cfg.model
    action_cfg = OmegaConf.to_container(model.action_expert_dit_config, resolve=True)
    source = torch.load(action_grounding, map_location="cpu", mmap=True, weights_only=True)
    require_format(source, JOINT_FORMAT if "mot" in source else GROUNDING_FORMAT)
    step = source.get("step")
    state = source.get("action_grounding")
    if state is None and "mot" in source:
        state = {
            k.removeprefix("mixtures.action_grounding."): v
            for k, v in source["mot"].items()
            if k.startswith("mixtures.action_grounding.")
        }
    if not state or step != expected_step:
        raise ValueError(f"RoboDojo initialization requires a history-conditioned Video step-{expected_step} checkpoint")
    with torch.device("meta"):
        expert = ActionDiT(**action_cfg)
    target = expert.state_dict()
    for key in ("num_heads", "attn_head_dim", "num_layers"):
        if int(action_cfg[key]) != int(model.action_grounding_dit_config[key]):
            raise ValueError(f"Video/Action {key} mismatch")
    backbone = {}
    for key in sorted(ActionDiT.backbone_key_set(target.keys())):
        if key not in state:
            raise ValueError(f"Missing source backbone tensor: {key}")
        src = state[key].to(torch.bfloat16)
        value = _resize_tensor_to_shape(src, tuple(target[key].shape))
        if src.ndim >= 2 and src.shape[-1] != target[key].shape[-1]:
            value = value.float() * (src.shape[-1] / target[key].shape[-1]) ** 0.5
        backbone[key] = _materialize_compact_tensor(value, dtype=torch.bfloat16)
    payload = dict(
        format=ACTION_INIT_FORMAT,
        backbone_state_dict=backbone,
        meta=action_cfg,
        policy=dict(
            source_step=step,
            model_family="wan21_14b",
            alpha_scaling=True,
            interpolation="sequential_1d_linear_align_corners_true",
            skip_prefixes=list(ActionDiT.ACTION_BACKBONE_SKIP_PREFIXES),
            projection_initialization="random",
        ),
    )
    _atomic_save(payload, output)
    return dict(tensors=len(backbone), parameters=sum(t.numel() for t in backbone.values()))


def deployment_config(cfg):
    """Serialize only inference architecture/preprocessing, without training paths."""
    cfg = OmegaConf.to_container(cfg, resolve=True)
    model, data = cfg["model"], cfg["data"]["train"]
    model.pop('future_state_head', None)
    model["_target_"] = "xx_wam_mem.runtime.create_xx_wam_mem_wan21_14b"
    model.update(
        model_id="WAN_MODEL_DIR",
        tokenizer_model_id=None,
        action_grounding_checkpoint_path="action_grounding.pt",
        action_expert_pretrained_path=None,
        # Do not carry training's deferred weight loading into deployment.
        skip_expert_load_from_pretrain=False,
        load_text_encoder=True,
    )
    keep = (
        "processor",
        "video_size",
        "video_resize_mode",
        "num_frames",
        "action_video_freq_ratio",
        "action_horizon",
        "condition_history_frames",
        "condition_history_stride",
        "condition_include_episode_first",
        "condition_history_target_prefix",
        "condition_observation_separate",
    )
    data = {k: data[k] for k in keep if k in data}
    return dict(model=model, data=dict(train=data))


def export(checkpoint, config, stats, output, step):
    cfg = OmegaConf.load(config)
    if cfg.train_mode != "joint" or cfg.model.action_expert_dit_config.hidden_dim != 1024:
        raise ValueError("Expected the joint + Action2B training configuration")
    source = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    require_format(source, JOINT_FORMAT)
    if int(source.get("step", -1)) != step or "mot" not in source:
        raise ValueError("Full checkpoint step/format mismatch")
    mot = source["mot"]
    if any(not k.startswith(("mixtures.action_grounding.", "mixtures.action_expert.")) for k in mot):
        raise ValueError("Unexpected expert keys in full checkpoint")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a fresh bundle directory: {output}")
    output.mkdir(parents=True)

    def extract(prefix):
        tensors = {
            k[len(prefix) :]: _materialize_compact_tensor(v, dtype=v.dtype)
            for k, v in mot.items()
            if k.startswith(prefix)
        }
        if not tensors:
            raise ValueError(f"Empty expert: {prefix}")
        return tensors

    video = extract("mixtures.action_grounding.")
    _atomic_save(dict(format=GROUNDING_FORMAT, step=step, action_grounding=video), output / "action_grounding.pt")
    del video
    action = extract("mixtures.action_expert.")
    proprio = {
        k: _materialize_compact_tensor(v, dtype=v.dtype)
        for k, v in source.get("proprio_encoder", {}).items()
    }
    if not proprio:
        raise ValueError("Missing proprio encoder")
    _atomic_save(
        dict(
            format=ACTION_FORMAT,
            step=step,
            action_expert=action,
            proprio_encoder=proprio,
            action_grounding_checkpoint={"path": "action_grounding.pt"},
            resolved_config=deployment_config(cfg),
        ),
        output / "action_expert.pt",
    )
    shutil.copyfile(stats, output / "dataset_stats.json")
    manifest = dict(
        format=BUNDLE_FORMAT,
        step=step,
        files={p.name: p.stat().st_size for p in output.iterdir()},
        inference=dict(steps=10, shift=1, horizon=32, replan=16, seed=1),
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
