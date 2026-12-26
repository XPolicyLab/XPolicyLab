# Copyright (C) 2026 Xiaomi Corporation.
# Modified by Ola Dimensions.
# Licensed under Apache-2.0.

"""Mona policy for RoboDojo simulation."""

from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.checkpoint_resolver import resolve_checkpoint_root
from XPolicyLab.utils.process_data import get_robot_action_dim_info

from .actions import ACTION_EPS, compose_state, decode_actions, denormalize_action
from .runtime import load_model, load_stats


def camera(obs, names, size):
    for name in names:
        frame = obs["vision"].get(name)
        if isinstance(frame, dict):
            frame = next(
                (frame[k] for k in ("color", "colors", "rgb") if k in frame), None
            )
        if frame is None:
            continue
        pixels = np.asarray(frame)
        if np.issubdtype(pixels.dtype, np.floating):
            pixels = np.clip(pixels, 0, 1) * 255
        if pixels.shape[0] in (1, 3) and pixels.shape[-1] not in (1, 3):
            pixels = pixels.transpose(1, 2, 0)
        if pixels.shape[-1] == 1:
            pixels = pixels.repeat(3, axis=-1)
        return Image.fromarray(pixels.astype(np.uint8, copy=False)).resize(size)
    raise KeyError(
        f"Missing camera image in observation['vision']. Expected one of {names}"
    )


def conversation(task, past, views):
    def text(value):
        return {"type": "text", "text": value}

    def image(value):
        return {"type": "image", "image": value}

    instruction = task.replace("/no_cot", "").strip()
    content = [
        text(f"Task: {instruction}\n# History (oldest first, {len(past)} frames)\n")
    ]
    content.extend(map(image, past))
    if past:
        content.append(text("\n"))
    content.extend(
        [
            text(
                "The following observations are captured from multiple views.\n# Ego View\n"
            ),
            image(views[0]),
            text("\n# Left-Wrist View\n"),
            image(views[1]),
            text("\n# Right-Wrist View\n"),
            image(views[2]),
            text(f"\nGenerate robot actions for the task:\n{task} /no_cot"),
        ]
    )
    return [
        {"role": "user", "content": content},
        {"role": "assistant", "content": [text("<cot></cot>")]},
    ]


class Model(ModelTemplate):
    """Predict chunks of bimanual end-effector poses and gripper commands."""

    def __init__(self, config):
        if (
            config.get("bench_name") != "RoboDojo"
            or config.get("env_cfg_type") != "arx_x5"
            or config.get("action_type", "ee") != "ee"
        ):
            raise ValueError(
                "Mona supports RoboDojo simulation with arx_x5 and ee actions"
            )
        dims = get_robot_action_dim_info(config["env_cfg_type"])
        if dims["arm_dim"] != [6, 6] or dims["ee_dim"] != [1, 1]:
            raise ValueError(f"Expected six joints and one gripper per arm, got {dims}")
        self.axes = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=float)
        self.default_prompt = (
            config.get("default_prompt")
            or "Perform the instructed bimanual manipulation task."
        )
        self.limit = config.get("action_length")
        if self.limit is not None and (type(self.limit) is not int or self.limit < 1):
            raise ValueError("action_length must be a positive integer or null")
        directory = resolve_checkpoint_root(
            {**config, "ckpt_name": config.get("ckpt_name") or "release"},
            Path(__file__).resolve().parent / "checkpoints",
        )
        path = config.get("vlm_processor_path", "Qwen/Qwen3-VL-4B-Instruct")
        self.device = "cuda:0"
        revision = config.get("processor_revision")
        cfg, self.net = load_model(directory, self.device, path, revision)
        if self.limit is not None and self.limit > cfg["action_length"]:
            raise ValueError("action_length exceeds the checkpoint horizon")
        self.processor = AutoProcessor.from_pretrained(
            path, revision=revision, use_fast=True
        )
        self.processor.tokenizer.padding_side = "right"
        self.mean, self.std, self.low, self.high, self.mask = load_stats(
            cfg, self.device
        )
        self.size = tuple(cfg["image_size"])
        self.offsets = cfg["frame_offsets"]
        self.reset()

    def reset(self):
        self.streams = {}
        self.pending = []

    def encode(self, obs):
        views = [
            camera(obs, names, self.size)
            for names in (
                ("cam_head", "cam_high", "head_camera"),
                ("cam_left_wrist", "left_camera", "wrist_left"),
                ("cam_right_wrist", "right_camera", "wrist_right"),
            )
        ]
        key = obs.get("env_idx", obs.get("env_id", 0))
        if key not in self.streams:
            self.streams[key] = (views[0], deque(maxlen=max(self.offsets) + 1))
        first, recent = self.streams[key]
        # Include the initial view once, even when it falls on a history offset.
        past = [first] if recent else []
        past.extend(recent[-d] for d in self.offsets if len(recent) > d)
        recent.append(views[0])
        state = obs["state"]
        joints = compose_state(
            **{
                arm + "_" + kind: np.asarray(
                    state[arm + field], dtype=np.float32
                ).flatten()[:width]
                for arm in ("left", "right")
                for kind, field, width in (
                    ("joint", "_arm_joint_state", None),
                    ("gripper", "_ee_joint_state", 1),
                )
            }
        )
        return conversation(self._get_instruction(obs), past, views), joints, state

    def update_obs(self, obs):
        self.update_obs_batch([obs])

    def update_obs_batch(self, obs_list):
        self.pending = [self.encode(obs) for obs in obs_list]

    def get_action(self, **kwargs):
        return self.predict(self.pending[:1])[0]

    def get_action_batch(self, env_idx_list=None, **kwargs):
        if env_idx_list is not None and len(env_idx_list) != len(self.pending):
            raise ValueError("Expected one observation per active environment")
        return self.predict(self.pending)

    @torch.inference_mode()
    def predict(self, records):
        messages, joints, states = zip(*records)
        batch = self.processor.apply_chat_template(
            list(messages),
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            padding=True,
            images_kwargs={"do_resize": False},
        ).to(self.device)
        x = torch.as_tensor(np.stack(joints), device=self.device)
        valid = self.high > self.low
        scaled = 2 * (x - self.low) / (self.high - self.low + ACTION_EPS) - 1
        batch["state"] = torch.where(valid, scaled.clamp(-1, 1), 0.0)
        mask = self.mask.expand(len(records), -1, -1)
        batch["action_mask"] = mask
        batch["action"] = torch.zeros_like(mask, dtype=torch.bfloat16)
        raw = self.net.generate(batch)
        actions = denormalize_action(raw * mask, self.mean, self.std) * mask
        return [
            self.decode(chunk, state)
            for chunk, state in zip(
                actions[:, : self.limit].float().cpu().numpy(), states
            )
        ]

    def decode(self, chunk, state):
        return decode_actions(chunk, state, self.axes)

    def _get_instruction(self, obs: dict) -> str:
        for key in ("instruction", "instructions"):
            if key not in obs:
                continue
            val = obs[key]
            if isinstance(val, list):
                val = val[0] if val else ""
            if isinstance(val, str) and val.strip():
                return val.strip().rstrip(".") + "."
        return self.default_prompt
