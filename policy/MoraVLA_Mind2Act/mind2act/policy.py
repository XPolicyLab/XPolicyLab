"""MoraVLA Prompt-09789, aligned MeM and Fit Adaptive for Mind2Act Clean."""

import hashlib
import json
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from tokenizers import Tokenizer
from transformers import Qwen2VLImageProcessor, Qwen3_5Config
import yaml

from XPolicyLab.model_template import ModelTemplate
from ..runtime import load_core
from .drag_release import release
from .grip_preload import Preload
from .mind2act_eef_ik import EefIK
from .public_memory import PublicMemory, MOUNTS, URDF, HORIZON, FPS, measured_vector
from .push_clearance import refine
from .stock_endpoint import StockEndpoint

PROFILE = "robot_mind2act_arx_x5_joint_dual_eef:joint_eef_delta"
JOINT_INDICES = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 15]


def read_stats(root):
    stats = json.loads((root / "dataset_statistics.json").read_text())[PROFILE]
    for key, width in (("observation.state", 16), ("observation.states.eef", 20), ("actions.eef", 20)):
        for name in ("mean", "std"):
            x = np.asarray(stats[key][name], dtype=np.float32)
            if x.shape != (width,) or not np.isfinite(x).all():
                raise ValueError(f"Invalid Mind2Act {key}.{name}")
            if width == 16:
                stats[key][name] = x[JOINT_INDICES].tolist()
    return stats


def validate_config(root):
    config = yaml.safe_load((root / "config.yaml").read_text())
    model = config["framework"]
    act = model["action_model"]
    data = config["datasets"]["vla_data"]
    prefix = model["key_state_prefix"]
    memory = data["prefix_memory"]
    prompt = data["mora_prompt_templates"]
    if not (
        model["name"] == "moravla"
        and act["chunk_size"] == HORIZON
        and act["action_dim"] == 150
        and act["num_inference_steps"] == 10
        and act["action_space"]["profile"] == "dual_eef_local_mobile_150d"
        and act["vlm_state_tokens"]["enabled"]
        and prefix["enabled"]
        and prefix["patch_size"] == 5
        and prefix["max_tokens"] == 120
        and memory["enabled"]
        and memory["history_source"] == "uniform_v3"
        and memory["past_window_frames"] == 20
        and prompt["qwen_chat_state_history_label"] == "Past states, oldest to newest:"
        and prompt["qwen_chat_system_prompt"] == "You are a robot control model."
    ):
        raise ValueError("Expected a Mind2Act Prompt-09789 StaticMemoryV3 C50 checkpoint")


def noise_for(task, frame):
    key = f"42|None|{task}|0|{frame}"
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big") % (2**63 - 1)
    return torch.randn((1, HORIZON, 150), generator=torch.Generator().manual_seed(seed))


def rotation(columns):
    first, second = columns[..., :3], columns[..., 3:6]
    first = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), 1e-8)
    second = second - (first * second).sum(axis=-1, keepdims=True) * first
    second = second / np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), 1e-8)
    return np.stack((first, second, np.cross(first, second)), axis=-1)


def world_tcp(prediction, head_pose, world_to_camera, stats):
    """Decode the head-camera branch. Compose relative 6D rotations on the left."""
    values = np.asarray(prediction, dtype=np.float32).reshape(HORIZON, 3, 50)[:, :2]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite action expert output")
    scale = np.asarray(stats["actions.eef"]["std"], np.float32).reshape(2, 10)[:, :3] + 1e-6
    current = head_pose.numpy().reshape(2, 9)
    xyz = current[:, :3] + values[:, :, :3] * scale
    r = rotation(values[:, :, 3:9].astype(float)) @ rotation(current[:, 3:].astype(float))
    camera = world_to_camera.numpy()
    inverse = camera[:3, :3].T
    tcp = np.empty((HORIZON, 2, 10), np.float32)
    tcp[:, :, :3] = (inverse @ (xyz - camera[:3, 3])[..., None])[..., 0]
    absolute = inverse @ rotation(
        r[:, :, :, :2].transpose(0, 1, 3, 2).reshape(HORIZON, 2, 6).astype(np.float32)
    )
    tcp[:, :, 3:6] = absolute[:, :, :, 0]
    tcp[:, :, 6:9] = absolute[:, :, :, 1]
    tcp[:, :, 9] = values[:, :, 25]
    return tcp.reshape(HORIZON, 20)


class Mind2ActPolicy(ModelTemplate):
    """One episode per server. Only reset, update_obs, get_action and metadata are needed."""

    def __init__(self, root, backbone_config, identity, pitch="auto"):
        super().__init__()
        validate_config(root)
        self.identity = identity
        self.stats = read_stats(root)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        processor = json.loads((root / "processor_config.json").read_text())
        self.processor = Qwen2VLImageProcessor.from_dict(processor["image_processor"])
        config = Qwen3_5Config.from_dict(json.loads(backbone_config.read_text()))
        config.text_config.vocab_size = self.tokenizer.get_vocab_size()
        self.core = load_core(root, config, self.tokenizer)
        self.public = PublicMemory(pitch)
        self.ik = EefIK(URDF)
        self.reset()

    def get_metadata(self):
        return {
            **self.identity,
            "ready": True,
            "checkpoint_path": self.identity["model"],
            "action_space": "joint14",
            "arm_units": "rad",
            "gripper_range": [0, 1],
            "control_hz": FPS,
            "raw_state_dim": 14,
            "raw_action_dim": 14,
            "output_row_shift": 0,
            "cache_owner": "environment_client",
        }

    def reset(self):
        self.public.reset()
        self.output = StockEndpoint("fit_tail")
        self.preload = None
        self.obs = None
        self.failed = False
        return True

    def update_obs(self, observation):
        if self.failed or self.obs is not None:
            raise RuntimeError("Reset after errors and consume each packet exactly once")
        measured_vector(observation)
        self.obs = observation

    @torch.inference_mode()
    def get_action(self):
        if self.obs is None:
            raise RuntimeError("Missing fresh observation")
        start = time.perf_counter()
        wire, self.obs = self.obs, None
        self.failed = True
        mem = self.public
        mem.observe(wire)
        batch = mem.batch(wire, self.tokenizer, self.stats, self.processor)
        with sdpa_kernel(SDPBackend.MATH):
            prediction = self.core.predict_action(
                batch, noise_for(wire["task"], mem.frame), history_to_current_fusion=False
            )
        tcp = world_tcp(prediction, mem.current[1], mem.camera, self.stats)
        native, diag = self.ik.convert(tcp, mem.state, MOUNTS)
        # Use the absolute gripper channels even if an IK row was held.
        native[:, [6, 13]] = tcp[:, [9, 19]]
        native, _, _ = refine(self.ik, tcp, mem.state, MOUNTS, native, diag)
        if self.preload is None:
            self.preload = Preload(mem.current[0][[6, 13]])
        standard = release(native, self.preload.convert(native, HORIZON))
        sent = self.output.convert(standard, wire["state"]["left_arm"], wire["state"]["right_arm"])
        if not np.isfinite(sent).all() or sent.shape != (HORIZON, 14):
            raise ValueError("Invalid joint14 output")
        mem.remember_plan(native)
        self.failed = False
        return {"actions": sent, "need_obs": True, "model_wall_s": time.perf_counter() - start}
