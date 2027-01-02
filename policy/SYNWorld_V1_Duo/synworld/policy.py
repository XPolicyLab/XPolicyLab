"""Online inference from a single SYNWorld-V1-Duo snapshot."""

import os
from importlib.util import find_spec

import torch

from .checkpoint import Checkpoint
from .encoders.text import TextEncoder
from .encoders.video import VideoEncoder
from .processing.actions import ActionCodec
from .processing.history import Observation
from .processing.inputs import build_inputs
from .processing.kinematics import FloatArray
from .sampler import SamplingConfig, sample_actions
from .wam.model import load_wam


class SYNWorldPolicy:
    """Share the encoders and denoiser across replans while keeping each request's K/V local."""

    def __init__(self, checkpoint: Checkpoint, device: torch.device) -> None:
        if device.type == "cuda":
            # Workspace size affects the reduction order selected by cuBLASLt.
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            torch.backends.cuda.cublaslt_workspace_size(1024 * 1024)
        elif find_spec("diffusers") is None:
            raise RuntimeError(
                "CPU inference requires Diffusers. Run `bash install.sh --extra cpu-fallback` "
                "in policy/SYNWorld_V1_Duo or make a CUDA device available."
            )
        self.checkpoint = checkpoint
        self.device = device
        self.settings = SamplingConfig.model_validate(checkpoint.config["sampling"])
        self.codec = ActionCodec.load(checkpoint)
        processor = checkpoint.processor
        self.text = TextEncoder(
            checkpoint.component("text_encoder"), checkpoint.component("tokenizer"), processor["text"], device
        )
        self.negative_text = self.text.encode(processor["text"]["negative_prompt"])
        self.vae = VideoEncoder(checkpoint.component("vae"), processor["video"], device)
        self.model = load_wam(checkpoint.component("wam"), device)

    @torch.inference_mode()
    def predict(self, observation: Observation) -> FloatArray:
        """Predict 32 absolute joint and gripper targets from one measured history."""
        history = self.codec.encode(observation.joints, observation.grippers)
        inputs = build_inputs(
            self.checkpoint,
            self.settings,
            observation,
            self.vae.encode(torch.from_numpy(observation.pixels)),
            torch.as_tensor(history, device=self.device),
            self.text.encode(observation.instruction),
            self.negative_text,
        )
        actions = sample_actions(self.model, inputs, self.settings)
        return self.codec.decode(actions.float().cpu().numpy(), observation.joints[-1])
