import json
from pathlib import Path

from accelerate import init_empty_weights
import numpy as np
from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
from transformers import Qwen2VLImageProcessor, Qwen3_5Config

from .download_checkpoint import verify
from .network import MoraVLACore


class Policy:
    def __init__(self, root: Path):
        verify(root)
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        processor = json.loads((root / "processor_config.json").read_text())
        self.processor = Qwen2VLImageProcessor.from_dict(processor["image_processor"])
        release = json.loads((root / "config.json").read_text())
        if release["model_type"] != "moravla" or release["architectures"] != ["MoraVLACore"]:
            raise ValueError("Expected the MoraVLA inference configuration")
        config = Qwen3_5Config.from_dict(release["backbone_config"])
        token = self.tokenizer.token_to_id("<|fim_pad|>")
        if (
            token is None
            or config.text_config.vocab_size != self.tokenizer.get_vocab_size()
            or self.tokenizer.get_vocab_size() != 251927
        ):
            raise ValueError("Tokenizer vocabulary or placeholder token does not match the MoraVLA checkpoint")
        with init_empty_weights():
            self.core = MoraVLACore(config, token)
        weights = load_file(root / "model.safetensors", device="cuda:0")
        state = {k.removeprefix("model."): v for k, v in weights.items()}
        state["backbone.und_expert.model.language_model.embed_tokens.weight"] = state[
            "backbone.und_expert.lm_head.weight"
        ]
        self.core.load_state_dict(state, strict=True, assign=True)
        self.core.requires_grad_(False)
        for name, param in self.core.backbone.named_parameters():
            if not name.startswith(
                ("und_expert.", "act_expert.", "non_joint_self_attentions.", "state_action_embedding.")
            ):
                continue
            if (
                name.endswith(
                    (
                        "input_layernorm.weight",
                        "post_attention_layernorm.weight",
                        "language_model.norm.weight",
                        ".A_log",
                        ".dt_bias",
                    )
                )
                or ".condition_proj." in name
            ):
                continue
            param.copy_(param.bfloat16())
        self.core.float().cuda().eval()
        self.stats = json.loads((root / "dataset_statistics.json").read_text())["arx_x5:joint_eef_delta"]
        self.scale = np.asarray(self.stats["action"]["std"], dtype=np.float32) + 1e-6
        print("MoraVLA ready | ARX X5 | FP32", flush=True)

    def decode(self, prediction, current):
        actions = prediction[0, :, :100].reshape(50, 2, 50)[:, :, [18, 19, 20, 21, 22, 23, 25]].reshape(50, -1)
        for start in (0, 7):
            arm = slice(start, start + 6)
            actions[:, arm] = actions[:, arm] * self.scale[arm] + current[arm]
        return actions

    @torch.inference_mode()
    def predict(self, history, generator):
        batch = history.batch(self.tokenizer, self.stats, self.processor)
        noise = torch.randn((1, 50, 150), generator=generator, dtype=torch.float32)
        return self.decode(self.core.predict_action(batch, noise), history.joints)
