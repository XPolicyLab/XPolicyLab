from contextlib import ExitStack
from dataclasses import replace
import torch
from torch import nn
from ...processing.prompts import prepare_planner_inputs
from .planner_memory import PlannerMemory


class Planner(nn.Module):
    """Generate and project a subtask using the independent planner encoder."""

    def __init__(self, encoder, cfg, memory_config, video_dim):
        super().__init__()
        self.encoder = encoder
        qwen = encoder.model
        self.layers = tuple(int(i) for i in cfg.layers) if video_dim is not None else ()
        blocks = qwen.model.language_model.layers
        if (
            (video_dim is not None and not self.layers)
            or len(set(self.layers)) != len(self.layers)
            or not all(1 <= i <= len(blocks) for i in self.layers)
        ):
            raise ValueError(f"Expected distinct Qwen decoder layer numbers in 1..{len(blocks)}")
        self.projections = nn.ModuleList(
            nn.Linear(qwen.config.text_config.hidden_size, video_dim) for _ in self.layers
        )
        self.history_stride = int(cfg.get("history_stride", 1))
        if self.history_stride < 1 or memory_config.num_history_frames % self.history_stride:
            raise ValueError("history_stride must divide the visual memory window")
        if self.history_stride > 1:
            memory_config = replace(
                memory_config,
                num_history_frames=memory_config.num_history_frames // self.history_stride,
                history_fps=memory_config.history_fps / self.history_stride,
            )
        self.memory = PlannerMemory(memory_config, encoder)
        self.system = cfg.system_prompt

    def forward(self, text_config, examples, current_images):
        """Generate the subtask and project the final prefill token at each tapped layer."""
        processor = self.encoder.prompt
        inputs = prepare_planner_inputs(
            processor, text_config, self.system, self.memory.config, examples, current_images
        )
        with self.memory.request():
            packed, _ = self.memory.prepare(dict(inputs), examples, [len(row) for row in current_images])
        if packed["input_ids"].shape[1] > processor.tokenizer_max_length:
            raise ValueError("Pooled history prompt exceeds tokenizer limit")
        selected = {}

        def capture(layer):
            def hook(module, args, output):
                if layer not in selected:
                    hidden = output[0] if isinstance(output, tuple) else output
                    selected[layer] = hidden[:, -1].clone()

            return hook

        device = next(self.encoder.parameters()).device
        with ExitStack() as stack:
            clean = {k: v.to(device) for k, v in stack.enter_context(self.memory.inject(packed)).items()}
            for layer in self.layers:
                handle = self.encoder.model.model.language_model.layers[layer - 1].register_forward_hook(
                    capture(layer)
                )
                stack.callback(handle.remove)
            generated = self.encoder.generate(
                **clean,
                max_new_tokens=128,
                do_sample=False,
                use_cache=True,
                num_beams=1,
                return_dict_in_generate=False,
            )
            body = generated[:, clean["input_ids"].shape[1] :]
            texts = processor.tokenizer.batch_decode(body, skip_special_tokens=True)
        tokens = torch.stack(
            [
                proj(selected[i].to(proj.weight.dtype))
                for i, proj in zip(self.layers, self.projections, strict=True)
            ],
            1,
        )
        return tokens, [text.strip() for text in texts]
