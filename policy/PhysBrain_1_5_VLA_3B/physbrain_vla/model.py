"""PhysBrain inference architecture."""
import json
from pathlib import Path
from types import MethodType, SimpleNamespace
import numpy as np
import torch
from torch import nn
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration
from .encoders import ActionEncoder, MLP
from .dit import DiT, install_cross_attention, dit_forward
from .encoders import _time_encoding, prepare_condition
from .flow import predict_action_fp32, flow_matching_loss


DEFAULT_MODEL_ID = "DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo"


def resolve_model_dir(model, revision=None, cache_dir=None, local_files_only=False):
    path = Path(model).expanduser()
    if path.is_dir():
        return path.resolve()
    if path.is_file() or str(model).startswith(('/', '.', '~')):
        raise FileNotFoundError(f'Expected a model bundle directory: {model}')
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(
        repo_id=str(model), revision=revision, cache_dir=cache_dir,
        local_files_only=local_files_only,
        allow_patterns=['model.pt', 'model_config.json', 'normalization.json',
                        'inference_contract.json', 'processor/*'],
    ))

class HistoryActionHead(nn.Module):
    def __init__(self, config, text_config):
        super().__init__()
        self.config = SimpleNamespace(**config)
        d = config['diffusion_model_cfg']['input_embedding_dim']
        self.model = DiT(**config['diffusion_model_cfg'])
        install_cross_attention(self.model, text_config.num_key_value_heads, text_config.head_dim)
        self.model.forward = MethodType(dit_forward, self.model)
        self.action_dim = config['action_dim']
        self.action_horizon = config['action_horizon']
        self.num_inference_timesteps = config['num_inference_timesteps']
        self.num_timestep_buckets = config['num_timestep_buckets']
        self.state_encoder = None
        self.action_encoder = ActionEncoder(self.action_dim, d)
        self.action_decoder = MLP(d, 1024, self.action_dim)
        self.future_tokens = nn.Embedding(config['num_target_vision_tokens'], d)
        self.position_embedding = nn.Embedding(config['max_seq_len'], d)
        self.frames_per_token = 25
        self.num_history_tokens = 10
        self.history_dim = 14
        self.history_encoder = nn.Sequential(nn.Linear(350, d), nn.SiLU(), nn.Linear(d, d))
        self.current_state_encoder = nn.Sequential(nn.Linear(14, d), nn.SiLU(), nn.Linear(d, d))
        positions = torch.arange(10, dtype=torch.float32) * 25 + (25 - 250 - 1)
        self.register_buffer('history_time_encoding', _time_encoding(positions, d), persistent=True)
        # Deliberately retain FP32 PE outside module-wide BF16 conversion.
        self._history_time_fp32 = self.history_time_encoding.detach().clone()

    def _sample_action_noise(self, size, *, device, dtype):
        return self._episode_noise.to(device=device, dtype=dtype).clone()

    def predict_action(self, layers, history, valid, mask, noise):
        conditions, condition_mask = prepare_condition(self, layers, history, valid, mask)
        self._episode_noise = noise
        try:
            return predict_action_fp32(self, conditions, encoder_attention_mask=condition_mask)
        finally:
            self._episode_noise = None


class PhysBrainVLA(nn.Module):
    def __init__(self, assets_dir):
        super().__init__()
        assets = Path(assets_dir)
        config = json.loads((assets / 'model_config.json').read_text())
        vlm_config = AutoConfig.from_pretrained(assets / 'processor', local_files_only=True)
        vlm_config._attn_implementation = 'sdpa'
        self.qwen_vl_interface = nn.Module()
        self.qwen_vl_interface.model = Qwen3VLForConditionalGeneration(vlm_config)
        self.qwen_vl_interface.processor = AutoProcessor.from_pretrained(assets / 'processor', local_files_only=True)
        self.qwen_vl_interface.processor.tokenizer.padding_side = 'left'
        self.action_model = HistoryActionHead(config, vlm_config.text_config)
        self.project_layers = nn.ModuleList()
        self.action_horizon = config['action_horizon']

    @classmethod
    def load(cls, model_dir, device='cuda'):
        model_dir = Path(model_dir)
        model = cls(model_dir).to(device=device, dtype=torch.bfloat16).eval()
        weights = torch.load(model_dir / 'model.pt', map_location='cpu', mmap=True, weights_only=True)
        # Load saved parameters into BF16 storage,
        # then use functional FP32 views at the designated compute boundaries.
        model.load_state_dict(weights, strict=True)
        model.qwen_vl_interface.model.config.use_cache = False
        model.qwen_vl_interface.model.config.text_config.use_cache = False
        return model

    @staticmethod
    def build_messages(examples):
        return [[{'role': 'user', 'content': [
            {'type': 'text', 'text': '初始场景：'},
            {'type': 'image', 'image': ex['image'][0]},
            {'type': 'text', 'text': '当前场景：'},
            *[{'type': 'image', 'image': image} for image in ex['image'][1:]],
            {'type': 'text', 'text': '任务：' + str(ex['lang'])},
        ]}] for ex in examples]

    def forward(self, examples):
        """Train all model parameters; labels, history and flow targets stay FP32."""
        from torch.utils.checkpoint import checkpoint
        device = next(self.parameters()).device
        inputs = self.qwen_vl_interface.processor.apply_chat_template(
            self.build_messages(examples), tokenize=True, padding=True,
            add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors='pt').to(device)
        history = torch.as_tensor(np.stack([x['history_state'] for x in examples]),
                                  device=device, dtype=torch.float32)
        valid = torch.as_tensor(np.stack([x['history_mask'] for x in examples]),
                                device=device, dtype=torch.bool)
        actions = torch.as_tensor(np.stack([x['action'] for x in examples]),
                                  device=device, dtype=torch.float32)
        action_mask = torch.as_tensor(np.stack([x['action_mask'] for x in examples]),
                                      device=device, dtype=torch.bool)

        def vlm_forward():
            outputs = self.qwen_vl_interface.model.model(
                **inputs, use_cache=True, past_key_values=None,
                output_hidden_states=False, output_attentions=False, return_dict=True)
            # Return tensors rather than retaining a mutable cache across recomputation.
            return tuple(t for layer in outputs.past_key_values.layers
                         for t in (layer.keys, layer.values))

        recompute = self.training and getattr(self, 'gradient_checkpointing', False)
        flattened = checkpoint(vlm_forward, use_reentrant=False) if recompute else vlm_forward()
        layers = list(zip(flattened[0::2], flattened[1::2]))
        conditions, mask = prepare_condition(
            self.action_model, layers, history, valid, inputs['attention_mask'].bool())
        loss = flow_matching_loss(self.action_model, conditions, actions, mask, action_mask)
        return {'action_loss': loss}

    @torch.inference_mode()
    def predict_action(self, examples, noise):
        device = next(self.parameters()).device
        inputs = self.qwen_vl_interface.processor.apply_chat_template(
            self.build_messages(examples), tokenize=True, padding=True,
            add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors='pt').to(device)
        history = torch.as_tensor(np.stack([x['history_state'] for x in examples]), device=device, dtype=torch.float32)
        valid = torch.as_tensor(np.stack([x['history_mask'] for x in examples]), device=device, dtype=torch.bool)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            outputs = self.qwen_vl_interface.model.model(
                **inputs, use_cache=True, past_key_values=None,
                output_hidden_states=False, output_attentions=False, return_dict=True)
        layers = [(layer.keys, layer.values) for layer in outputs.past_key_values.layers]
        with torch.autocast(device_type=device.type, enabled=False):
            actions = self.action_model.predict_action(layers, history, valid, inputs['attention_mask'].bool(), noise)
        return {'normalized_actions': actions.float().cpu().numpy()}
