"""RGB/state interface for the released inference model."""
import json
import numpy as np
import torch
from .preprocessing import Preprocessing
from .model import DEFAULT_MODEL_ID, PhysBrainVLA, resolve_model_dir


class EpisodeNoise:
    def __init__(self):
        self.by_client = {}

    def reset(self):
        self.by_client.clear()

    def get(self, client_id, episode_id, shape, device):
        previous = self.by_client.get(client_id)
        if previous is None or previous[0] != episode_id:
            noise = torch.randn(shape, device=device, dtype=torch.float32)
            self.by_client[client_id] = (episode_id, noise)
        return self.by_client[client_id][1]


class Predictor(Preprocessing):
    def __init__(self, model_dir=DEFAULT_MODEL_ID, device='cuda', revision=None, cache_dir=None, local_files_only=False):
        self.assets_dir = resolve_model_dir(model_dir, revision, cache_dir, local_files_only)
        self.contract = json.loads((self.assets_dir / 'inference_contract.json').read_text())
        self.stats = json.loads((self.assets_dir / 'normalization.json').read_text())
        self.model = PhysBrainVLA.load(self.assets_dir, device=device)
        self.noise = EpisodeNoise()

    @torch.inference_mode()
    def predict(self, images, instruction, history_state, history_mask, client_id, episode_id):
        example = self.example(images, instruction, history_state, history_mask)
        noise = self.noise.get(client_id, episode_id, (1, self.model.action_horizon, 14),
                               next(self.model.parameters()).device)
        prediction = self.model.predict_action([example], noise)['normalized_actions'][0]
        return self.denormalize_action(prediction)[:self.contract['execute_steps']]

    def reset(self):
        self.noise.reset()
