"""The action-only flow-matching objective used by the official-data recipe."""
import torch
from ..runtime.era0.modeling_era0_adapter import Era0Policy
from ..runtime.models.action_conditioning import apply_preprocessed_condition_masks

class TrainingPolicy(Era0Policy):
    def forward(self, batch):
        inputs = self._prepare_inputs(batch, include_action=True)
        model = self.era0
        assert model.config.vlm_backend == 'qwen3_5'
        assert model.action_loss_mode == 'flow_matching'
        enc = model.forward_vlm(inputs['input_ids'], inputs['image_input'], inputs['image_mask'],
                                attention_mask=inputs['attention_mask'],
                                image_hist_size=inputs.get('image_hist_size'))
        enc = model._apply_inference_dorsal(enc)
        proprio = inputs['proprio'] * inputs['proprio_valid_mask']
        action = inputs['action'] * inputs['action_valid_mask']
        proprio, action = model.action_space.preprocess(proprio, action)
        mask = inputs['action_valid_mask']
        if model._reapply_preprocessed_condition_masks:
            proprio, action, _, mask = apply_preprocessed_condition_masks(
                proprio=proprio, action=action,
                proprio_valid_mask=inputs['proprio_valid_mask'], action_valid_mask=mask)
        shape = (action.shape[0],)

        t = torch.distributions.Beta(
            torch.full(shape, model.config.beta_a, device=action.device, dtype=torch.float32),
            torch.full(shape, model.config.beta_b, device=action.device, dtype=torch.float32)
        ).sample().mul(.999).add(.001).to(action.dtype)
        noise = torch.randn_like(action) * mask
        noisy = noise * t[:, None, None] + action * (1-t[:, None, None])
        output = model.transformer(domain_id=inputs['domain_id'], action_with_noise=noisy,
                                   t=t, proprio=proprio, **enc)
        prediction, _ = model._extract_transformer_output(output)

        active_mask = inputs['action_valid_mask'].float()
        error = (prediction.float()-(noise-action).float()).square()
        return (error*active_mask).sum()/active_mask.sum().clamp(min=1.)
