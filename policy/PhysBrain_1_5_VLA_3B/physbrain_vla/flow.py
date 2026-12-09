"""FP32 Euler integration for action prediction."""
import torch

def predict_action_fp32(
    self,
    vl_embs_list: list,
    state: torch.Tensor = None,
    encoder_attention_mask=None,
) -> torch.Tensor:
    # Set initial actions as the sampled noise.
    batch_size = vl_embs_list[0].key.shape[0]
    device = vl_embs_list[0].key.device
    actions = self._sample_action_noise(
        size=(batch_size, self.action_horizon, self.action_dim),
        dtype=torch.float32,
        device=device,
    )

    num_steps = self.num_inference_timesteps
    dt = 1.0 / num_steps

    state_features = self.state_encoder(state) if state is not None else None

    # Run denoising steps.
    for t in range(num_steps):
        t_cont = t / float(num_steps)
        t_discretized_int = int(t_cont * self.num_timestep_buckets)
        timesteps_tensor = torch.full(
            size=(batch_size,), fill_value=t_discretized_int, device=device, dtype=torch.long
        )

        # Embed current action trajectory with timestep
        action_features = self.action_encoder(actions, timesteps_tensor)

        # Maybe add position embedding.
        if self.config.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(batch_size, -1, -1)
        sa_embs = (
            torch.cat((state_features, future_tokens, action_features), dim=1)
            if state_features is not None
            else torch.cat((future_tokens, action_features), dim=1)
        )

        # Layer-wise DiT forward. DiT handles cross/self-attention interleaving.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=vl_embs_list,
            timestep=timesteps_tensor,
            encoder_attention_mask=encoder_attention_mask,
            return_pre_output=True,
        )
        # Decode only the action-token positions.
        pred = self.action_decoder(model_output)
        pred_velocity = pred[:, -self.action_horizon :]

        # Euler integration
        actions = actions + dt * pred_velocity
    return actions


def flow_matching_loss(head, conditions, actions, mask, action_mask=None,
                       beta_alpha=1.5, beta_beta=1.0, noise_scale=0.999):
    """Layerwise flow matching with FP32 targets and velocity MSE."""
    device = actions.device
    with torch.autocast(device_type=device.type, enabled=False):
        actions = actions.float()
        noise = torch.randn_like(actions, dtype=torch.float32)
        beta = torch.distributions.Beta(
            torch.tensor(beta_alpha, device=device), torch.tensor(beta_beta, device=device))
        time = (noise_scale - beta.sample((actions.shape[0],))) / noise_scale
        time = time.float()[:, None, None]
        trajectory = (1 - time) * noise + time * actions
        target = actions - noise
        timesteps = (time[:, 0, 0] * head.num_timestep_buckets).long()
    features = head.action_encoder(trajectory, timesteps)
    if head.config.add_pos_embed:
        positions = torch.arange(features.shape[1], device=device)
        features = features + head.position_embedding(positions)[None]
    future = head.future_tokens.weight[None].expand(actions.shape[0], -1, -1)
    output = head.model(
        hidden_states=torch.cat([future, features], dim=1),
        encoder_hidden_states=conditions, timestep=timesteps,
        encoder_attention_mask=mask, return_pre_output=True)
    velocity = head.action_decoder(output)[:, -actions.shape[1]:]
    with torch.autocast(device_type=device.type, enabled=False):
        error = (velocity.float() - target).square()
        if action_mask is None:
            return error.mean()
        valid = action_mask.float()[..., None].expand_as(error)
        return (error * valid).sum() / valid.sum().clamp_min(1)
