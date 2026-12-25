"""Training-only readouts. XR1 always receives its unmodified packed inputs."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F
if __package__:
    from .slots import RoboDojoSlotHeads
else:
    from slots import RoboDojoSlotHeads

STAGES = ("ar", "slots", "joint", "action")
SETTINGS = dict(head_weights=dict(zip((f"q{i}" for i in range(1, 10)),
                                     (5, 15, 18, 12, 0, 10, 12, 20, 8))),
                metric_delta_enabled=False, obstacle_risk_enabled=False)
VLM_KEYS = ("input_ids", "pixel_values", "position_ids", "image_grid_thw",
            "image_pool_mask", "image_pool_detach", "cu_seq_lens_q",
            "cu_seq_lens_k", "max_length_q", "max_length_k")


def observations(hidden, segments):
    """Read only the causal prefix before the action turn of each packed sample."""
    rows = []
    end = 0
    for a, b in segments.tolist():
        if hidden.shape[0] != 1 or not end <= a < b <= hidden.shape[1]:
            raise ValueError("Invalid packed context boundaries")
        x = hidden[0, a:b].float()
        # One global feature plus 24 ordered regions of the observation.
        local = F.adaptive_avg_pool1d(x.T.unsqueeze(0), 24)[0].T
        rows.append(torch.cat((x.mean(0, keepdim=True), local)))
        end = b
    return torch.stack(rows)


class Decoder(nn.Module):
    """Teacher forcing stays inside the auxiliary head, downstream of the VLM."""
    def __init__(self, width, features, memory=256):
        super().__init__()
        self.initial = nn.Linear(width, memory)
        self.rnn = nn.GRU(features, memory, batch_first=True)
        self.output = nn.Linear(memory, features)

    def forward(self, context, tokens, embedding, classifier):
        if tokens.ndim != 2 or (tokens[:, 0] < 0).any():
            raise ValueError("Each example needs at least one target token")
        previous = embedding(tokens[:, :-1].clamp_min(0)).float()
        inputs = F.pad(previous, (0, 0, 1, 0))
        states, _ = self.rnn(inputs, self.initial(context).tanh().unsqueeze(0))
        valid = tokens != -100
        projected = self.output(states[valid])
        # Bound the size of each vocabulary projection.
        def token_loss(x, y):
            logits = classifier(x.to(classifier.weight.dtype))
            return F.cross_entropy(logits.float(), y, reduction="sum")

        loss = 0
        for x, y in zip(projected.split(32), tokens[valid].split(32)):
            loss = loss + checkpoint(token_loss, x, y, use_reentrant=False)
        return loss / valid.sum()


class FourStage(nn.Module):
    def __init__(self, policy, codebook=256, settings=SETTINGS):
        super().__init__()
        self.policy = policy
        h = policy.vlm.config.text_config.hidden_size
        self.text = Decoder(h, h)
        self.codes = nn.Embedding(codebook, 128)
        self.discrete = Decoder(h, 128)
        self.classifier = nn.Linear(128, codebook)
        self.slots = RoboDojoSlotHeads(h, settings)
        self.stage = None

    def configure(self, stage, last_layers=8):
        if stage not in STAGES or last_layers <= 0:
            raise ValueError("Invalid training stage or layer count")
        self.stage = stage
        self.zero_grad(set_to_none=True)
        self.requires_grad_(False)
        self.train()
        if stage == "ar":
            for head in (self.text, self.codes, self.discrete, self.classifier):
                head.requires_grad_(True)
            language = self.policy.vlm.model.language_model
            language.layers[-last_layers:].requires_grad_(True)
            language.norm.requires_grad_(True)
        elif stage == "slots":
            self.policy.eval()
            self.slots.requires_grad_(True)
        elif stage == "joint":
            # Full XR1 plus all auxiliary heads, including the vision tower.
            self.requires_grad_(True)
        elif stage == "action":
            # Keep the entire policy connected to the action objective.
            self.policy.requires_grad_(True)

    def forward(self, inputs, labels=None):
        if self.stage is None:
            raise RuntimeError("Configure the stage first")
        if self.stage == "action":
            if labels is not None:
                raise ValueError("Action-only training does not accept labels")
            return {"action": self.policy(dict(inputs), return_loss=True)["loss"]}
        vlm = self.policy.vlm
        losses = {}
        if self.stage == "joint":
            features = []
            def capture(module, args, result):
                features.append(result.hidden_states)
            handle = vlm.register_forward_hook(capture)
            try:
                losses["action"] = self.policy(dict(inputs), return_loss=True)["loss"]
            finally:
                handle.remove()
            hidden, = features
        else:
            args = {k: inputs[k] for k in VLM_KEYS if k in inputs}
            state = self.policy.state_projector_choice(inputs["state"].flatten(0, 1))
            hidden = vlm(**args, state_embeds=state, use_cache=False,
                         skip_logits=True).hidden_states
        pooled = observations(hidden, inputs["action_vlm_condition_segments"])
        if self.stage in ("ar", "joint"):
            context = pooled[:, 0]
            losses["text"] = self.text(context, labels["text"],
                                       vlm.model.get_input_embeddings(), vlm.lm_head)
            losses["discrete"] = self.discrete(context, labels["codes"],
                                               self.codes, self.classifier)
        if self.stage in ("slots", "joint"):
            targets = labels["slots"]
            if not any(targets[k]["mask"].any() for k in self.slots.weights):
                raise ValueError("No valid Slot supervision in this batch")
            losses["slots"] = self.slots.loss(self.slots(pooled), targets, {},
                                               distributed=False)[0]
        return losses


def objective(stage, losses):
    weights = {"ar": {"text": 1., "discrete": 1.25}, "slots": {"slots": 1.},
               "joint": {"action": 1., "text": .05, "discrete": .025, "slots": .10},
               "action": {"action": 1.}}[stage]
    return sum(weight * losses[key] for key, weight in weights.items())
