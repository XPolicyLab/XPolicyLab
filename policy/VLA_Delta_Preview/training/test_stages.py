"""CPU smoke test with a small packed backbone and real Slot heads."""
from types import SimpleNamespace
import torch
from torch import nn
if __package__:
    from .stages import FourStage, STAGES, objective, observations
    from .schedule import ADAM
    from .train import CPUAdamW, batch_for
else:
    from stages import FourStage, STAGES, objective, observations
    from schedule import ADAM
    from train import CPUAdamW, batch_for


class TinyVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=16))
        self.model = nn.Module()
        self.model.visual = nn.Linear(16, 16)
        self.model.embedding = nn.Embedding(32, 16)
        self.model.get_input_embeddings = lambda: self.model.embedding
        self.model.language_model = lang = nn.Module()
        lang.layers = nn.ModuleList([nn.Module()])
        lang.layers[0].self_attn = nn.Module()
        for name in ("q_proj", "v_proj"):
            setattr(lang.layers[0].self_attn, name, nn.Linear(16, 16))
        lang.norm = nn.LayerNorm(16)
        self.model.action_embed = nn.Embedding(2, 16)
        self.model.score_embed = nn.Embedding(1, 16)
        self.lm_head = nn.Linear(16, 32)

    def forward(self, input_ids, **kwargs):
        x = self.model.visual(self.model.embedding(input_ids))
        lang = self.model.language_model
        attn = lang.layers[0].self_attn
        return SimpleNamespace(hidden_states=lang.norm(attn.q_proj(x) + attn.v_proj(x)))


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.vlm = TinyVLM()
        self.state_projector_choice = nn.Linear(3, 16)
        self.expert = nn.Linear(16, 1)

    def forward(self, inputs, return_loss):
        assert set(inputs) == {"state", "input_ids", "action_vlm_condition_segments"}
        return {"loss": self.expert(self.vlm(inputs["input_ids"]).hidden_states).square().mean()}


def test_stages():
    torch.manual_seed(1)
    model = FourStage(TinyPolicy(), codebook=16)
    segments = torch.tensor([[0, 8], [11, 19]])
    data = dict(state=torch.randn(2, 1, 3), input_ids=torch.randint(0, 32, (1, 22)),
                action_vlm_condition_segments=segments)
    h = torch.randn(1, 22, 16)
    orig = observations(h, segments)
    h[:, 8:] += 123
    assert torch.equal(orig[0], observations(h, segments)[0])
    targets = {}
    for key, pred in model.slots(orig).items():
        shape = pred.shape if key == "q1.progress" else pred.shape[:-1]
        categorical = key.startswith(("q2.", "q7.", "q8."))
        targets[key] = dict(mask=torch.ones(shape, dtype=torch.bool),
                            value=torch.zeros(shape) if categorical else torch.rand_like(pred))
    labels = dict(text=torch.tensor([[1, 2, -100], [3, 4, 5]]),
                  codes=torch.tensor([[5, 6], [6, 7]]), slots=targets)
    for stage in STAGES:
        model.configure(stage)
        if stage == "action":
            try:
                model(data, labels)
                raise AssertionError("accepted auxiliary labels")
            except ValueError:
                pass
        losses = model(data, None if stage == "action" else labels)
        if stage == "joint":
            altered = model(data, dict(labels, text=torch.ones(2, 3, dtype=torch.long),
                                      codes=labels["codes"] + 1))
            for key in ("action", "slots"):
                assert torch.equal(losses[key], altered[key])
        total = objective(stage, losses)
        assert torch.isfinite(total)
        total.backward()
        active = {k.split(".")[0] for k, v in model.named_parameters()
                  if v.grad is not None and v.grad.abs().sum() > 0}
        expected = {"text", "discrete", "codes", "classifier", "policy"}
        assert active == {"ar": expected, "slots": {"slots"}, "joint": expected | {"slots"},
                          "action": {"policy"}}[stage], active
        if stage in ("joint", "action"):
            assert all(p.requires_grad for p in model.policy.parameters())
            vlm = model.policy.vlm.model
            attention = vlm.language_model.layers[0].self_attn
            for block in (vlm.embedding, vlm.visual, attention.q_proj, attention.v_proj,
                          model.policy.expert):
                assert block.weight.grad is not None and block.weight.grad.abs().sum() > 0
        torch.optim.SGD(model.parameters(), lr=0.01).step()
        print(stage, sorted(losses), float(total.detach()))
    before = model(data)["action"]
    fresh = TinyPolicy()
    fresh.load_state_dict(model.policy.state_dict(), strict=True)
    torch.testing.assert_close(before, fresh(data, True)["loss"])


def test_alignment():
    def pack(items):
        return {"annotation_index": torch.tensor([items[1]["annotation_index"]])}
    pack.processor = SimpleNamespace(tokenizer=SimpleNamespace(
        encode=lambda s, **kw: [int(s)], eos_token_id=4))
    assert batch_for([0, 1], [{}, {}], pack, "action", (), 16) == ({}, None)
    rows = [dict(_index=i, codes=[i], text=str(i)) for i in (0, 1)]
    data, labels = batch_for(rows, [{}, {}], pack, "ar", (), 16)
    assert not data and labels["text"].tolist() == [[1, 4]] and labels["codes"].item() == 1


def test_offload():
    ref = [nn.Parameter(torch.randn(5, 4)) for _ in range(3)]
    copy = [nn.Parameter(p.detach().clone()) for p in ref]
    native = torch.optim.AdamW(ref, lr=1e-3, **ADAM)
    offload = CPUAdamW(copy, 1e-3)
    for step in range(3):
        for i, (a, b) in enumerate(zip(ref, copy)):
            a.grad = b.grad = None if i == step else torch.randn_like(a)
        native.step()
        offload.step()
        for a, b in zip(ref, copy):
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    test_offload()
    test_stages()
    test_alignment()
    print("PASS")
