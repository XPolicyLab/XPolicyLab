"""Public WAM gradient, frozen encoders, DCP restart and native format checks."""

import json
import os
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("motubrain2")

from motubrain2.checkpoints.io import load_model
from motubrain2.data.history import SparseHistory
from motubrain2.data.robot import RobotActionProfile
from motubrain2.model import ModelConfig, WorldActionModel
from motubrain2.inference.sampling import sampling_options

from motubrain_sft import model_wrapper as wrapper
from motubrain_sft.distributed import ema_weights, load_checkpoint, make_adamw, save_checkpoint, setup, wrap_model
from motubrain_sft.export import export_bundle
from motubrain_sft.files import sha256
from motubrain_sft.flow import FlowBatch, loss_terms, make_flow, rectified, rtc_delays
from motubrain_sft.profiles import active_mask, preset_profile
from motubrain_sft.train import _step, make_scheduler


def architecture(nano=False):
    return ModelConfig(video_dim=4, action_dim=55, text_dim=8, width=16, heads=2, depth=2, ffn_dim=32,
                       time_dim=16, video_rope=(2, 2, 2), action_rope=2, view_count=3, null_text_length=4,
                       ffn_activation="reglu" if nano else "swiglu", zero_condition_time=nano)


def inputs(device="cpu"):
    return {
        "video": torch.randn(2, 4, 4, device=device), "action": torch.randn(2, 3, 55, device=device),
        "observed": torch.tensor([[True, True, False, False]] * 2, device=device),
        "current_observed": torch.tensor([[False, True, False, False]] * 2, device=device),
        "video_positions": torch.tensor([[[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]] * 2, device=device),
        "view_ids": torch.tensor([[0, 0, 1, 2]] * 2, dtype=torch.long, device=device),
        "text": torch.randn(2, 3, 8, device=device),
        "text_valid": torch.tensor([[True, True, True], [True, True, False]], device=device),
        "action_valid": torch.arange(55, device=device).expand(2, 3, 55) < 20,
    }


@pytest.mark.parametrize("nano", [False, True])
@pytest.mark.parametrize("rtc", [0, 3])
def test_real_wam_gradients_and_masking(nano, rtc, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("inference-only operator called during autograd")

    monkeypatch.setattr(wrapper, "_original_scaled_rms", forbidden)
    monkeypatch.setattr(wrapper, "_original_attention", forbidden)
    monkeypatch.setattr(wrapper, "_original_affine_rms", forbidden)
    wrapper.enable_training_operators()
    model = WorldActionModel(architecture(nano))
    wrapper.checkpoint_blocks(model)
    batch = inputs()
    settings = dict(rtc_max_delay=rtc, latent_condition_noise=dict(probability=1.0, range=[0.5, 0.5]))
    flow = make_flow(batch, model.config, settings)
    assert flow.video_time.shape == ((2, 4) if nano else (2,))
    if nano:
        assert not flow.video_time[:, :2].any()
        assert flow.condition["video_frame_ids"].shape == (2, 4)
    assert torch.equal(flow.video[:, 0], batch["video"][:, 0])
    assert not torch.equal(flow.video[:, 1], batch["video"][:, 1])
    assert not flow.video_target[:, :2].any()
    assert torch.equal(flow.condition["action_valid"], batch["action_valid"])
    assert not flow.action[..., 20:].any()
    if rtc:
        prefix = flow.action_time == 0
        assert torch.equal(flow.action[prefix, :], batch["action"].masked_fill(~batch["action_valid"], 0)[prefix, :])
        assert not flow.action_loss_mask[prefix, :].any()
    condition = wrapper.drop_captions(flow.condition, model.null_text + 5, 1)
    assert torch.equal(condition["text_valid"], batch["text_valid"])
    assert torch.all(condition["text"][batch["text_valid"]] == 5)
    assert torch.equal(condition["text"][1, 2], batch["text"][1, 2])
    output = model(flow.video, flow.action, flow.video_time, flow.action_time, condition)
    errors = loss_terms(output, flow, settings)
    future = loss_terms(output, flow, {**settings, "video_reduction": "future_only"})
    torch.testing.assert_close(future[:, 0], errors[:, 0] * 2)
    errors.sum().backward()
    gradient = model.blocks[0].streams[0].qkv.weight.grad
    assert gradient is not None and gradient.isfinite().all() and gradient.abs().sum() > 0


def test_flow_equation_and_history_anchor():
    x, v = rectified(torch.tensor([1., 3.]), torch.tensor([5., 1.]), torch.tensor(0.25))
    torch.testing.assert_close(x, torch.tensor([2., 2.5]))
    torch.testing.assert_close(v, torch.tensor([4., -2.]))
    assert SparseHistory("causal_9_to_3", 16).indices(160) == [0, 32, 48, 64, 80, 96, 112, 128, 144]


def test_uneven_rtc_per_sample_loss():
    video = torch.zeros(2, 1, 1)
    actions = torch.zeros(2, 24, 29)
    valid = torch.ones_like(actions, dtype=torch.bool)
    valid[1, :13] = False
    flow = FlowBatch(video, actions, None, None, {"observed": torch.ones(2, 1, dtype=torch.bool)},
                     video, actions, valid)
    prediction = actions + torch.tensor([1.0, 3.0 ** 0.5]).view(2, 1, 1)
    errors = loss_terms((video, prediction), flow, {})
    torch.testing.assert_close(errors[:, 1], torch.tensor([1.0, 3.0]))
    assert errors[:, 1].mean().item() == pytest.approx(2.000)
    assert (prediction[valid].square().mean().item()) == pytest.approx(1.629, abs=0.001)
    valid[1] = False
    assert loss_terms((video, prediction), flow, {})[:, 1].mean() == 0.5


@pytest.mark.parametrize("distribution", ["uniform", "exp_decay"])
def test_exclusive_rtc_delays(distribution):
    torch.manual_seed(19)
    draws = rtc_delays(dict(rtc_max_delay=14, rtc_distribution=distribution), 40000, "cpu")
    assert draws.min() == 0 and draws.max() < 14
    proportion = (draws == 0).float().mean().item()
    assert proportion == pytest.approx(1 / 14 if distribution == "uniform" else 1 - torch.exp(torch.tensor(-1)).item(),
                                      abs=0.012)
    assert set(rtc_delays(dict(rtc_choices=[0, 9, 25]), 128, "cpu").tolist()) == {0, 9, 25}


def test_unclipped_grad_spike_skips_adam_and_ema_but_advances_lr():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, video, action, video_time, action_time, condition):
            return video * self.weight, action * self.weight

    model = Tiny()
    parameter = model.weight
    optimizer = make_adamw(model.parameters(), ema=True, lr=0.1, weight_decay=0.0)
    scheduler = make_scheduler(optimizer, steps=4, warmup=2, minimum=1 / 6)
    flat = make_scheduler(torch.optim.AdamW(model.parameters()), steps=4, warmup=0, minimum=1 / 6, schedule="constant")
    assert all(flat.lr_lambdas[0](step) == 1 for step in range(5))
    progress = {"updates": 0}
    run = setup("none", "cpu")
    settings = dict(grad_clip=1.0, grad_spike_factor=20.0)

    def step(target):
        video = torch.zeros(1, 1, 1)
        action = torch.ones_like(video)
        flow = FlowBatch(video, action, None, None, {"observed": torch.ones(1, 1, dtype=torch.bool)},
                         video, torch.full_like(action, target), torch.ones_like(action, dtype=torch.bool))
        return _step([flow], model, model, optimizer, scheduler, [parameter], settings, {}, run, progress, {})

    # Seed one accepted step so the following skipped step advances a live scheduler.
    assert step(0)[2] == "updated"
    average = optimizer.state[parameter]["param_ema"]
    first = parameter.detach().clone()
    decay = 1 - 2 ** -0.75
    torch.testing.assert_close(average, decay + (1 - decay) * first)
    before = average.clone()
    _, norm, status = step(-100)
    assert status == "grad norm spike" and norm > 20
    assert progress["updates"] == 1 and scheduler.last_epoch == 2
    torch.testing.assert_close(parameter, first)
    torch.testing.assert_close(average, before)
    assert step(float("nan"))[2] == "nonfinite"
    assert scheduler.last_epoch == 3 and progress["updates"] == 1


@pytest.mark.parametrize("mode", ["none", "fsdp2"])
def test_dcp_resume_and_native_lora_export(mode, tmp_path, monkeypatch):
    launched = int(os.environ.get("WORLD_SIZE", 1)) > 1
    if (mode == "fsdp2") != launched or (launched and not torch.cuda.is_available()):
        pytest.skip("FSDP2 case uses torchrun with at least two CUDA ranks")
    run = setup(mode, "cpu" if not launched else None)
    try:
        work = run.share_path(tmp_path)
        torch.manual_seed(13)
        wrapper.enable_training_operators()
        raw = WorldActionModel(architecture(True))
        scales = wrapper.enable_lora(raw, 2, 4)
        wrapper.checkpoint_blocks(raw)
        model = wrap_model(raw, run)
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = make_adamw(params, ema=True, lr=1e-2, foreach=False)
        scheduler = make_scheduler(optimizer, steps=2, warmup=0, minimum=0.5)
        progress = dict(step=1, batches=2, updates=0)
        flows = [make_flow(inputs(run.device), raw.config, {}) for _ in range(2)]
        assert _step(flows, model, raw, optimizer, scheduler, params, {}, {}, run, progress, {})[2] == "updated"
        averages = [optimizer.state[p]["param_ema"].detach().clone() for p in params]
        snapshot = work / "dcp"
        save_checkpoint(snapshot, model, optimizer, scheduler, progress, "tiny", run)
        expected = torch.rand((4,), device=run.device)
        for p in params:
            optimizer.state[p]["param_ema"].zero_()
        restored = load_checkpoint(snapshot, model, optimizer, scheduler, "tiny", run)
        torch.testing.assert_close(torch.rand((4,), device=run.device), expected)
        assert restored == progress and scheduler.last_epoch == 1
        from motubrain_sft.distributed import local_shard
        for p, average in zip(params, averages, strict=True):
            torch.testing.assert_close(local_shard(optimizer.state[p]["param_ema"]), local_shard(average))

        recipe = dict(embodiment="arx_x5", profile_name="tiny", num_frames=9,
                      video_action_freq=4, prompt_template="{instruction}")
        profile = preset_profile(recipe)
        active = active_mask(profile["action"]).tolist()
        stats = dict(center=[0.] * 55, scale=[1.] * 55, mask=active, epsilon=1e-6)
        bundle = work / "native"
        previous = [local_shard(p).detach().clone() for p in params]
        init = work / "private-init"
        local_encoders = {key: str(work / f"private-{key}") for key in
                          ("wan", "wan_config", "text_encoder", "da3", "da3_config")}
        if run.rank == 0:
            init.mkdir()
            (init / "config.json").write_text("{}")
            (init / "model.safetensors").write_bytes(b"init fixture")
        run.barrier()
        metadata = dict(weights_source="ema", init=str(init), init_bundle=init, revision="private-branch",
                        encoders={"vae_precision": "bf16", **local_encoders},
                        training=dict(step=1, updates=1, global_batch=4 * run.size))
        with ema_weights(optimizer):
            for p, average in zip(params, averages, strict=True):
                torch.testing.assert_close(local_shard(p), local_shard(average))
            export_bundle(bundle, model, raw.config, recipe, profile, stats, scales, run, metadata=metadata)
        for p, value in zip(params, previous, strict=True):
            torch.testing.assert_close(local_shard(p), value)
        if run.rank == 0:
            from motubrain2.inference.policy import RawPolicy
            from motubrain_sft import native_eval

            loaded = load_model(bundle)
            assert loaded.config.zero_condition_time
            assert all(p.dtype == torch.bfloat16 for p in loaded.parameters())
            assert not any("lora_" in name for name in loaded.state_dict())
            assert sampling_options(bundle) == dict(sampler="euler", steps=30, video_shift=6., action_shift=1.)
            sampling = (bundle / "sampling.json").read_text()
            saved = json.loads(sampling)
            assert saved["weights_source"] == "ema"
            assert saved["init"] == dict(source="local", config_sha256=sha256(init / "config.json"),
                                         weights_sha256=sha256(init / "model.safetensors"))
            assert saved["encoders"] == dict(vae_precision="bf16", text_precision="bf16_fp32_autocast",
                                             text_max_length=4, wan="local", text_encoder="local", da3="local")
            assert saved["training"] == dict(profile_name="tiny", step=1, updates=1, global_batch=4 * run.size)
            assert "recipe" not in saved
            assert not any(value in sampling for value in [str(init), "private-branch", *local_encoders.values()])
            contract = saved["io_contract"]["embodiments"]["arx_x5"]
            assert contract["profile"]["sha256"] == sha256(bundle / "profile.json")
            assert contract["action_stats"]["sha256"] == sha256(bundle / "action_normalization.json")
            assert RobotActionProfile(profile["action"], 55, base_dir=bundle).wire_dim == 14
            seen = {}

            def fake_encoders(config, profile, settings, device):
                seen.update(settings)
                return SimpleNamespace(video=None, text=None, geometry=None)

            monkeypatch.setattr(native_eval, "FrozenEncoders", fake_encoders)
            policy = native_eval.load_native_policy(bundle, device="cpu", embodiment="arx_x5")
            assert isinstance(policy, RawPolicy)
            assert policy.processor.action_steps == 32
            assert seen["wan"] == native_eval.resolve_encoder_settings({})["wan"]
            assert seen["da3"] == native_eval.resolve_encoder_settings({})["da3"]
            override = {"da3": local_encoders["da3"]}
            native_eval.load_native_policy(bundle, device="cpu", embodiment="arx_x5", encoder_settings=override)
            assert seen["da3"] == override["da3"]
    finally:
        run.close()


def test_merge_keeps_original_linear_keys():
    state = {"blocks.0.up.weight": torch.eye(2), "blocks.0.up.lora_a": torch.tensor([[1., 2.]]),
             "blocks.0.up.lora_b": torch.tensor([[3.], [4.]])}
    merged = wrapper.merge_and_unload(state, {"blocks.0.up": 0.5})
    assert merged.keys() == {"blocks.0.up.weight"}
    torch.testing.assert_close(merged["blocks.0.up.weight"], torch.tensor([[2.5, 3.], [2., 5.]]).bfloat16())


def test_frozen_outputs_are_regular_autograd_inputs_and_cache_complete_clips(tmp_path, monkeypatch):
    import numpy as np
    from motubrain2.model.geometry import DA3Encoder
    from motubrain_sft.encoders import FeatureCache, FrozenEncoders, RecipeTextEncoder

    class Text(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            assert not torch.is_grad_enabled()
            return SimpleNamespace(last_hidden_state=torch.ones(1, 2, 8))

    class VAE:
        calls = []
        device = torch.device("cpu")

        def _encode_clip(self, clip):
            assert not torch.is_grad_enabled()
            self.calls.append(len(clip))
            return torch.full((4, (len(clip) - 1) // 4 + 1, 1, 1), float(len(clip)))

    class Geometry(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()), requires_grad=False)

        def forward(self, frames):
            assert not torch.is_grad_enabled()
            assert frames.shape == (1, 1, 3, 280, 504)
            # (-1).lerp(2, .6) = .8; a byte roundtrip would alter this value.
            mean = torch.tensor([0.485, 0.456, 0.406])
            std = torch.tensor([0.229, 0.224, 0.225])
            torch.testing.assert_close(frames[0, 0, :, 0, 0], (0.9 - mean) / std, atol=1e-6, rtol=1e-6)
            return [(torch.ones((1, 1, 720, 1024)),)], None

    def tokenizer(*args, **kwargs):
        return {"input_ids": torch.tensor([[0, 1]]), "attention_mask": torch.tensor([[1, 1]])}

    profile = dict(latent_frames=3, views=[dict(name="head", size=[16, 16], geometry_crop=[0, 0, 0.5, 0.5])])
    enc = FrozenEncoders.__new__(FrozenEncoders)
    enc.profile, enc.video = profile, VAE()
    enc.text = RecipeTextEncoder(tokenizer, Text(), device="cpu")
    enc.text.precision = "bf16_fp32_autocast"
    enc.geometry = DA3Encoder.__new__(DA3Encoder)
    enc.geometry.backbone, enc.geometry.image_size, enc.geometry.layers = Geometry(), (280, 504), (10,)
    pixels = {"head": np.zeros((9, 16, 16, 3), dtype=np.uint8)}
    monkeypatch.setattr(torch, "randn", lambda shape, **kw: torch.full(shape, 2.0))
    settings = dict(pixel_condition_noise=dict(probability=1.0, range=[0.6, 0.6]))
    features = enc.encode(pixels, pixels, "hello", settings)
    assert enc.video.calls == [9, 1, 9]
    assert features["observed"].tolist() == [True, True, True, True, False, False]
    assert features["current_observed"].tolist() == [False, False, False, True, False, False]
    assert features["features"].shape == (1, 720, 1024)
    for key in ("video", "text", "features"):
        value = features[key]
        assert not torch.is_inference(value)
        projection = torch.nn.Linear(value.shape[-1], 1)
        projection(value).sum().backward()
        assert projection.weight.grad is not None

    windows = SimpleNamespace(recipe=dict(flow={}, prompt_template="{instruction}"), manifest=dict(dataset_id="d"))
    cache = FeatureCache(tmp_path, windows, profile, {}, architecture())
    key = cache.key(0, 32, 0)
    assert key != cache.key(0, 33, 0) and key != cache.key(0, 32, 1)
    cache.save(key, features)
    cache.save(key, features)
    torch.testing.assert_close(cache.load(key)["video"], features["video"])
    text_cache = FeatureCache(tmp_path, windows, profile, {}, architecture(), text_only=True)
    text_key = text_cache.text_key("hello")
    text_cache.save(text_key, {key: features[key] for key in ("text", "text_valid")})
    enc.text = None
    online = enc.encode(pixels, pixels, "hello", settings, text=text_cache.load(text_key))
    torch.testing.assert_close(online["text"], features["text"])

@pytest.mark.parametrize("precision,expected_ids", [("bf16", [7, 0]), ("bf16_fp32_autocast", [7])])
def test_loaded_text_encoder_honors_exported_precision(monkeypatch, precision, expected_ids):
    from motubrain2.model.encoders import T5GemmaTextEncoder
    from motubrain_sft.encoders import load_text
    from motubrain_sft.native_eval import resolve_encoder_settings

    mask = torch.tensor([[1, 0]])

    class Model(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            if precision == "bf16":
                assert attention_mask is None
            else:
                torch.testing.assert_close(attention_mask, mask)
            return SimpleNamespace(last_hidden_state=input_ids.float().unsqueeze(-1))

    def from_pretrained(cls, source, *, device, dtype, max_length):
        def tokenizer(*args, **kwargs):
            return {"input_ids": torch.tensor([[7, 0]]), "attention_mask": mask}

        return cls(tokenizer, Model(), device=device, max_length=max_length)

    monkeypatch.setattr(T5GemmaTextEncoder, "from_pretrained", classmethod(from_pretrained))
    settings = resolve_encoder_settings({"text_precision": precision})
    encoder = load_text(architecture(), {}, settings, "cpu")
    # RawProcessor calls this same method when evaluating an exported bundle.
    with torch.inference_mode():
        native = encoder.encode("pick")
    training = encoder.encode("pick")
    torch.testing.assert_close(native["text"].flatten(), torch.tensor(expected_ids).float())
    torch.testing.assert_close(native["text_valid"], torch.ones(len(expected_ids), dtype=torch.bool))
    for key in ("text", "text_valid"):
        assert torch.equal(native[key], training[key])
