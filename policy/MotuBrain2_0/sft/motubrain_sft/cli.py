"""Prepare, pre-encode or train a Motubrain 2.0 SFT recipe."""

import argparse
from pathlib import Path

from .config import load_recipe
from .data import READERS, Windows, make_manifest
from .files import digest, sha256, write_json
from .normalization import fit, import_stats
from .readers.common import read_json


DEFAULT_ENCODERS = dict(
    wan="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    wan_subfolder="vae",
    text_encoder="google/t5gemma-9b-9b-prefixlm-it",
    da3="depth-anything/DA3-LARGE-1.1",
)


def prepare(args, recipe, profile):
    options = {}
    if args.label_source:
        options["label_source"] = args.label_source
        recipe = {**recipe, "label_source": args.label_source}
    if args.caption_level:
        options["caption_levels"] = args.caption_level
    if args.instruction:
        options["instruction"] = args.instruction
    if args.mbdf_root:
        options["mbdf_root"] = str(Path(args.mbdf_root).resolve(strict=True))
    if args.joint_slots:
        options["joint_slots"] = args.joint_slots
    if args.camera_key:
        options["camera_keys"] = dict(item.split("=", 1) for item in args.camera_key)
    manifest = make_manifest(
        args.format, args.data, recipe, dataset_id=args.dataset_id or str(Path(args.data).resolve()),
        options=options, anchor_stride=args.anchor_stride,
        episodes=read_json(args.episodes_json) if args.episodes_json else None,
        events=read_json(args.events_json) if args.events_json else None,
    )
    manifest["label_contract"] = label_contract(recipe, profile)
    windows = Windows(manifest, recipe, profile)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.stats_file:
        stats = import_stats(args.stats_file, recipe, profile)
        manifest["statistics"] = dict(source="frozen", sha256=sha256(args.stats_file))
    else:
        stats = fit(windows, out, args.stats_max_windows)
        manifest["statistics"] = dict(source="refit")
    stats_path = out / "action_normalization.json"
    write_json(stats_path, stats)
    manifest["stats_sha256"] = sha256(stats_path)
    write_json(out / "dataset.json", manifest)
    print(f"Prepared {len(windows):,} caption windows from {len(windows.records):,} episodes in {out}")


def label_contract(recipe, profile):
    return digest(dict(
        window_index_version=2,
        embodiment=recipe["embodiment"], num_frames=recipe["num_frames"],
        label_source=recipe.get("label_source", "state"),
        video_downsample_rate=recipe["video_downsample_rate"], video_action_freq=recipe["video_action_freq"],
        action_index_mode=recipe.get("action_index_mode", "interpolate"),
        action=profile["action"], normalization=recipe["normalization"],
    ))


def encoder_settings(overrides):
    settings = {**DEFAULT_ENCODERS, "vae_precision": "bf16", **overrides}
    if settings["wan"] != DEFAULT_ENCODERS["wan"] and "wan_subfolder" not in overrides:
        settings["wan_subfolder"] = None
    if settings["wan"] == "Wan-AI/Wan2.2-TI2V-5B" and "wan_file" not in overrides:
        settings["wan_file"] = "Wan2.2_VAE.pth"
    return settings


def _encoder_settings(args, recipe):
    overrides = dict(recipe.get("encoders", {}))
    if args.wan is not None:
        overrides.pop("wan_file", None)
        overrides.pop("wan_subfolder", None)
    for key in (*DEFAULT_ENCODERS, "vae_precision", "wan_config", "da3_config",
                "wan_file", "text_precision", "text_max_length"):
        value = getattr(args, key)
        if value is not None:
            overrides[key] = value
    return encoder_settings(overrides)


def preencode(args, windows, profile, settings):
    import json

    from huggingface_hub import hf_hub_download
    import torch
    from motubrain2.checkpoints.io import split_config
    from motubrain2.model import ModelConfig

    from .distributed import setup
    from .encoders import FeatureCache, FrozenEncoders, encode_text, load_text

    run = setup("auto", args.device)
    try:
        source = Path(args.init).expanduser()
        config = source / "config.json" if source.is_dir() else Path(
            hf_hub_download(args.init, "config.json", revision=args.revision)
        )
        architecture = ModelConfig(**split_config(json.loads(config.read_text()))[0])
        flow = windows.recipe["flow"]
        if args.text_cache:
            cache = FeatureCache(args.text_cache, windows, profile, settings, architecture, text_only=True)
            text = load_text(architecture, profile, settings, run.device)
            prompts = sorted({windows.prompt(number, segment["start"]) for number, segment in windows.segments})
            for prompt in prompts[run.rank::run.size]:
                key = cache.text_key(prompt)
                if not cache.path(key).is_file():
                    cache.save(key, encode_text(text, prompt, settings.get("text_precision", "bf16_fp32_autocast")))
            run.barrier()
            if run.rank == 0:
                print(f"Cached {len(prompts):,} prompts in {args.text_cache}")
            return
        cache = FeatureCache(args.cache, windows, profile, settings, architecture)
        encoders = FrozenEncoders(architecture, profile, settings, run.device)
        for index in range(run.rank, len(windows), run.size):
            episode, anchor = windows.locate(index)
            pixels = None
            for variant in range(args.cache_variants):
                key = cache.key(episode, anchor, variant)
                if cache.path(key).is_file():
                    continue
                if pixels is None:
                    pixels = windows.pixels(episode, anchor)
                rng = torch.Generator().manual_seed(int(key[:16], 16))
                cache.save(key, encoders.encode(*pixels, flow, generator=rng))
        run.barrier()
        if run.rank == 0:
            print(f"Cached {len(windows):,} windows × {args.cache_variants} variants in {args.cache}")
    finally:
        run.close()


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="index local episodes and fit training-target quantiles")
    prep.add_argument("--recipe", required=True)
    prep.add_argument("--format", required=True, choices=READERS)
    prep.add_argument("--data", required=True)
    prep.add_argument("--dataset-id", help="immutable dataset revision or explicit cache namespace")
    prep.add_argument("--output", required=True)
    prep.add_argument("--caption-level", action="append")
    prep.add_argument("--instruction", help="explicit language for a homogeneous native/HDF5 data source")
    prep.add_argument("--mbdf-root", help="pair Astribot v3 episodes with their matching MBDF poses/calibration")
    prep.add_argument("--joint-slots", type=int, nargs="+")
    prep.add_argument("--camera-key", action="append", help="LeRobot override NAME=FEATURE")
    prep.add_argument("--anchor-stride", type=positive, default=1)
    prep.add_argument("--label-source", choices=("state", "action"))
    prep.add_argument("--episodes-json", help="episode-keyed membership, tasks and optional caption segments")
    prep.add_argument("--events-json", help="episode-keyed half-open critical frame intervals")
    stats = prep.add_mutually_exclusive_group()
    stats.add_argument("--stats-max-windows", type=positive)
    stats.add_argument("--stats-file", help="use frozen native affine or exported legacy quantiles")

    for name in ("preencode", "train"):
        command = commands.add_parser(name)
        command.add_argument("--recipe", required=True)
        command.add_argument("--manifest", required=True)
        command.add_argument("--init")
        command.add_argument("--revision")
        command.add_argument("--device", help="cpu or cuda:N; normally selected by torchrun")
        cache = command.add_mutually_exclusive_group(required=name == "preencode")
        cache.add_argument("--cache")
        cache.add_argument("--text-cache")
        command.add_argument("--cache-variants", type=positive, default=1)
        command.add_argument("--wan")
        command.add_argument("--wan-subfolder")
        command.add_argument("--wan-file", help="original Wan2.2 VAE filename within a Hub repository")
        command.add_argument("--wan-config")
        command.add_argument("--text-encoder")
        command.add_argument("--text-precision", choices=("bf16", "bf16_fp32_autocast"))
        command.add_argument("--text-max-length", type=positive)
        command.add_argument("--da3")
        command.add_argument("--da3-config")
        command.add_argument("--vae-precision", choices=("fp32", "bf16"))
    command.add_argument("--output", required=True)
    command.add_argument("--stats", help="defaults to action_normalization.json next to the manifest")
    command.add_argument("--distributed", choices=("auto", "fsdp2", "ddp", "none"), default="auto")
    command.add_argument("--batch-size", type=positive)
    command.add_argument("--grad-accum", type=positive)
    command.add_argument("--workers", type=int, default=0)
    command.add_argument("--steps", type=positive)
    command.add_argument("--seed", type=int)
    command.add_argument("--save-every", type=int)
    command.add_argument("--resume")
    command.add_argument("--export-weights", choices=("ema", "live"))
    command.add_argument("--export-step", type=positive, help="export at this outer step, keeping the recipe LR budget")
    command.add_argument("--lora-rank", type=int, default=0)
    command.add_argument("--lora-alpha", type=float, default=16)
    command.add_argument("--lora-targets", nargs="+", default=["qkv", "projection", "up", "down"])
    args = parser.parse_args()
    recipe, profile = load_recipe(args.recipe)
    if args.command == "prepare":
        prepare(args, recipe, profile)
        return

    args.init = args.init or recipe.get("default_init", "GensPI/Motubrain2.0-Base")
    manifest = read_json(args.manifest)
    if "label_source" in manifest["options"]:
        recipe = {**recipe, "label_source": manifest["options"]["label_source"]}
    windows = Windows(manifest, recipe, profile)
    if windows.manifest["label_contract"] != label_contract(recipe, profile):
        parser.error("Label or normalization settings changed; re-run prepare for this recipe")
    settings = _encoder_settings(args, recipe)
    if args.command == "preencode":
        preencode(args, windows, profile, settings)
    else:
        from .train import train

        if args.seed is None:
            args.seed = recipe.get("seed", 0)
        if args.stats is None:
            args.stats = Path(args.manifest).with_name("action_normalization.json")
            if sha256(args.stats) != windows.manifest["stats_sha256"]:
                parser.error("Prepared stats do not match the manifest; re-run prepare")
        train(args, windows, profile, settings)


if __name__ == "__main__":
    main()
