"""Connect Sandbox annotation to the existing round loop and RoboDojo trainer."""

import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

from omegaconf import OmegaConf

from .self_distill.rollout import rollout_groups
from .self_distill.data.schema import staged_directory, write_json

POLICY = Path(__file__).resolve().parents[3]
SOURCE = "data/RoboDojo_ee_lerobot_v30_video"
REVISION = "7289160159f99f9a65d3dc56921b053e14676326"


def collect_module(cfg, work, initial, number):
    """Keep the external policy process separate from the annotation process."""
    output = work / "collection"
    subprocess.run([
        os.environ.get("SANDBOX_PYTHON") or sys.executable, "-m", "logic_s0_5.sandbox", "collect",
        "--collector", cfg.rollout.collector, "--checkpoint", initial,
        "--output", output, "--seed", str(cfg.seed + number - 1),
    ], check=True)
    return Path((output / "manifest.path").read_text().strip())


def collect(cfg, work, initial, number, source):
    """Validate live and recorded episodes with the same Sandbox schema."""
    manifest = source / "rollouts.jsonl" if source else collect_module(cfg, work, initial, number)
    groups = rollout_groups(manifest)
    if not any({row["success"] for row in rows} == {True, False} for rows in groups.values()):
        raise ValueError("Need a success and a failure from the same policy, task and scene")
    with (work / "rollouts.jsonl").open("w") as output:
        for rows in groups.values():
            for row in rows:
                if row["success"] and (row["fps"] != 25 or len(row["action_columns"]) != 16
                                       or len(row.get("state_columns", [])) != 16):
                    raise ValueError(f"Training requires EE16 action/state at 25 Hz: {row['episode_id']}")
                # rollout_groups resolves media paths at the source manifest.
                output.write(json.dumps(row, default=str) + "\n")


def annotate(cfg, work, source):
    """Release the VLM process before loading the VPP2 trainer."""
    manifest = work.parent / "rollout/rollouts.jsonl"
    options = cfg.vlm
    path = work / "annotation.yaml"
    OmegaConf.save(options, path, resolve=True)
    command = [
        os.environ.get("VLM_PYTHON") or sys.executable, "-m", "logic_s0_5.sandbox", "self-distill",
        "--rollouts", manifest, "--backend", options.backend, "--config", path,
        "--output", work / "annotations",
    ]
    if options.backend == "replay":
        if not source:
            raise ValueError("Replay needs inputs_dir/round_NNN/expected")
        command.extend(["--annotations", source / "expected"])
    elif options.backend == "served":
        command.extend(["--base-url", options.base_url, "--model", options.model])
    else:
        command.extend(["--model-path", options.model_path])
    subprocess.run(command, check=True)
    review = work / "annotations/review"
    if not (review / "pairs.jsonl").stat().st_size:
        raise ValueError(f"No matched success clips. Inspect {review / 'summary.json'}")


def configure_sandbox(cfg, dry_run):
    """Check the same collector, recordings and annotation options for both commands."""
    options = cfg.vlm
    if options.backend not in ("vllm", "served", "replay"):
        raise ValueError("Choose vlm.backend=vllm, served or replay")
    if type(options.samples) is not int or not 2 <= options.samples <= 96:
        raise ValueError("vlm.samples must be an integer from 2 to 96")
    if options.model_path:
        options.model_path = str(Path(options.model_path).expanduser().resolve())
    if dry_run:
        return
    if not Path(cfg.wan).is_dir():
        raise ValueError("Set LOGIC_S0_5_WAN_ROOT to the shared Wan directory")
    if cfg.inputs_dir:
        for number in range(1, cfg.num_rounds + 1):
            folder = Path(cfg.inputs_dir) / f"round_{number:03d}"
            if not (folder / "rollouts.jsonl").is_file():
                raise ValueError(f"Missing {folder / 'rollouts.jsonl'}. Check inputs_dir and num_rounds")
            if options.backend == "replay" and not (folder / "expected/run.json").is_file():
                raise ValueError(f"Replay needs {folder / 'expected/run.json'}")
    elif options.backend == "replay":
        raise ValueError("Replay requires inputs_dir")
    else:
        module, _, function = (cfg.rollout.collector or "").partition(":")
        if not module or not function:
            raise ValueError("Set rollout.collector=module:function or inputs_dir")
        cfg.rollout.collector = f"{module}:{function}"
    if options.backend == "vllm" and not (
            options.model_path and (Path(options.model_path) / "config.json").is_file()):
        raise ValueError("Set QWEN_WEIGHTS or vlm.model_path to a local model directory with config.json")
    if options.backend == "served" and not (options.base_url and options.model):
        raise ValueError("Set vlm.base_url and vlm.model for served annotation")


def configure_finetune(cfg):
    """Freeze the public recipe and data paths when starting a new pipeline."""
    from vpp2.cli import CONFIG, load_config

    recipe = load_config(CONFIG / "train_100k.yaml", settings=cfg.finetune)
    if recipe.resume or recipe.resume_ckpt or recipe.init_bundle or recipe.model.skip_dit_load_from_pretrain:
        raise ValueError("The last Sandbox round supplies the fine-tuning weights")
    if type(recipe.max_steps) is not int or recipe.max_steps <= 0:
        raise ValueError("finetune.max_steps must be a positive integer")
    for key in ("data", "media"):
        recipe.paths[key] = str(Path(recipe.paths[key]).expanduser().resolve())
    recipe.paths.wan = cfg.wan
    recipe.output_dir = str(Path(cfg.output_dir) / "robodojo_finetune")
    recipe.save_final_checkpoint = True
    recipe.resume_ckpt_load_video = True
    cfg.finetune = OmegaConf.to_container(recipe, resolve=True)
    cfg.source = str(Path(os.environ.get("VPP2_SOURCE") or POLICY / "data/download" / SOURCE).expanduser().resolve())


def prepare_public(cfg):
    """Reuse existing EE16 assets, or run the same steps as public training."""
    recipe = cfg.finetune
    data, media = Path(recipe.paths.data), Path(recipe.paths.media)
    source = Path(cfg.source)
    metadata = media / "full_episode_metadata.csv"
    if not (data / "train.csv").is_file():
        if not metadata.is_file():
            if not (source / "meta/info.json").is_file():
                if source != POLICY / "data/download" / SOURCE:
                    raise FileNotFoundError(source / "meta/info.json")
                from huggingface_hub import snapshot_download

                snapshot_download("RoboDojo-Benchmark/RoboDojo", repo_type="dataset", revision=REVISION,
                                  allow_patterns=[SOURCE + "/**"], local_dir=POLICY / "data/download")
            with staged_directory(media) as stage:
                subprocess.run(["bash", POLICY / "process_data.sh", "convert", "--source", source,
                                "--output", stage, "--workers", "4"], check=True)
        with staged_directory(data) as stage:
            subprocess.run(["bash", POLICY / "process_data.sh", "prepare", "--metadata", metadata,
                            "--media-root", media, "--output", stage], check=True)
    if not media.is_dir():
        raise FileNotFoundError(media)
    prompts = json.loads((data / "prompts.json").read_text())
    if not prompts or not all((data / path).is_file() and (data / path).stat().st_size for path in prompts.values()):
        subprocess.run(["bash", POLICY / "text_cache.sh", "--data", data, "--wan", cfg.wan], check=True)


def finetune(cfg, initial, dry_run, check_checkpoint):
    """Start the regular public trainer with weights only, never Sandbox optimizer state."""
    from vpp2.cli import validate_config

    recipe = OmegaConf.merge(cfg.finetune, {
        "resume_ckpt": str(initial), "model": {"skip_dit_load_from_pretrain": True},
    })
    validate_config(recipe)
    work = Path(recipe.output_dir)
    output = work / f"checkpoints/weights/step_{recipe.max_steps:06d}.pt"
    print(f"RoboDojo fine-tuning: {initial} -> {output}", flush=True)
    if dry_run:
        return output
    status = work / "complete.json"
    if status.exists():
        if json.loads(status.read_text()) != dict(initial=str(initial), checkpoint=str(output)):
            raise ValueError(f"Inconsistent fine-tuning state: {status}")
        check_checkpoint(output, recipe.max_steps)
        return output
    prepare_public(cfg)
    if work.exists():
        work.rename(work.with_name(f"{work.name}.incomplete-{uuid4().hex[:8]}"))
    work.mkdir()
    path = work / "recipe.yaml"
    OmegaConf.save(recipe, path, resolve=True)
    env = dict(os.environ, NNODES="1", NODE_RANK="0", REQUIRE_RDMA="0",
               LOGIC_ACCELERATE_CONFIG=str(POLICY / "model_code/configs/robodojo/accelerate.yaml"))
    subprocess.run(["bash", POLICY / "train.sh", "--config", path], env=env, check=True)
    check_checkpoint(output, recipe.max_steps)
    write_json(status.with_suffix(".tmp"), dict(initial=str(initial), checkpoint=str(output)))
    status.with_suffix(".tmp").replace(status)
    return output
