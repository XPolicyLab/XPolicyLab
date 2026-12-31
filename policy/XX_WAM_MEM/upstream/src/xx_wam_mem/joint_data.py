"""Prepare and verify the shared RoboDojo/xx training inventory."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import pandas as pd

from .data import prepare, text_cache, validate_text_cache
from .datasets.lerobot.source_repeats import sampling_summary

FORMAT = "xx_wam_mem-joint-xx-v1"
HEAD_CONTEXT_FORMAT = "xx_wam_mem-joint-rynnbrain8b-head-v1"
ARTIFACTS = (
    "all.csv", "train.csv", "val.csv", "dataset_stats.json", "prompts.json",
    "critical_index/manifest.json", "critical_index/start_weights.npz",
    "critical_index/events_summary.json",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _write_json(path, value):
    temporary = Path(path).with_suffix(".partial.json")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def combine_metadata(reference_media, xx_media, holdout):
    """Preserve reference IDs/split; assign xx a disjoint global ID range."""
    roots = [Path(reference_media).resolve(), Path(xx_media).resolve()]
    if roots[0] == roots[1]:
        raise ValueError("Joint training requires two distinct media roots")
    media_root = Path(os.path.commonpath(roots))
    frames = []
    for name, root in zip(("robodojo", "xx"), roots):
        frame = pd.read_csv(root / "full_episode_metadata.csv")
        if frame.empty or frame.episode_index.duplicated().any() or frame.episode_index.isna().any():
            raise ValueError(f"Invalid source episode IDs: {root}")
        if not frame.episode_index.eq(frame.episode_index.astype(int)).all() or (frame.episode_index < 0).any():
            raise ValueError(f"Episode IDs must be nonnegative integers: {root}")
        frame["source_dataset"] = name
        frame["source_episode_index"] = frame.episode_index.astype(int)
        if frames:
            frame["episode_index"] = frame.source_episode_index + int(frames[0].episode_index.max()) + 1
        for column in ("video_path", "parquet_path"):
            frame[column] = [
                (root / str(value)).resolve().relative_to(media_root).as_posix()
                for value in frame[column]
            ]
        frames.append(frame)
    split = json.loads(Path(holdout).read_text())
    if len(frames[0]) != int(split["train_episodes"]) + int(split["val_episodes"]):
        raise ValueError("Reference inventory differs from the original holdout split")
    split["train_episodes"] += len(frames[1])
    return pd.concat(frames, ignore_index=True), split, media_root


def _asset_identity(wan):
    weights = wan / "models_t5_umt5-xxl-enc-bf16.pth"
    stat = weights.stat()
    tokenizer = wan / "google/umt5-xxl"
    files = {str(p.relative_to(tokenizer)): sha256(p) for p in sorted(tokenizer.rglob("*")) if p.is_file()}
    if not files:
        raise FileNotFoundError(tokenizer)
    return {"weights": str(weights), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "tokenizer": files}


def prepare_joint(reference_media, xx_media, output, wan, *,
                  stats="configs/robodojo/normalization_ee16.json",
                  holdout="configs/robodojo/holdout.json", reuse_cache="data/robodojo",
                  device="cuda:0", batch_size=16, resume=False):
    """Stage independently of the training launcher, then publish a ready inventory."""
    reference_media, xx_media, output, wan = map(
        lambda p: Path(p).resolve(), (reference_media, xx_media, output, wan)
    )
    stats, holdout, reuse_cache = map(lambda p: Path(p).resolve(), (stats, holdout, reuse_cache))
    for root in (reference_media, xx_media, reuse_cache):
        if root == output or root in output.parents or output in root.parents:
            raise ValueError("Joint output must be separate from source media and existing caches")
    combined, split, media_root = combine_metadata(reference_media, xx_media, holdout)
    sources = {}
    for name, root in (("robodojo", reference_media), ("xx", xx_media)):
        sources[name] = {"root": str(root), "metadata": sha256(root / "full_episode_metadata.csv")}
        if (root / "conversion.json").exists():
            sources[name]["conversion"] = sha256(root / "conversion.json")
    identity = {"format": FORMAT, "sources": sources, "stats": sha256(stats),
                "holdout": sha256(holdout), "text_encoder": _asset_identity(wan)}
    if output.exists():
        if not resume:
            raise FileExistsError(f"Choose a fresh output or use --resume: {output}")
        report = validate_joint_prepared(output, media_root=media_root, check_tensors=True)
        if report["identity"] != identity:
            raise ValueError("Prepared data identity differs from the requested sources/assets")
        return report
    cache_media_root = reference_media
    cache_manifest = reuse_cache / "preparation.json"
    if cache_manifest.exists() and json.loads(cache_manifest.read_text()).get("format") == FORMAT:
        cached = validate_joint_prepared(reuse_cache)
        for key in ("stats", "holdout", "text_encoder"):
            if cached["identity"][key] != identity[key]:
                raise ValueError(f"Joint reuse-cache {key} differs from the requested preparation")
        if cached["identity"]["sources"]["robodojo"] != sources["robodojo"]:
            raise ValueError("Joint reuse-cache reference media differs from the requested preparation")
        cache_media_root = Path(cached["media_root"]).resolve()
    stage = output.with_name(f".{output.name}.prepare")
    if stage.exists():
        if not resume:
            raise FileExistsError(f"Preparation staging exists; use --resume: {stage}")
        if json.loads((stage / "identity.json").read_text()) != identity:
            raise ValueError("Cannot resume preparation with different sources/assets")
    else:
        stage.mkdir(parents=True)
        _write_json(stage / "identity.json", identity)
    prepared = stage / "prepared"
    ready = stage / "metadata_ready.json"
    if not ready.exists():
        if prepared.exists():
            shutil.rmtree(prepared)  # owned, unpublished staging only
        combined.to_csv(stage / "combined.csv", index=False)
        _write_json(stage / "holdout.json", split)
        prepare(stage / "combined.csv", media_root, stats, prepared, stage / "holdout.json")
        _write_json(ready, {name: sha256(prepared / name) for name in ARTIFACTS})
    else:
        for name, digest in json.loads(ready.read_text()).items():
            if sha256(prepared / name) != digest:
                raise ValueError(f"Staged metadata changed: {name}")
    prompts = json.loads((prepared / "prompts.json").read_text())
    old_prompts = json.loads((reuse_cache / "prompts.json").read_text())
    if sha256(reuse_cache / "dataset_stats.json") != sha256(stats):
        raise ValueError("Joint preparation must reuse the existing normalization statistics")
    copied = 0
    for prompt, relative in prompts.items():
        destination = prepared / relative
        if not destination.exists() and prompt in old_prompts:
            source = reuse_cache / old_prompts[prompt]
            validate_text_cache(source)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".partial.pt")
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
            copied += 1
    print(f"Joint metadata ready: {split['train_episodes']} train, {split['val_episodes']} val; "
          f"{len(prompts)} prompts, copied {copied} cached prompts", flush=True)
    cache_report = text_cache(prepared, wan, device, batch_size, skip_existing=True)
    train, val = pd.read_csv(prepared / "train.csv"), pd.read_csv(prepared / "val.csv")
    old_val = pd.read_csv(reuse_cache / "val.csv")
    # Compare actual held-out episode content/paths, not just its count.
    for column in ("video_path", "parquet_path"):
        old_val[column] = [(cache_media_root / str(p)).resolve().relative_to(media_root).as_posix() for p in old_val[column]]
    pd.testing.assert_frame_equal(val[old_val.columns].reset_index(drop=True), old_val.reset_index(drop=True), check_dtype=False)
    report = {"format": FORMAT, "status": "ready", "identity": identity,
              "media_root": str(media_root), "train": len(train), "val": len(val),
              "train_frames": int((train.trim_end - train.trim_start).sum()),
              "val_frames": int((val.trim_end - val.trim_start).sum()),
              "tasks": int(combined.task_name.nunique()), "prompts": len(prompts),
              "statistics_source": "unchanged reference EE16 statistics",
              "source_train_counts": {str(k): int(v) for k, v in train.groupby("source_dataset").size().items()},
              "text_cache": cache_report,
              "artifacts": {name: sha256(prepared / name) for name in ARTIFACTS},
              "text_cache_sha256": {name: sha256(prepared / name) for name in prompts.values()}}
    _write_json(prepared / "preparation.json", report)
    validate_joint_prepared(prepared, media_root=media_root, check_tensors=True)
    prepared.rename(output)
    print(f"Published joint training data: {output}", flush=True)
    return report


def validate_joint_prepared(directory, *, media_root=None, check_tensors=False):
    directory = Path(directory).resolve()
    report = json.loads((directory / "preparation.json").read_text())
    if report.get("format") not in (FORMAT, HEAD_CONTEXT_FORMAT) or report.get("status") != "ready":
        raise ValueError("Joint data is not ready; run prepare-joint first")
    if media_root is not None and Path(report["media_root"]).resolve() != Path(media_root).resolve():
        raise ValueError("Joint video_root must equal the prepared common media root")
    episode_cache = report["format"] == HEAD_CONTEXT_FORMAT
    index_file = "episode_contexts.json" if episode_cache else "prompts.json"
    required = (set(ARTIFACTS) - {"prompts.json"}) | {index_file}
    if set(report["artifacts"]) != required:
        raise ValueError("Incomplete joint artifact manifest")
    for name, digest in {**report["artifacts"], **report["text_cache_sha256"],
                         **report.get('research_artifacts', {})}.items():
        path = (directory / name).resolve()
        if directory not in path.parents or sha256(path) != digest:
            raise ValueError(f"Joint artifact missing or modified: {name}")
    index = json.loads((directory / index_file).read_text())
    if set(index.values()) != set(report["text_cache_sha256"]):
        raise ValueError(f"Text-cache inventory does not match {index_file}")
    if episode_cache:
        _validate_episode_contexts(directory, index, check_tensors)
    elif check_tensors:
        for name in index.values():
            validate_text_cache(directory / name)
    return report


def _validate_episode_contexts(directory, index, check_tensors):
    columns = ["episode_index", "video_path", "trim_start", "training_prompt", "text_embedding_path"]

    def read_rows(name):
        return pd.read_csv(directory / name, usecols=columns).set_index("episode_index", verify_integrity=True)

    episodes = read_rows("all.csv")
    paths = dict(zip(episodes.index.astype(str), episodes.text_embedding_path))
    if paths != index or not episodes.text_embedding_path.is_unique:
        raise ValueError("Expected exactly one context per episode")
    for split in ("train", "val"):
        rows = read_rows(f"{split}.csv")
        if not rows.equals(episodes.reindex(rows.index)):
            raise ValueError(f"Episode context mapping differs in {split}.csv")
    if check_tensors:
        import torch

        for row in episodes.itertuples():
            item = validate_text_cache(directory / row.text_embedding_path)
            mask = item["mask"]
            length = int(mask.sum())
            if (item["episode_index"] != row.Index or item["video_path"] != row.video_path
                    or item["frame_index"] != row.trim_start or item["training_prompt"] != row.training_prompt
                    or item["input_tokens"] != length + 48 + 7 or item["input_tokens"] > 128
                    or not torch.equal(mask, torch.arange(128) < length)
                    or item["context"][~mask].count_nonzero()):
                raise ValueError(f"Invalid head-frame context for episode {row.Index}")


def validate_joint_training_config(cfg):
    """Fail before model initialization and bind full-state resume to data/sampling."""
    from omegaconf import OmegaConf

    data = Path(cfg.paths.data).resolve()
    train_cfg = cfg.data.train
    report = validate_joint_prepared(data, media_root=train_cfg.video_root)
    for actual, relative in ((train_cfg.metadata_path, "train.csv"),
                             (train_cfg.pretrained_norm_stats, "dataset_stats.json"),
                             (train_cfg.critical_phase_index, "critical_index"),
                             (cfg.evaluation.metadata_path, "val.csv")):
        if Path(actual).resolve() != data / relative:
            raise ValueError(f"Joint configuration must use its prepared {relative}")
    if train_cfg.allow_missing_text_embeddings or not train_cfg.is_training_set or train_cfg.val_set_proportion != 0:
        raise ValueError("Joint training requires complete caches and the prepared train/val split")
    frame = pd.read_csv(data / "train.csv")
    summary = sampling_summary(frame, train_cfg.get("source_repeat_factors"),
                               balance_column=train_cfg.get("balance_column"),
                               balance_weight_overrides=train_cfg.get("balance_weight_overrides"))
    signature = _signature({"artifacts": report["artifacts"], "text_cache": report["text_cache_sha256"],
                            "sampling": OmegaConf.to_container(train_cfg, resolve=True), "seed": int(cfg.seed)})
    cfg.data_signature = signature
    if cfg.resume:
        state = json.loads((Path(cfg.resume) / "trainer_state.json").read_text())
        if state.get("data_signature") != signature:
            raise ValueError("Full-state resume data_signature mismatch: use fresh initialization or resume_ckpt after a data/sampling change")
    return {**summary, "metadata_path": str(Path(train_cfg.metadata_path).resolve()),
            "media_root": str(Path(train_cfg.video_root).resolve()),
            "validation_trajectories": report["val"], "prompts": report["prompts"],
            "data_signature": signature}
