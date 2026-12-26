"""Prepare aligned self-distillation samples from one round of rollouts."""

import json
from pathlib import Path
import random

from .annotate import AnnotationError, annotate_pair, diagnose_rollout
from .attribution import failure_distribution
from .data.clips import export_clip
from .data.schema import staged_directory, write_json
from .rollout import rollout_groups


def write_annotation_error(folder, error: AnnotationError):
    write_json(folder / "annotation_error.json", {"stage": error.stage, "message": str(error)})


def annotate_groups(comparisons, stage, samples, seed, backend, replay):
    index = 0
    for group, attempts in comparisons:
        folders = [Path("clips") / f"{i:06d}" for i in range(index, index + len(attempts))]
        index += len(attempts)
        if replay:
            diagnoses, distribution = [None], None
        else:
            diagnoses = []
            for (failed, _), relative in zip(attempts, folders):
                try:
                    diagnoses.append(diagnose_rollout(failed, samples, backend, stage / relative))
                except AnnotationError as error:
                    write_annotation_error(stage / relative, error)
                    diagnoses.append(None)
            valid = [result for result in diagnoses if result is not None]
            distribution = failure_distribution(valid, len(diagnoses) - len(valid))
            group["failure_distribution"] = distribution

        for (failed, success), relative, diagnosis in zip(attempts, folders, diagnoses):
            result = ("annotation_error", None, {})
            if replay or diagnosis is not None:
                try:
                    result = annotate_pair(failed, success, samples, seed, backend, replay,
                                           stage / relative, diagnosis, distribution)
                except AnnotationError as error:
                    write_annotation_error(stage / relative, error)
            yield failed, success, relative, result


def prepare(rollouts: Path, output: Path, samples: int, seed: int, backend=None, replay_path: Path | None = None):
    groups = rollout_groups(rollouts)
    comparisons = []
    statistics = []
    rng = random.Random(seed)
    for (policy, task, scene), episodes in sorted(groups.items()):
        successes = sorted((row for row in episodes if row["success"]), key=lambda row: row["episode_id"])
        failures = sorted((row for row in episodes if not row["success"]), key=lambda row: row["episode_id"])
        group = {"policy_id": policy, "task_id": task, "scene_id": scene,
                 "successes": len(successes), "rollouts": len(episodes),
                 "success_rate": len(successes) / len(episodes)}
        statistics.append(group)
        if successes and failures:
            rng.shuffle(successes)
            attempts = [(failed, successes[i % len(successes)]) for i, failed in enumerate(failures)]
            comparisons.append((group, attempts))
    if replay_path and sum(len(attempts) for _, attempts in comparisons) != 1:
        raise ValueError("Replay fixture requires exactly one attempted comparison")
    replay = None
    if replay_path:
        replay = json.loads((replay_path / "run.json").read_text(encoding="utf-8"))
        if (replay["samples"], replay["seed"]) != (samples, seed):
            raise ValueError("Replay requires the recorded sample count and seed")
        replay["failure"] = json.loads((replay_path / "failure_analysis.json").read_text(encoding="utf-8"))
        if replay["failure"]["status"] == "localized":
            replay["success"] = json.loads((replay_path / "success_match.json").read_text(encoding="utf-8"))
    reviews = []
    accepted = set()
    annotation_errors = 0
    with staged_directory(output) as stage:
        stage.mkdir()
        with (stage / "pairs.jsonl").open("w", encoding="utf-8") as pairs:
            for failed, success, relative, result in annotate_groups(comparisons, stage, samples, seed, backend, replay):
                status, selection, digests = result
                identity = {
                    "episode_id": success["episode_id"], "source_failure_episode_id": failed["episode_id"],
                    "policy_id": success["policy_id"], "task_id": success["task_id"], "scene_id": success["scene_id"],
                }
                review = {**identity, "status": status, "annotation_dir": str(relative), "source_sha256": digests}
                reviews.append(review)
                if status == "annotation_error":
                    annotation_errors += 1
                if selection is None:
                    continue
                video, span = selection
                key = (success["episode_id"], *span)
                if key in accepted:
                    review["status"] = "duplicate"
                    continue
                accepted.add(key)
                clip = export_clip(video, success, span, stage / relative)
                pair = {
                    **identity, **clip, "instruction": success["instruction"], "source_sha256": digests,
                    "video": str(relative / "selected.mp4"), "actions": str(relative / "actions.csv"),
                    "frame_map": str(relative / "frames.json"),
                }
                if "seed" in success:
                    pair["rollout_seed"] = success["seed"]
                pairs.write(json.dumps(pair, ensure_ascii=False) + "\n")
        summary = {
            "seed": seed, "samples": samples, "groups": statistics, "reviews": reviews,
            "matched_clips": len(accepted),
            "annotation_errors": annotation_errors,
            "annotation_source": replay["annotation_source"] if replay else backend.annotation_source,
        }
        write_json(stage / "summary.json", summary)
    return summary
