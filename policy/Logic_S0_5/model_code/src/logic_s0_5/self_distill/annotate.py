"""Propose, refine, and verify a failure-guided rollout comparison."""

from importlib.resources import files
import base64
import hashlib
import json
from math import ceil
from pathlib import Path
from string import Template

from .attribution import FailureDiagnosis
from .data.schema import ANNOTATION_SCHEMAS, checked_proposals, checked_window, sha256, write_json
from .data.video import Evidence, Video


PROMPTS = {
    "failure_proposals": "propose_failures.md",
    "failure": "diagnose_failure.md",
    "success": "locate_success.md",
    "success_refine": "refine_success.md",
    "success_context": "success_context.md",
}


class AnnotationError(ValueError):
    """A model response failed validation for one annotation pass."""

    def __init__(self, stage: str, error: ValueError):
        super().__init__(str(error))
        self.stage = stage


def prompt_text(kind: str) -> str:
    return files(__package__).joinpath("prompts", PROMPTS[kind]).read_text(encoding="utf-8")


def prompt_hashes() -> dict:
    return {kind: hashlib.sha256(prompt_text(kind).encode()).hexdigest() for kind in PROMPTS}


def request_annotation(backend, kind: str, context: dict, samples: list[Evidence]):
    if kind in {"success", "success_refine"}:
        values = {key: json.dumps(value, ensure_ascii=False, indent=2) for key, value in context.items()}
        rendered = Template(prompt_text("success_context")).substitute(values)
    else:
        rendered = json.dumps(context, ensure_ascii=False)
    content = [{"type": "text", "text": "Input context:\n" + rendered}]
    for sample in samples:
        content.extend((
            {"type": "text", "text": f"Source frame {sample.frame}, elapsed {sample.time_s:.6f} s"},
            {"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(sample.jpeg).decode("ascii"),
            }},
        ))
    content.append({"type": "text", "text": "Return only the requested JSON object for these frames."})
    messages = [
        {"role": "system", "content": prompt_text(kind)},
        {"role": "user", "content": content},
    ]
    schema_kind = "success" if kind == "success_refine" else kind
    try:
        annotation = backend.annotate(messages, ANNOTATION_SCHEMAS[schema_kind])
        if kind == "failure_proposals":
            selection = checked_proposals(annotation, samples)
        else:
            selection = checked_window(annotation, schema_kind, samples)
    except ValueError as error:
        raise AnnotationError(kind, error) from error
    return annotation, selection


def frame_trace(samples: list[Evidence]) -> list[dict]:
    return [{"frame": sample.frame, "time_s": sample.time_s} for sample in samples]


def replay_samples(video: Video, run: dict, kind: str) -> list[Evidence]:
    recorded = run["sampled_frames"][kind]
    if len(recorded) > run["samples"]:
        raise ValueError(f"{kind}: recorded request exceeds its sampling budget")
    samples = video.frames([row["frame"] for row in recorded])
    if frame_trace(samples) != recorded:
        raise ValueError(f"{kind}: replay timestamps differ from the recorded request")
    return samples


def review_failure(backend, video: Video, task: str, limit: int, folder: Path):
    coarse = video.sample(limit)
    proposals, windows = request_annotation(backend, "failure_proposals", {"task": task}, coarse)
    write_json(folder / "failure_proposals.json", {
        "sampled_frames": frame_trace(coarse), "annotation": proposals,
    })
    focus = coarse
    if windows:
        # Include one coarse sampling stride of context on either side.
        context = ceil((len(video.times) - 1) / (len(coarse) - 1))
        first = max(0, min(start for start, _ in windows) - context)
        last = min(len(video.times) - 1, max(end for _, end in windows) + context)
        focus = video.sample(limit, (first, last))
    failure, window = request_annotation(backend, "failure", {"task": task, "coarse_proposals": proposals}, focus)
    return failure, focus, window


def diagnose_rollout(failed: dict, limit: int, backend, folder: Path) -> FailureDiagnosis:
    folder.mkdir(parents=True)
    video = Video.read(failed["video"])
    annotation, focused, window = review_failure(backend, video, failed["instruction"], limit, folder)
    timing = None
    if window is not None:
        failure_time = video.times[annotation["failure_frame"]]
        timing = {
            "failed_window_frames": list(window),
            "failed_window_seconds": [float(video.times[i]) for i in window],
            "failure_frame": annotation["failure_frame"], "failure_time_seconds": float(failure_time),
            "failure_progress": float(failure_time / video.times[-1]),
        }
    write_json(folder / "failure_analysis.json", annotation)
    return FailureDiagnosis(annotation, frame_trace(focused), sha256(video.path), timing)


def review_success(backend, video: Video, context: dict, limit: int, folder: Path):
    if limit >= 4:
        # Retain coverage of the entire success rollout while increasing sampling
        # density around the normalized failure timing from the separate recording.
        end = len(video.times) - 1
        center = round(context["target_failure"]["failure_progress"] * end)
        radius = ceil(end / 8)
        global_count = (limit + 1) // 2
        around_node = (max(0, center - radius), min(end, center + radius))
        indices = set(video.sample_indices(global_count))
        indices.update(video.sample_indices(limit - global_count, around_node))
        coarse = video.frames(sorted(indices))
    else:
        coarse = video.sample(limit)
    candidate, window = request_annotation(backend, "success", context, coarse)
    write_json(folder / "success_candidate.json", {
        "context": context, "sampled_frames": frame_trace(coarse), "annotation": candidate,
    })
    if window is None:
        return candidate, coarse, None

    first, last = window
    context_stride = ceil((len(video.times) - 1) / (len(coarse) - 1))
    focus = video.sample(limit, (max(0, first - context_stride), min(len(video.times) - 1, last + context_stride)))
    review_context = {**context, "candidate_window": candidate["window"]}
    write_json(folder / "success_focus.json", {
        "context": review_context, "sampled_frames": frame_trace(focus),
    })
    review, matched = request_annotation(backend, "success_refine", review_context, focus)
    return review, focus, matched


def annotate_pair(failed: dict, success: dict, samples: int, seed: int, backend, replay: dict | None,
                  folder: Path, diagnosis: FailureDiagnosis | None, distribution: dict | None):
    digests = {
        "failure": diagnosis.source_sha256 if diagnosis else sha256(failed["video"]),
        "success": sha256(success["video"]),
    }
    if digests["failure"] == digests["success"]:
        raise ValueError("Expected distinct successful and failed source videos")
    task = failed["instruction"]
    if replay and (replay["task"] != task or replay["source_sha256"] != digests):
        raise ValueError("Replay annotations do not match the task and source videos")
    if replay:
        folder.mkdir(parents=True)
        failure_video = Video.read(failed["video"])
        failure_samples = replay_samples(failure_video, replay, "failure")
        failure = replay["failure"]
        window = checked_window(failure, "failure", failure_samples, legacy_failure="phase" not in failure)
        write_json(folder / "failure_analysis.json", failure)
        shown = {"failure": frame_trace(failure_samples)}
        localized = window is not None
    else:
        assert diagnosis is not None and distribution is not None
        failure = diagnosis.annotation
        shown = {"failure": diagnosis.sampled_frames}
        localized = diagnosis.timing is not None

    selection = None
    status = failure["status"]
    if localized:
        success_video = Video.read(success["video"])
        if replay:
            success_samples = replay_samples(success_video, replay, "success")
            match = replay["success"]
            matched = checked_window(match, "success", success_samples)
        else:
            context = {
                "task_instruction": task,
                "simulator_outcome": {"episode_id": success["episode_id"], "success": success["success"]},
                "failure_distribution": distribution,
                "target_failure": {
                    "episode_id": failed["episode_id"],
                    **{key: failure[key] for key in ("phase", "mode", "operation", "observed_cause",
                                                     "first_cue", "completion_cue")},
                    **diagnosis.timing,
                },
                "candidate_window": None,
            }
            match, success_samples, matched = review_success(backend, success_video, context, samples, folder)
        shown["success"] = frame_trace(success_samples)
        write_json(folder / "success_match.json", match)
        status = match["status"]
        if matched is not None:
            selection = success_video, matched

    if replay and replay.get("sampled_frames") != shown:
        raise ValueError("Replay sample IDs or timestamps differ from the recorded request")
    metadata = {
        "task": task, "source_sha256": digests, "samples": samples, "seed": seed,
        "sampled_frames": shown,
        **({key: replay[key] for key in ("annotation_source", "model", "backend", "prompts_sha256")}
           if replay else {
               "annotation_source": backend.annotation_source, "model": backend.model_id,
               "backend": backend.name, "prompts_sha256": prompt_hashes(),
           }),
    }
    write_json(folder / "run.json", metadata)
    return status, selection, digests
