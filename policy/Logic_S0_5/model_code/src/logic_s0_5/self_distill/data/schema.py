"""Readers and output helpers for rollout and annotation manifests."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .video import Evidence


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            entry = json.loads(line)
            if not isinstance(entry, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield entry


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@contextmanager
def staged_directory(path: Path):
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.mkdir()
    try:
        with TemporaryDirectory(prefix=".logical-s05-", dir=path.parent) as scratch:
            stage = Path(scratch) / "result"
            yield stage
            stage.replace(path)
    except BaseException:
        path.rmdir()
        raise


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def object_schema(**properties):
    return {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }


STRING = {"type": "string"}
FRAME = {"type": "integer", "minimum": 0}
WINDOW = object_schema(first_frame=FRAME, last_frame=FRAME)
OPTIONAL_WINDOW = {"anyOf": [WINDOW, {"type": "null"}]}
EVIDENCE = {"type": "array", "items": object_schema(frame=FRAME, observation=STRING)}
FAILURE_MODES = ("missing_transition", "loss_of_control", "wrong_state", "wrong_order", "other")
FAILURE_PHASES = ("approach", "grasp", "transport", "manipulate", "place", "release", "other", "unknown")
OPTIONAL_FRAME = {"anyOf": [FRAME, {"type": "null"}]}
CANDIDATE = object_schema(
    operation=STRING, mode={"type": "string", "enum": list(FAILURE_MODES)}, window=WINDOW,
    evidence=EVIDENCE, alternative_explanation=STRING,
)
ANNOTATION_SCHEMAS = {
    "failure_proposals": object_schema(
        candidates={"type": "array", "items": CANDIDATE, "maxItems": 3}, visibility_limit=STRING,
    ),
    "failure": object_schema(
        status={"type": "string", "enum": ["localized", "uncertain"]},
        summary=STRING, operation=STRING, first_cue=STRING, last_cue=STRING,
        completion_cue=STRING, window=OPTIONAL_WINDOW, evidence=EVIDENCE,
        phase={"type": "string", "enum": list(FAILURE_PHASES)},
        mode={"type": "string", "enum": list(FAILURE_MODES)},
        observed_cause=STRING, failure_frame=OPTIONAL_FRAME,
    ),
    "success": object_schema(
        status={"type": "string", "enum": ["matched", "no_match"]},
        rationale=STRING, completion_visible={"type": "boolean"},
        completion_frame=OPTIONAL_FRAME,
        window=OPTIONAL_WINDOW, evidence=EVIDENCE,
    ),
}


def cited_frames(evidence: list[dict], allowed: set[int], kind: str) -> set[int]:
    cited = set()
    if not isinstance(evidence, list):
        raise ValueError(f"{kind}: evidence must be an array")
    for entry in evidence:
        if (not isinstance(entry, dict) or set(entry) != set(EVIDENCE["items"]["properties"])
                or type(entry["frame"]) is not int or entry["frame"] not in allowed
                or not isinstance(entry["observation"], str) or not entry["observation"].strip()):
            raise ValueError(f"{kind}: evidence must describe a frame shown to the model")
        cited.add(entry["frame"])
    return cited


def selected_interval(window, allowed: set[int], cited: set[int], kind: str) -> tuple[int, int]:
    if not isinstance(window, dict) or set(window) != set(WINDOW["properties"]):
        raise ValueError(f"{kind}: expected one window object with first_frame and last_frame; "
                         f"got {type(window).__name__}")
    first, last = window["first_frame"], window["last_frame"]
    if (type(first) is not int or type(last) is not int or first not in allowed or last not in allowed
            or first >= last or len({i for i in cited if first <= i <= last}) < 2):
        raise ValueError(f"{kind}: expected increasing sampled endpoints and two evidence frames in the window")
    return first, last


def checked_proposals(annotation: dict, available: list[Evidence]) -> list[tuple[int, int]]:
    kind = "failure_proposals"
    schema = ANNOTATION_SCHEMAS[kind]["properties"]
    if not isinstance(annotation, dict) or set(annotation) != set(schema):
        raise ValueError(f"{kind}: unexpected annotation fields")
    candidates = annotation["candidates"]
    if not isinstance(annotation["visibility_limit"], str) or not isinstance(candidates, list) or len(candidates) > 3:
        raise ValueError(f"{kind}: expected at most three candidates and a visibility note")
    allowed = {sample.frame for sample in available}
    windows = []
    for candidate in candidates:
        if (not isinstance(candidate, dict) or set(candidate) != set(CANDIDATE["properties"])
                or candidate["mode"] not in FAILURE_MODES
                or not all(isinstance(candidate[field], str) and candidate[field].strip()
                           for field in ("operation", "alternative_explanation"))):
            raise ValueError(f"{kind}: invalid candidate")
        cited = cited_frames(candidate["evidence"], allowed, kind)
        windows.append(selected_interval(candidate["window"], allowed, cited, kind))
    return windows


def checked_window(annotation: dict, kind: str, available: list[Evidence],
                   *, legacy_failure: bool = False) -> tuple[int, int] | None:
    schema = ANNOTATION_SCHEMAS[kind]["properties"]
    if legacy_failure:
        schema = {key: field for key, field in schema.items()
                  if key not in {"phase", "mode", "observed_cause", "failure_frame"}}
    positive, negative = schema["status"]["enum"]
    if not isinstance(annotation, dict) or set(annotation) != set(schema):
        raise ValueError(f"{kind}: unexpected annotation fields")
    status = annotation["status"]
    if status not in (positive, negative):
        raise ValueError(f"{kind}: expected {positive} or {negative}")
    for field, field_type in schema.items():
        if "enum" in field_type and annotation[field] not in field_type["enum"]:
            raise ValueError(f"{kind}: invalid field {field}")
        if field_type == STRING and (
            not isinstance(annotation[field], str) or (status == positive and not annotation[field].strip())
        ):
            raise ValueError(f"{kind}: invalid field {field}")
    allowed = {sample.frame for sample in available}
    cited = cited_frames(annotation["evidence"], allowed, kind)
    window = annotation["window"]
    if kind == "success" and annotation["completion_visible"] is not (status == positive):
        raise ValueError("success: status must agree with whether completion was visible")
    if status == negative:
        if window is not None or any(annotation.get(field) is not None
                                     for field in ("completion_frame", "failure_frame")):
            raise ValueError(f"{kind}: {negative} requires null frame selections")
        return None
    first, last = selected_interval(window, allowed, cited, kind)
    if not legacy_failure:
        field = "completion_frame" if kind == "success" else "failure_frame"
        node = annotation[field]
        if type(node) is not int or node not in cited or not first <= node <= last:
            raise ValueError(f"{kind}: cite {field} inside the selected window")
    return first, last
