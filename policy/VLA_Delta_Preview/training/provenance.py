"""Record the data and configuration actually consumed by a training run."""
from pathlib import Path
from hashlib import sha256
import json


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(args, spec, initial, downstream, pretraining):
    result = {"initial_sha256": digest(initial)}
    stats = spec["normalization_and_history"]
    result["normalization_sha256"] = {
        key: sha256(json.dumps(stats[key], separators=(",", ":")).encode()).hexdigest()
        for key in ("mean", "std", "q01", "q99")}
    groups = {"action": (args.downstream / "data", downstream.files)}
    if pretraining is not None:
        groups["pretraining"] = (args.data, pretraining.files)
        result["anchors_sha256"] = digest(args.annotations)
        for name in ("discrete_codec.json", "annotation_index.sqlite"):
            path = args.data.parent.parent / "derived" / name
            if path.is_file():
                result[name] = digest(path)
    path = args.output / "episodes.jsonl"
    with path.open("x") as f:
        for phase, (root, files) in groups.items():
            root = root.resolve()
            for name in sorted(files):
                rel = Path(name).resolve().relative_to(root).as_posix()
                f.write(json.dumps(dict(phase=phase, file=rel, sha256=digest(name))) + "\n")
    result["episodes_sha256"] = digest(path)
    return result
