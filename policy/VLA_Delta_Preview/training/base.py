"""Training inputs for public Xiaomi XR1 weights and exported policies."""
from hashlib import sha256
import json
from pathlib import Path

POLICY = Path(__file__).resolve().parents[1]
DEFAULT_BASE = POLICY / "checkpoints" / "Xiaomi-Robotics-1-5B" / "model_states.pt"
DEFAULT_SPEC = Path(__file__).with_name("default_inference.json")
DEFAULT_SPEC_SHA256 = "1101a217e340f86b74664731d182e988a6d589948cb0b3fc1188073be8941eab"
FORMAT = "vla-delta-preview-merged-v1"


def training_input(base):
    base = Path(base).expanduser()
    if base.is_dir() and (base / "inference.json").is_file():
        spec = json.loads((base / "inference.json").read_text())
        if spec.get("format") != FORMAT or spec["model"].get("ptp_length", 0):
            raise ValueError("Expected a merged checkpoint with ptp_length=0")
        return spec, base / "model.pt", "merged"

    weights = base / "model_states.pt" if base.is_dir() else base
    if not weights.is_file():
        raise FileNotFoundError(f"Missing {weights}. Run bash download_base.sh or set --base")
    # The published XR1 configuration also pins the action and state statistics.
    raw = DEFAULT_SPEC.read_bytes()
    if sha256(raw).hexdigest() != DEFAULT_SPEC_SHA256:
        raise ValueError(f"Unexpected training configuration checksum: {DEFAULT_SPEC}")
    spec = json.loads(raw)
    cfg = spec["model"]
    if spec.get("format") != FORMAT or cfg["type"] != "xr1" or cfg.get("ptp_length", 0):
        raise ValueError("Expected the XR1 posttraining configuration with ptp_length=0")
    return spec, weights, "xr1"


def load_initial_weights(policy, path, layout):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if layout == "xr1":
        module = state.get("module")
        if not module or not all(key.startswith("model.") for key in module):
            raise ValueError("Expected Xiaomi model_states.pt with module/model.* parameters")
        state = {key.removeprefix("model."): value for key, value in module.items()}
    policy.load_state_dict(state, strict=True)
