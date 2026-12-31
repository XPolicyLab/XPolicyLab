"""Verify the installed policy and register the fixed host's public robot interfaces."""
import hashlib
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

FROZEN = Path(__file__).resolve().parent / "frozen"
CLI_DIGEST = "cdcb45aaa01d0f14e298985e09465aebccd47f64ecd298aea44814af7b62bbda"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def policy_cli():
    provided = os.getenv("BETAHARNESS_CODEX_BIN")
    local = FROZEN.parent / ".local/bin/codex"
    binary = shutil.which(provided or (str(local) if local.exists() else "codex"))
    if not binary:
        raise RuntimeError("install the pinned Codex CLI before starting the server")
    return str(Path(binary).absolute())


def check_policy(runtime):
    import betaharness
    expected, filename = (FROZEN/"policy.sha256").read_text().split()
    wheel = FROZEN/filename
    if digest(wheel) != expected:
        raise RuntimeError("policy wheel checksum mismatch")
    package = Path(betaharness.__file__).resolve().parent
    with ZipFile(wheel) as archived:
        for member in archived.namelist():
            if member.startswith("betaharness/"):
                local = package / member.removeprefix("betaharness/")
                if local.read_bytes() != archived.read(member):
                    raise RuntimeError(f"installed policy differs from the release: {member}")
    if runtime == "codex":
        if digest(Path(policy_cli())) != CLI_DIGEST:
            raise RuntimeError("Codex CLI differs from the reviewed binary")
    from betaharness.preview_cad import native, assets
    from XPolicyLab import model_template
    from XPolicyLab.utils import process_data
    import cv2
    native()
    assets()
    # Check import identity only. Never inspect or fingerprint the evaluator.
    root = FROZEN.parents[2]
    if any(not Path(m.__file__).resolve().is_relative_to(root) for m in (model_template, process_data)):
        raise RuntimeError("activate the matching XPolicyLab checkout")
    if not cv2.VideoCapture:
        raise RuntimeError("OpenCV video support required")
    return expected


def register_robot(benchmark, env_cfg, action):
    """Static public embodiment selected once. No access to a simulator installation."""
    if (benchmark, env_cfg, action) != ("RoboDojo", "arx_x5", "joint"):
        raise ValueError("requires the public dual X5 joint profile")
    os.environ["BETAHARNESS_GRIPPER_CONTRACT"] = "x5-normalized-command-echo-v1"
    os.environ["BETAHARNESS_LINK6_CONTRACT"] = "x5a-public-link6-v1"
    return True
