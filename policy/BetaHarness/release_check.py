"""Verify the installed policy and register the fixed host's public robot interfaces."""
import hashlib
import os
from pathlib import Path
import shutil
from zipfile import ZipFile

FROZEN = Path(__file__).resolve().parent / "frozen"
CLI_DIGEST = "cdcb45aaa01d0f14e298985e09465aebccd47f64ecd298aea44814af7b62bbda"
ROBOT_FILES = {
    "env_cfg/arx_x5.yml": {"7691350159fdeca92fd1b0b2da36913464ccdea3f3251eefb0176aa51db0807f",
                           "b075305b38fb3147c7dece95e5d7e7109d524d961b83e9f25384843c1bc05c81"},
    "env_cfg/robot/dual_x5.yml": {"4eefaccc75c5f83443b7bb85ef1de68ee7a3772e27af2b04a5e8d8769ab9baa1"},
    "Assets/Robots/x5/X5A.urdf": {"7aaa308a1a5b6a213d914db86ba09ddd6252f25cb498ac9a148bfa6c7166a423"},
    "Assets/Robots/x5/robot_config.yml": {"9de4f63b84c0f730623c09af7a2d530d84973981397280b6e4b626b50ba6f1c9"},
    "env/robot_manager/robot_manager.py": {"1306cb6d17b58a04ad8fc298edb6eb9122469048dbc9717dcf246f4f985d9974"},
    "env/observation_manager/obs_manager.py": {
        "58efb045a8a8f87ba4f102243a899138e6903bce783eec6233987d05f3d666fe",
        "c1ab64f2d6e3d078fedbe6b247c4ef6a17fb6ad070685b758b74965081929b6c",
    },
}
EVALUATOR_FILES = {
    "src/eval_client/eval_env.py": {
        "3ae75304d8a840ede2589441f987824f50b2a89cc2ef37f4d43ce0a8dbc4fd88",
        "d60eb3529d0417879e01147832e02d5252a63c57f8177317b8d80976c490f3af",
    },
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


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
        cli = shutil.which(os.getenv("BETAHARNESS_CODEX_BIN", "codex"))
        if not cli or digest(Path(cli)) != CLI_DIGEST:
            raise RuntimeError("Codex CLI differs from the reviewed binary")
    return expected


def register_robot(bench, benchmark, env_cfg, action):
    if (benchmark, env_cfg, action) != ("RoboDojo", "arx_x5", "joint"):
        raise ValueError("release supports RoboDojo/arx_x5/joint")
    # The native success lifecycle is independent of the robot calibration.
    evaluator = "src/eval_client/eval_env.py"
    path = bench / evaluator
    native_ends_on_success = path.is_file() and digest(path) in EVALUATOR_FILES[evaluator]
    os.environ["BETAHARNESS_NATIVE_SUCCESS_ENDS_EPISODE"] = "1" if native_ends_on_success else "0"
    for key in ("BETAHARNESS_GRIPPER_CONTRACT", "BETAHARNESS_LINK6_CONTRACT", "BETAHARNESS_X5_VISUAL_DIR"):
        os.environ.pop(key, None)
    for name, values in ROBOT_FILES.items():
        path = bench/name
        if not path.is_file() or digest(path) not in values:
            reason = "unrecognized SHA-256" if path.is_file() else "missing file"
            print(f"[release] X5 public geometry disabled: {reason}: {name}", flush=True)
            return False
    os.environ["BETAHARNESS_GRIPPER_CONTRACT"] = "x5-normalized-command-echo-v1"
    os.environ["BETAHARNESS_LINK6_CONTRACT"] = "x5a-public-link6-v1"
    os.environ["BETAHARNESS_X5_VISUAL_DIR"] = str(bench / "Assets/Robots/x5")
    return True
