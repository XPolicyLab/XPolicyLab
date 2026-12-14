"""Prepare private host settings for the published RoboDojo configuration."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

import yaml

from tools.calibrate_robodojo_grippers import calibrate


def existing_path(value):
    return Path(value).expanduser().resolve(strict=True)


def check_service(endpoint):
    with urlopen(endpoint.rstrip("/") + "/", timeout=15) as response:
        health = json.load(response)
    if health.get("ready") is not True and health.get("status") != "ready":
        raise ValueError(f"Model service not ready: {endpoint}")


def configure(args):
    policy = Path(__file__).resolve().parent
    root = policy.parents[2]
    work = args.work.expanduser().resolve()
    if work.is_relative_to(root):
        raise ValueError("--work must be outside the RoboDojo checkout")
    assets = root / "Assets/Robots/x5"
    mounts = root / "env_cfg/robot/dual_x5.yml"
    scene = root / "env_cfg/scene/default.yml"
    env_config = root / "env_cfg/arx_x5.yml"
    config = yaml.safe_load(env_config.read_text())
    vision = config["observation"]["vision"]
    if any(vision.get(key) is not False for key in ("depth", "approximate_depth")):
        raise ValueError("Use the RGB-only RoboDojo configuration")
    robot = config["observation"]["robot"]
    if not (robot.get("joint_states") and robot.get("world_ee_state")):
        raise ValueError("Enable joint_states and world_ee_state for ARX X5")
    if not (vision.get("intrinsic_matrix") and vision.get("extrinsic_matrix")):
        if not args.enable_camera_calibration:
            raise ValueError("Enable intrinsics and extrinsics or use --enable-camera-calibration")
        vision.update(intrinsic_matrix=True, extrinsic_matrix=True)
    for path in (assets / "X5A.urdf", mounts, scene):
        path.resolve(strict=True)
    for executable in (args.codex, args.agent_python, args.curobo_python):
        if not os.access(executable, os.X_OK):
            raise ValueError(f"Not an executable: {executable}")
    if args.auth_file.stat().st_mode & 0o077:
        raise ValueError("Restrict the Codex auth file to its owner (chmod 600)")
    if args.agent_user:
        if sys.platform != "linux" or os.geteuid() != 0:
            raise ValueError("--agent-user requires the host to run as root on Linux")
        subprocess.run(["runuser", "-u", args.agent_user, "--", str(args.agent_python),
                        "-c", "import disproof_rua, numpy, cv2"], check=True)
    for endpoint in (args.sam, args.da3, args.grasp):
        check_service(endpoint)

    os.umask(0o077)
    work.mkdir(parents=True, exist_ok=True, mode=0o700)
    if work.stat().st_mode & 0o077:
        raise ValueError("Restrict --work to its owner (chmod 700)")
    grasp = work / "grasp.json"
    binding = calibrate(assets)
    pairs = {"effectors": {"left": binding, "right": binding}}
    grasp.write_text(json.dumps(pairs, indent=2) + "\n")
    settings = {
        "codex_path": str(args.codex),
        "codex_auth_file": str(args.auth_file),
        "model": "gpt-6.2-astra",
        "reasoning_effort": "high",
        "runtime_python": sys.executable,
        "agent_python": str(args.agent_python),
        "agent_user": args.agent_user,
        "max_output_tokens": None,
        "private_paths": [str(work)],
    }
    settings_path = work / "settings.json"
    settings_path.write_text(json.dumps(settings, indent=2) + "\n")
    deploy = yaml.safe_load((policy / "deploy.yml").read_text())
    deploy.update(
        disproof_rua_settings=str(settings_path),
        disproof_rua_output=str(work / "sessions"),
        x5_urdf=str(assets / "X5A.urdf"),
        x5_mounts=str(mounts),
        fixed_fixture=str(scene),
        curobo_python=str(args.curobo_python),
        segmentation_endpoint=args.sam,
        reconstruction_endpoint=args.da3,
        grasp_model_endpoint=args.grasp,
        grasp_geometry_path=str(grasp),
    )
    if args.enable_camera_calibration:
        # Only enable the two public camera metadata fields. Preserve other
        # values and the official evaluator, layouts and scoring.
        env_config.write_text(yaml.safe_dump(config, sort_keys=False))
    deploy_path = work / "deploy.yml"
    deploy_path.write_text(yaml.safe_dump(deploy, sort_keys=False))
    print(deploy_path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--codex", type=existing_path, required=True)
    parser.add_argument("--auth-file", type=existing_path, required=True)
    # Preserve the virtualenv's bin/python path rather than resolving its
    # symlink to the system interpreter.
    parser.add_argument("--agent-python", type=Path, required=True)
    parser.add_argument("--curobo-python", type=Path, required=True)
    parser.add_argument("--agent-user")
    parser.add_argument("--enable-camera-calibration", action="store_true")
    parser.add_argument("--sam", default="http://127.0.0.1:8097")
    parser.add_argument("--grasp", default="http://127.0.0.1:8098")
    parser.add_argument("--da3", default="http://127.0.0.1:8099")
    args = parser.parse_args()
    args.agent_python = args.agent_python.expanduser().absolute()
    args.curobo_python = args.curobo_python.expanduser().absolute()
    configure(args)
