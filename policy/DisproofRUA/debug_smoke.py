"""Exercise real XPolicyLab transport and episode hooks without inference."""
from multiprocessing.connection import Client
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from uuid import uuid4

import numpy as np

from XPolicyLab.utils.debug_env_client import TestEnv

from .deploy import eval_one_episode


INSTRUCTION = "Protocol smoke test. This is not a scored task."
RGB = (211, 27, 73)


class DebugEnv(TestEnv):
    """Supply RoboDojo fields absent from the generic XPolicyLab fixture."""

    num_envs = 1
    step_lim = 3

    @property
    def take_action_cnt(self):
        return (self.episode_step,)

    def is_episode_end(self):
        return self.episode_step == self.step_lim

    def get_obs(self):
        obs = super().get_obs()
        obs["extra_info"] = {"detailed_instruction": INSTRUCTION}
        for side in ("left", "right"):
            obs["state"][f"{side}_ee_pose"] = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
        for camera in obs["vision"].values():
            camera.pop("depth")
            camera["extrinsic_matrix"] = camera.pop("extrinsics_matrix")
            camera["color"][:] = RGB
        if self.encode_colors:
            self._encode_obs_colors(obs)
        return obs


def run_client(task, robot, action, port, host):
    if os.getenv("DISPROOF_RUA_ROBODOJO_AUDIT"):
        raise ValueError("Unset DISPROOF_RUA_ROBODOJO_AUDIT for the synthetic debug fixture")
    env = DebugEnv({
        "bench_name": "RoboDojo", "task_name": task, "env_cfg_type": robot, "action_type": action,
        "policy_name": "DisproofRUA", "protocol": "ws", "port": int(port), "host": host,
        "policy_server_url": None, "evaluation_id": f"debug-{uuid4().hex}", "trial_id": "debug-trial",
        "action_case_id": None, "repeat_index": None, "max_connect_attempts": 3,
    })
    # Encode only after adding RoboDojo-specific fields.
    env.encode_colors = os.getenv("DEBUG_OBS_ENCODED") == "1"
    env.episode_step_limit = env.step_lim
    try:
        env.episode_step = 0
        eval_one_episode(env, env.model_client)
        if env.episode_step != env.step_lim:
            raise RuntimeError("Debug episode did not reach its native step limit")
    finally:
        env.model_client.close()
    print(f"[DisproofRUA] Protocol smoke passed (encoded={int(env.encode_colors)})")


def fixture_run(case, output, *, settings):
    """Stand in for the Agent/device only, not the policy server or transport."""
    from disproof_rua.runner import RunResult

    output.mkdir()
    with Client(settings.adapter_config["episode_socket"], family="AF_UNIX") as peer:
        first = peer.recv()
        if first["instruction"] != INSTRUCTION:
            raise RuntimeError("Detailed instruction did not reach the policy")
        snapshot = first["snapshot"]
        for step in (0, 1):
            if snapshot["budget"] != {"used": step, "limit": 3}:
                raise RuntimeError("Incorrect native step counters")
            color = snapshot["cameras"]["scene"].rgb
            if np.max(np.abs(color[0, 0].astype(int) - RGB)) > 3:
                raise RuntimeError("Decoded RGB did not preserve channels")
            action = {}
            for side, (_, joints, gripper) in snapshot["effectors"].items():
                action[f"{side}_arm_joint_state"] = list(joints)
                action[f"{side}_ee_joint_state"] = [gripper.commanded_opening]
            peer.send(action)
            snapshot = peer.recv()
    print("[DisproofRUA] Debug verified detailed instruction, RGB, actions and feedback", flush=True)
    return RunResult(case, episode=SimpleNamespace(error=None, model_declared_done=True),
                     codex_status="completed")


def run_server():
    from XPolicyLab.setup_policy_server import main, parse_args_and_config
    from . import model

    config = parse_args_and_config()
    with TemporaryDirectory(prefix="disproof-rua-debug-") as directory:
        root = Path(directory)
        settings = root / "settings.json"
        settings.write_text('{"codex_path": "/unused", "model": "fixture", '
                            '"base_url": "http://unused", "api_key": "unused"}')
        urdf = root / "unused.urdf"
        urdf.touch()
        (root / "robot_config.yml").write_text("gripper_scale: [0, 1]\ngripper_move: {sign: 1}\n")
        mounts = root / "mounts.yml"
        mounts.write_text("robots: {}\n")
        config.update(disproof_rua_settings=str(settings), disproof_rua_output=str(root / "sessions"),
                      x5_urdf=str(urdf), x5_mounts=str(mounts), curobo_python=sys.executable)
        model.run = fixture_run
        main(config)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "server":
        run_server()
    elif mode == "client":
        run_client(*sys.argv[1:])
    else:
        raise ValueError(f"Unexpected protocol smoke mode: {mode}")
