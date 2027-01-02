"""Launch the official Mind2Act CLI after the policy has published its identity."""

import json
import os
from pathlib import Path
import subprocess
import time

from .profiles import HERE


def debug_episode(config):
    """Exercise the public packet, one memory update and reset over a live socket."""
    import numpy as np
    from client_server.ws.model_client import WsModelClient
    from .mind2act.test_policy import observation

    settings = json.loads(config.read_text())
    with WsModelClient(url=settings["url"], evaluation_id="mind2act-debug", trial_id="smoke",
                       request_timeout_s=300) as client:
        client.call("reset")
        meta = client.call("get_metadata")
        if not meta["ready"] or any(meta[k] != v for k, v in settings["expected_identity"].items()):
            raise ValueError("Unexpected policy identity")
        for _ in range(2):
            client.call("update_obs", observation())
            reply = client.call("get_action")
            actions = np.asarray(reply["actions"])
            if actions.shape != (meta["action_horizon"], meta["raw_action_dim"]) or not np.isfinite(actions).all():
                raise ValueError("Invalid action chunk")
            print(f"Mind2Act debug received {actions.shape} finite commands", flush=True)
        client.call("reset")
    print("[MAIN] eval finished", flush=True)


def run_scene(cfg, command, env):
    """Bind the official CLI to the new server's own atomic identity file."""
    run = Path(cfg["run_dir"])
    config = run / "config" / "e2e.json"
    if run.exists():
        raise FileExistsError(f"Use a new run directory: {run}")
    debug = os.getenv("EVAL_ENV_TYPE") == "debug"
    if not debug:
        sim = Path(cfg["sim_python"]).expanduser().absolute()
        spec = Path(cfg["spec"]).expanduser().resolve(strict=True)
        assets = Path(cfg["asset_root"]).expanduser().resolve(strict=True)
        if not sim.is_file() or not os.access(sim, os.X_OK) or not spec.is_file() or not assets.is_dir():
            raise ValueError("Expected an executable simulator Python, a spec file and an asset directory")
        # The simulator must import its own pinned RPC client, not the server checkout.
        client_env = os.environ.copy()
        client_env.pop("MIND2ACT_CLIENT_ROOT", None)
        if cfg.get("client_source_root"):
            client_env["MIND2ACT_CLIENT_ROOT"] = str(Path(cfg["client_source_root"]).expanduser().resolve())
    server = subprocess.Popen(command, env=env)
    try:
        deadline = time.monotonic() + 1200
        while not config.is_file():
            if server.poll() is not None:
                raise RuntimeError(f"Mind2Act server exited before readiness ({server.returncode})")
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for Mind2Act server")
            time.sleep(0.5)
        if debug:
            debug_episode(config)
            return
        subprocess.run(
            ["bash", str(HERE / "setup_eval_env_client.sh"), str(sim), str(spec), str(assets),
             str(run), str(cfg["env_gpu_id"])],
            cwd=sim.parent,
            env=client_env,
            check=True,
        )
    finally:
        if server.poll() is None:
            if config.is_file():
                (run / "shutdown").touch()
            else:
                server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
