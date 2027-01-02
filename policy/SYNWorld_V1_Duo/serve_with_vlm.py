"""Run the XPolicyLab policy server with its own SGLang process on a separate GPU."""

import os
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path

import httpx
from XPolicyLab.policy.SYNWorld_V1_Duo.synworld.checkpoint import resolve_checkpoint
from XPolicyLab.setup_policy_server import main, parse_args_and_config

POLICY_DIR = Path(__file__).resolve().parent
UTILS = POLICY_DIR.parents[1] / "utils"
VLM_ENV = POLICY_DIR / ".venv-vlm"
STARTUP_TIMEOUT_S = 1200


def wait_for_vlm(process: subprocess.Popen, port: str) -> None:
    """Wait for model readiness and verify that the listener belongs to our process."""
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    with httpx.Client(timeout=2, trust_env=False) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f"SGLang exited during startup (status {process.returncode})")
            try:
                ready = client.get(f"http://127.0.0.1:{port}/health").status_code == 200
            except httpx.TransportError:
                ready = False
            if ready:
                check = UTILS / "wait_for_policy_server.sh"
                subprocess.run(
                    ["bash", check, "127.0.0.1", port, str(process.pid), "SGLang", "0"], check=True
                )
                return
            time.sleep(1)
    raise TimeoutError(f"SGLang did not become ready within {STARTUP_TIMEOUT_S} seconds")


def stop_vlm(process: subprocess.Popen) -> None:
    """Stop only the process group created for this evaluation, including GPU workers."""
    # A terminal interrupt can be followed by a second signal from eval.sh.
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, signal.SIG_IGN)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=15)
    # A failed launcher may have left workers behind even if it exited cleanly.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def serve(config: dict) -> None:
    """Resolve one snapshot for both models and override the endpoint for this run only."""
    gpu = os.environ["VLM_GPU_ID"].strip()
    if not gpu or "," in gpu or gpu in os.environ["CUDA_VISIBLE_DEVICES"].split(","):
        raise ValueError("Set VLM_GPU_ID to one GPU distinct from the policy GPU")
    if not os.access(VLM_ENV / "bin/python", os.X_OK):
        raise RuntimeError("Run bash install.sh --with-vlm before setting VLM_GPU_ID")

    root = resolve_checkpoint(config, POLICY_DIR, include_vlm=True)
    port = subprocess.check_output(["bash", UTILS / "get_free_port.sh"], text=True).strip()
    config["checkpoint_path"] = str(root)
    config["vlm_endpoint"] = f"http://127.0.0.1:{port}/v1/chat/completions"
    os.environ.pop("VLM_API_KEY", None)  # Credentials belong to the external service.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, VIRTUAL_ENV=str(VLM_ENV))
    env["PATH"] = f"{VLM_ENV}/bin:{env['PATH']}"
    launcher = POLICY_DIR / "serve_vlm.sh"
    process = subprocess.Popen(
        ["bash", launcher, root, "--port", port, "--served-model-name", config["vlm_model"]],
        env=env,
        start_new_session=True,
    )
    try:
        wait_for_vlm(process, port)
        main(config)
    finally:
        stop_vlm(process)


def on_termination(signum: int, _frame) -> None:
    """Unwind the server when eval.sh terminates a failed run."""
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, on_termination)
    signal.signal(signal.SIGHUP, on_termination)
    serve(parse_args_and_config())
