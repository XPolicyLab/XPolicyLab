"""Run the unbatched XPolicyLab service. No score ingestion or retry controller."""
import asyncio
import os
from pathlib import Path
import signal
import sys
from urllib.parse import urlsplit

import yaml
from client_server.ws.model_server import PolicyServer, PolicyServerConfig
from XPolicyLab.policy.BetaHarness.model import Model

HERE = Path(__file__).resolve().parent


async def _retire_client(proc, grace=5.0):
    """Our client is a fresh session leader. Bash can exit before its simulator."""
    group = proc.pid
    if group <= 1 or group == os.getpgrp():
        raise RuntimeError("invalid client process group")
    try:
        os.killpg(group, signal.SIGTERM)
        deadline = asyncio.get_running_loop().time() + grace
        while asyncio.get_running_loop().time() < deadline:
            os.killpg(group, 0)
            await asyncio.sleep(.05)
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await proc.wait()


async def main(arguments):
    bench, task, checkpoint, robot, action, seed, _, env_gpu, _, env = arguments
    cfg = yaml.safe_load((HERE / "deploy.yml").read_text(encoding="utf8"))
    if cfg["protocol"] != "ws" or cfg.get("eval_batch"):
        raise ValueError("expected unbatched WebSocket profile")
    cfg.update(bench_name=bench, task_name=task, env_cfg_type=robot, action_type=action)
    model = Model(cfg)
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
    await server.start()
    proc = None
    try:
        # Scheduling arguments are passed through to the official client only.
        args = [bench, task, checkpoint, robot, action, seed, env_gpu, env,
                f"ckpt_name={checkpoint},action_type={action}",
                str(urlsplit(server.url).port), "127.0.0.1"]
        client_env = dict(os.environ)
        for key in {os.getenv("BETAHARNESS_API_KEY_ENV") or "OPENAI_API_KEY", "OPENAI_API_KEY",
                    "BETAHARNESS_API_KEY_ENV", "BETAHARNESS_BASE_URL", "BETAHARNESS_PUBLIC_DEMO_DIR",
                    "BETAHARNESS_DATA_ROOT", "BETAHARNESS_REVIEW_INBOX", "BETAHARNESS_CODEX_BIN"}:
            client_env.pop(key, None)
        proc = await asyncio.create_subprocess_exec("bash", str(HERE / "setup_eval_env_client.sh"),
                                                    *args, env=client_env, start_new_session=True)
        code = await proc.wait()
        if code:
            raise SystemExit(code)
    finally:
        if proc is not None and (proc.returncode is None or proc.returncode != 0):
            await _retire_client(proc)
        try:
            await server.stop()
        finally:
            await asyncio.to_thread(model.reset)


async def supervised():
    task = asyncio.current_task()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        loop.add_signal_handler(sig, task.cancel)
    await main(sys.argv[1:])
    print("[MAIN] eval finished", flush=True)


if __name__ == "__main__":
    asyncio.run(supervised())
