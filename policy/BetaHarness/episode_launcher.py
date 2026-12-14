"""Same-host supervisor for the official non-batched sim/debug clients (Linux)."""
import asyncio
import ctypes
import json
import multiprocessing as mp
import os
from pathlib import Path
import secrets
import signal
import sys
import time
from urllib.parse import urlsplit

import yaml
from host_imports import bind_host
from native_accounting import NativeSummary, check_open

HERE = Path(os.path.abspath(__file__)).parent
Model, PolicyServer, PolicyServerConfig = bind_host(HERE)
BENCH = HERE.parents[2]
CONTROL = "BETAHARNESS_ALLOCATOR_TOKEN"
BINDING = "BETAHARNESS_EPISODE_BINDING"


async def _serve_one(cfg, token, used_ports, pipe):
    os.environ[BINDING] = token
    model = Model(cfg)
    servers = []
    try:
        # Keep a duplicate candidate bound until the OS assigns a new port.
        while True:
            server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0))
            await server.start()
            servers.append(server)
            if urlsplit(server.url).port not in used_ports:
                break
        for duplicate in servers[:-1]:
            await duplicate.stop()
        pipe.send(server.url)
        command = await asyncio.to_thread(pipe.recv)
        worker = model.staged.worker
        if command != "retire":
            worker.close()
        await server.stop()
        receipt = worker.retirement()
        valid = (receipt["closed"] is True and receipt["reason"] in ("terminal", "policy_finished") and
                 not worker.channel.counter_fault and worker.channel.phase != "unknown" and
                 (worker.process is None or not worker.process.is_alive()))
        pipe.send(valid)
    finally:
        for server in servers:
            await server.stop()
        model.staged.worker.close()
        pipe.close()


def _child(cfg, token, used_ports, pipe):
    asyncio.run(_serve_one(cfg, token, used_ports, pipe))


def _receive(pipe, timeout):
    if not pipe.poll(timeout):
        raise TimeoutError("episode server did not acknowledge")
    return pipe.recv()


class Allocator:
    def __init__(self, cfg):
        self._cfg = cfg
        self._secret = secrets.token_urlsafe(32)
        self._process = self._pipe = self._binding = None
        self._reset = False
        self._ports = set()
        self._retired_rounds = set()
        self._last_open = None
        self._failed = False
        self._expires = time.monotonic() + 1200

    @property
    def _retired(self):
        return len(self._retired_rounds)

    def _check(self, packet):
        secret = packet.get("token") if isinstance(packet, dict) else None
        if not isinstance(secret, str) or not secrets.compare_digest(secret, self._secret):
            raise ValueError("foreign allocation")

    async def _shutdown(self):
        if self._process is None:
            return
        try:
            if self._process.is_alive():
                self._pipe.send("abort")
                await asyncio.to_thread(self._process.join, 8)
        except (BrokenPipeError, EOFError, OSError):
            pass
        finally:
            self._pipe.close()

    def reset(self):
        # Official per-trial RESET only arms allocation. It never reaches a worker.
        if self._reset or self._process is not None or self._failed:
            self._failed = True
            raise RuntimeError("previous episode did not retire")
        self._reset = True

    async def pair_open(self, packet):
        self._check(packet)
        try:
            if self._failed or not self._reset or self._process is not None:
                raise ValueError("previous episode did not retire")
            self._last_open = check_open(packet, self._last_open)
        except ValueError as exc:
            self._failed = True
            raise RuntimeError("official episode boundary did not advance exactly once") from exc
        self._reset = False
        self._binding = secrets.token_urlsafe(32)
        ctx = mp.get_context("spawn")
        self._pipe, child_end = ctx.Pipe()
        self._process = ctx.Process(target=_child, args=(self._cfg, self._binding, self._ports, child_end))
        self._process.start()
        child_end.close()
        try:
            url = await asyncio.to_thread(_receive, self._pipe, 90)
        except Exception:
            self._failed = True
            raise
        self._ports.add(urlsplit(url).port)
        self._expires = time.monotonic() + float(self._cfg["budget_s"]) + 120
        print(f"[pair] allocated {self._retired + 1} {url} server_pid={self._process.pid}", flush=True)
        return {"url": url, "binding": self._binding}

    async def pair_close(self, packet):
        self._check(packet)
        token = packet.get("binding")
        if (not isinstance(token, str) or self._binding is None or
                not secrets.compare_digest(token, self._binding) or self._failed):
            raise ValueError("foreign or inactive episode")
        try:
            self._pipe.send("retire")
            closed = await asyncio.to_thread(_receive, self._pipe, 15)
            await asyncio.to_thread(self._process.join, 15)
            if closed is not True or self._process.exitcode != 0:
                raise RuntimeError("incomplete native retirement")
        except Exception:
            self._failed = True
            raise
        self._process.close()
        self._pipe.close()
        self._process = self._pipe = self._binding = None
        self._retired_rounds.add(self._last_open[0])
        self._expires = time.monotonic() + 1200
        print(f"[pair] retired {self._retired}", flush=True)
        return True


def _descendants(pid):
    found = set()
    pending = [pid]
    while pending:
        parent = pending.pop()
        for children in Path(f"/proc/{parent}/task").glob("*/children"):
            try:
                children_pids = set(map(int, children.read_text().split()))
            except FileNotFoundError:
                continue
            pending.extend(children_pids - found)
            found.update(children_pids)
    return found


async def _clean_children():
    # Also catch detached worker process groups and children reparented to this subreaper.
    for sig, grace in ((signal.SIGTERM, 2), (signal.SIGKILL, 5)):
        until = time.monotonic() + grace
        while time.monotonic() < until:
            while True:
                try:
                    if not os.waitpid(-1, os.WNOHANG)[0]:
                        break
                except ChildProcessError:
                    break
            children = _descendants(os.getpid())
            if not children:
                return
            for pid in children:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            await asyncio.sleep(.05)
    raise RuntimeError("launcher descendants did not retire")


async def main(args):
    bench, task, checkpoint, env_cfg, action, seed, gpu, env_gpu, policy_env, env = args
    mode = os.getenv("EVAL_ENV_TYPE", "sim") or "sim"
    if mode not in ("sim", "debug"):
        raise ValueError("dedicated allocator supports same-host sim or debug")
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError("could not establish a dedicated process subreaper")
    cfg = yaml.safe_load((HERE / "deploy.yml").read_text())
    if cfg.get("staged") is not True or cfg.get("eval_batch") or cfg.get("protocol") != "ws":
        raise ValueError("allocator requires staged unbatched WS deployment")
    cfg.update(bench_name=bench, task_name=task, ckpt_name=checkpoint, env_cfg_type=env_cfg,
               seed=int(seed), policy_name=HERE.name, action_type=action)
    from release_check import check_policy, register_robot
    wheel_sha = check_policy(cfg["runtime"])
    x5 = register_robot(BENCH, bench, env_cfg, action)
    print(f"[release] wheel={wheel_sha} x5_public_contract={x5}", flush=True)
    allocator = Allocator(cfg)
    control = PolicyServer(allocator, PolicyServerConfig(host="127.0.0.1", port=0))
    await control.start()
    # A new invocation must never consume another job's resume manifest.
    run_id = secrets.token_hex(16)
    info = f"ckpt_name={checkpoint},action_type={action}"
    client_env = dict(os.environ, ROBODOJO_RUN_ID=run_id, ROBODOJO_MAX_BASH_RETRIES="0",
                      ROBODOJO_FATAL_RESTART_COUNT="3")
    client_env.pop(BINDING, None)
    client_env[CONTROL] = allocator._secret
    args = [bench, task, checkpoint, env_cfg, action, seed, env_gpu, env, info,
            str(urlsplit(control.url).port), "127.0.0.1"]
    proc = output = None
    summary = NativeSummary()
    try:
        proc = await asyncio.create_subprocess_exec("bash", str(HERE / "setup_eval_env_client.sh"),
                                                    *args, env=client_env,
                                                    stdout=asyncio.subprocess.PIPE if mode == "sim" else None,
                                                    stderr=asyncio.subprocess.STDOUT if mode == "sim" else None)
        if proc.stdout is not None:
            output = asyncio.create_task(summary.forward(proc.stdout, sys.stdout.buffer))
        while proc.returncode is None:
            if output is not None and output.done():
                output.result()
            if (allocator._failed or time.monotonic() >= allocator._expires or
                    (allocator._process is not None and allocator._process.exitcode not in (None, 0))):
                raise RuntimeError("episode allocation or retirement failed")
            await asyncio.sleep(.1)
        if output is not None:
            await output
        if proc.returncode or allocator._failed or allocator._reset or allocator._process:
            raise RuntimeError(f"official client stopped without complete retirement (exit {proc.returncode})")
        if mode == "debug":
            # The qualified upstream debug CLI runs ten episodes by default and has
            # no benchmark score file. Each must pass action validation and retire.
            if allocator._retired != 10:
                raise RuntimeError("official debug client did not retire all ten episodes")
            print(f"[debug] retired={allocator._retired}; no benchmark scores generated", flush=True)
            print("[MAIN] eval finished", flush=True)
            return
        config_name = yaml.safe_load((BENCH / "env_cfg" / f"{env_cfg}.yml").read_text())["config_name"]
        result = BENCH / "eval_result" / bench / task / HERE.name / config_name / f"{seed}_{info}" / run_id / "_result.json"
        native = json.loads(result.read_text()) if result.is_file() else None
        # RoboDojo main applies this cap after it builds the EvalEnv configuration;
        # env.eval_num can still contain a default. Read the same host-side count inputs
        # only after the client exits. No selector, result or progress files are written.
        settings = yaml.safe_load((BENCH / "task" / bench / "config" / "_task.yml").read_text())
        target = int(settings["tasks"].get(task, {}).get("eval_nums", settings.get("common", {}).get("eval_nums", 50)))
        limit = client_env.get("EVAL_NUM")
        if limit and limit.lower() != "native":
            target = min(target, int(limit))
        receipt = summary.validate(native, retired_rounds=allocator._retired_rounds, target=target)
        print("[pair] official accounting " + json.dumps(receipt, sort_keys=True), flush=True)
    finally:
        if proc and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 1)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
        if output is not None:
            output.cancel()
            await asyncio.gather(output, return_exceptions=True)
        try:
            try:
                await allocator._shutdown()
            finally:
                await _clean_children()
        finally:
            await control.stop()


if __name__ == "__main__":
    async def supervised():
        task = asyncio.current_task()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            loop.add_signal_handler(sig, task.cancel)
        await main(sys.argv[1:])
    asyncio.run(supervised())
