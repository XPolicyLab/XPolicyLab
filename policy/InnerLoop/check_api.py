#!/usr/bin/env python3
"""One small request to the model API with the planner's own settings.

    runtime/planner-env/bin/python check_api.py [--effort low]

It answers three questions before an evaluation is started: is the key found, does the endpoint accept it, and
does the endpoint know the model by the name the planner will ask for. The request goes the way every planning
round goes: the codex program of deploy.yml (``codex_bin``), the endpoint and the model's name of deploy.yml
(``api_base_url``, ``api_model``), the request settings of the planner's model (``model``), an empty codex home
made for this call. It sends one sentence and no image, calls no tool and touches no simulator. The key is read
from the variable named by ``api_key_env`` or from ``api_key_file``; it is never printed.

Exit status 0: the model answered. Anything else: the reason is printed.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent
TREE = POLICY_DIR if (POLICY_DIR / "innerloop" / "__init__.py").is_file() else POLICY_DIR.parents[1]
if str(TREE) not in sys.path:
    sys.path.insert(0, str(TREE))

from innerloop.planner import codex as planner_codex  # noqa: E402

QUESTION = "Reply with exactly OK."


def shell_settings() -> dict:
    """The policy shell's settings, read as the policy server reads them (deploy.yml, then INNERLOOP_* variables)."""
    spec = importlib.util.spec_from_file_location("innerloop_policy_shell", POLICY_DIR / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_config({})


def check(settings: dict, effort: str = "low", timeout_s: float = 180.0) -> tuple[bool, str]:
    api = planner_codex.ModelApi.from_config(settings)
    if api is None:
        return False, ("model_access is account: the planner uses a codex login (codex_home), not an API key. "
                       "Nothing to check here.")
    model = str(settings.get("model") or planner_codex.DEFAULT_MODEL)
    request_model = api.model or model
    program = planner_codex.resolve_codex_bin(settings.get("codex_bin"))
    if not program or not Path(program).is_file():
        return False, planner_codex.NO_CODEX_PROGRAM.format(path=settings.get("codex_bin"))
    try:
        key = api.key()
    except RuntimeError as error:
        return False, str(error)
    home = tempfile.mkdtemp(prefix="innerloop_api_check_")
    try:
        env = planner_codex.codex_environment(home, api_key=(api.key_env, key))
        alias = (request_model, model) if request_model != model else None
        try:
            catalog = planner_codex.model_catalog_without_patch_tool(program, Path(home) / "catalog", env, alias)
        except RuntimeError as error:
            return False, str(error)
        command = [program, "exec", "--skip-git-repo-check", "-s", "read-only"]
        for override in api.overrides() + [f"model_reasoning_effort={json.dumps(effort)}"]:
            command += ["-c", override]
        if catalog is not None:
            command += ["-c", f"model_catalog_json={json.dumps(str(catalog))}"]
        command += ["-m", request_model, QUESTION]
        try:
            done = subprocess.run(command, env=env, cwd=home, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                  timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return False, f"no answer from {api.base_url} within {timeout_s:.0f} s"
        output = (done.stdout + "\n" + done.stderr).replace(key, "<key>")
        answer = done.stdout.strip().splitlines()[-1].strip() if done.stdout.strip() else ""
        where = f"{api.base_url} | model {request_model} | key from the {api.key_source()} | {Path(program).name} {program}"
        if done.returncode == 0 and answer.rstrip(".") == "OK":
            return True, "the model answered: " + where
        wanted = [line for line in output.splitlines() if any(word in line.lower() for word in
                  ("error", "unauthorized", "not found", "not available", "denied", "invalid", "status"))]
        return False, "no answer: " + where + "\n" + "\n".join((wanted or output.splitlines())[-8:])
    finally:
        shutil.rmtree(home, ignore_errors=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--effort", default="low", choices=planner_codex.EFFORTS)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)
    ok, message = check(shell_settings(), args.effort, args.timeout)
    print(("[check_api] OK: " if ok else "[check_api] FAILED: ") + message)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
