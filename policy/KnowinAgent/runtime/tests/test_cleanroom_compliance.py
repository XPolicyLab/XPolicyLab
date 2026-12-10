"""Compliance checks for public observation boundaries, zero step_lim/internal-field access,
standard XPolicyLab model_client RPC in deploy.py, and required adapter layout."""

from __future__ import annotations

import ast
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
ADAPTER_ROOT = REPO_ROOT.parent

REQUIRED_ADAPTER_FILES = (
    "README.md",
    "__init__.py",
    "install.sh",
    "eval.sh",
    "setup_eval_policy_server.sh",
    "setup_eval_env_client.sh",
    "deploy.yml",
    "deploy.py",
    "model.py",
    "download_checkpoint.sh",
)
REQUIRED_DEPLOY_KEYS = (
    "policy_name",
    "protocol",
    "host",
    "port",
    "bench_name",
    "task_name",
    "env_cfg_type",
    "seed",
    "action_type",
    "eval_batch",
)
FORBIDDEN_ENV_TOKENS = (
    "step_lim",
    "take_action_cnt",
    "end_flag",
    "native_steps_remaining",
    "usable_native_steps",
    "MIN_BUDGET_FOR_AUDIT",
    "MIN_BUDGET_FOR_CRITIC",
    "over_budget",
)


def test_finish_audit_never_references_episode_over_or_end_flag():
    for rel in ("finish_audit.py", "visual_critic.py"):
        src = (REPO_ROOT / "knowin_agent" / "agents" / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("episode_over", "end_flag", "success", "reward_manager"):
                raise AssertionError(f"{rel} accesses attribute {node.attr!r}")
            if isinstance(node, ast.Name) and node.id in ("episode_over", "end_flag"):
                raise AssertionError(f"{rel} references name {node.id!r}")


def test_runtime_and_adapter_never_access_step_lim_or_internal_env_fields():
    targets = [
        ADAPTER_ROOT / "deploy.py",
        ADAPTER_ROOT / "model.py",
        *(p for p in (REPO_ROOT / "knowin_agent").rglob("*") if p.is_file() and "__pycache__" not in p.parts),
    ]
    hits: list[str] = []
    for path in targets:
        if path.suffix not in (".py", ".md", ".txt", ".json"):
            continue
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_ENV_TOKENS:
            if re.search(rf"\b{re.escape(token)}\b", text):
                hits.append(f"{path.relative_to(ADAPTER_ROOT)}: {token}")
    assert not hits, f"forbidden evaluator/budget tokens found: {hits}"


def test_deploy_py_uses_standard_model_client_rpc_and_public_task_env_only():
    src = (ADAPTER_ROOT / "deploy.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    allowed_task_env_attrs = {"is_episode_end", "get_obs", "take_action", "num_envs"}
    seen_task_env_attrs: set[str] = set()
    rpc_funcs: set[str] = set()
    uses_validate = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "TASK_ENV":
            assert node.attr in allowed_task_env_attrs, f"deploy.py accessed non-standard TASK_ENV.{node.attr}"
            seen_task_env_attrs.add(node.attr)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "validate_action_chunk":
                uses_validate = True
            if isinstance(node.func, ast.Name) and node.func.id == "getattr" and node.args:
                first = node.args[0]
                if isinstance(first, ast.Name) and first.id == "TASK_ENV":
                    attr = node.args[1]
                    assert isinstance(attr, ast.Constant) and attr.value in allowed_task_env_attrs
                    seen_task_env_attrs.add(str(attr.value))
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "model_client"
                and node.func.attr == "call"
            ):
                for kw in node.keywords:
                    if kw.arg == "func_name" and isinstance(kw.value, ast.Constant):
                        rpc_funcs.add(str(kw.value.value))

    assert {"is_episode_end", "get_obs", "take_action"}.issubset(seen_task_env_attrs)
    assert {"reset", "update_obs", "get_action"}.issubset(rpc_funcs)
    assert uses_validate, "deploy.py must validate action chunks with validate_action_chunk"


def test_adapter_has_required_xpolicylab_files():
    missing = [name for name in REQUIRED_ADAPTER_FILES if not (ADAPTER_ROOT / name).is_file()]
    assert not missing, f"missing adapter files: {missing}"


def test_deploy_yml_has_standard_keys_and_matches_directory():
    text = (ADAPTER_ROOT / "deploy.yml").read_text(encoding="utf-8")
    keys = dict(re.findall(r"^([A-Za-z_]+):\s*(.*?)\s*$", text, flags=re.MULTILINE))
    missing = [k for k in REQUIRED_DEPLOY_KEYS if k not in keys]
    assert not missing, f"deploy.yml missing keys: {missing}"
    assert keys["policy_name"] == ADAPTER_ROOT.name
    assert keys["protocol"] == "ws"
    assert keys["eval_batch"] == "false"


def test_adapter_resolves_bundled_runtime():
    src = (ADAPTER_ROOT / "_paths.py").read_text(encoding="utf-8")
    assert 'ADAPTER_ROOT / "runtime"' in src
    assert (ADAPTER_ROOT / "runtime" / "knowin_agent" / "__init__.py").is_file()
