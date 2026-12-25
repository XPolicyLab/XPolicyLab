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
    assert "_is_wait_chunk" not in src and "WAIT_KEY" not in src, "deploy.py must not use custom RPC wait chunks"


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


def test_prompts_and_runtime_contain_no_task_priors_scoring_or_pace_branches():
    forbidden_patterns = (
        r"\bscoring\b",
        r"\bcredit\b",
        r"<\s*75\s*deg",
        r"18\.\.35",
        r"15\.\.38",
        r"25\.\.38",
        r"55\.\.75",
        r"-45\.\.\+45",
        r"65\.0\s*<=\s*abs",
        r"70\.0\s*<=\s*abs",
        r"0\.35,\s*0\.35,\s*-0\.35",
        r"advance_per_stroke_m\s*=\s*0\.0015",
        r"1\.5\s*mm",
        r"11\.2\.\.13\.2",
        r"-0\.17\.\.-0\.21",
        r"pace_margin_ticks\s*>=",
        r"pace_usable\s*<=\s*70",
        r"rim_or_lid_blocked",
        r"\bb[0-9]-o[0-9]+\b",
    )
    forbidden_md_task_nouns = (
        r"\begg\b",
        r"\beggs\b",
        r"\bovoid\b",
        r"\bdome\b",
        r"\bcrescent\b",
        r"\bbasket\b",
        r"\bxylophone\b",
        r"\bmallet\b",
        r"\btoaster\b",
        r"\btoast\b",
        r"\bcardboard\b",
        r"\bflap\b",
        r"\bflaps\b",
        r"\bkeyhole\b",
        r"\bdigit\b",
        r"\bdigits\b",
        r"\bglyph\b",
        r"\bscrew\b",
        r"\bscrews\b",
        r"\blaptop\b",
        r"\bemblem\b",
        r"\bspine\b",
        r"\bheadphones\b",
        r"\bearcup\b",
        r"\bcradle\b",
        r"\bdustpan\b",
        r"\bbroom\b",
        r"\bbristle\b",
        r"\bmacbook\b",
        r"\bcloth\b",
        r"\bclothes\b",
        r"\bshirt\b",
        r"\bsleeve\b",
        r"\bcuff\b",
        r"\bhem\b",
        r"\bunderarm\b",
        r"\bgarment\b",
        r"\bfabric\b",
        r"\bsneaker\b",
        r"\bshoe\b",
        r"\bhammer\b",
        r"\bstapler\b",
        r"\btoothbrush\b",
    )
    official_34_tasks = (
        "arrange_largest_number",
        "build_tower",
        "classify_objects",
        "cover_blocks",
        "deposit_coin",
        "fasten_screws",
        "fill_egg_holder",
        "fill_pen_holder",
        "fold_clothes",
        "hang_mugs",
        "imitate_sorting_sequence",
        "insert_key",
        "insert_tubes",
        "make_kong",
        "make_toast",
        "match_and_pick_from_conveyor",
        "organize_table",
        "pack_objects_into_box",
        "play_Xylophone",
        "play_stacking_toy",
        "play_tic_tac_toe",
        "plug_in_charger",
        "pour_balls_into_vase",
        "pour_liquid_into_cup",
        "press_by_number",
        "push_T",
        "put_bottles_into_dustbin",
        "sort_nesting_dolls_by_size",
        "stack_blocks",
        "stack_bowls",
        "store_laptop_and_headphones",
        "swap_T",
        "swap_blocks",
        "sweep_blocks",
    )
    md_targets = list((REPO_ROOT / "knowin_agent").rglob("*.md"))
    py_targets = [
        p
        for p in (REPO_ROOT / "knowin_agent").rglob("*.py")
        if "__pycache__" not in p.parts
    ] + [REPO_ROOT / "tests" / "test_v1_harness_upgrades.py"]

    hits: list[str] = []
    for path in md_targets:
        txt = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns + forbidden_md_task_nouns:
            if re.search(pat, txt, flags=re.IGNORECASE):
                hits.append(f"{path.relative_to(REPO_ROOT)}: {pat}")
        for tname in official_34_tasks:
            if re.search(rf"\b{re.escape(tname)}\b", txt, flags=re.IGNORECASE):
                hits.append(f"{path.relative_to(REPO_ROOT)}: task_name:{tname}")
    principles_txt = (REPO_ROOT / "knowin_agent" / "agents" / "prompts" / "principles.md").read_text(encoding="utf-8")
    assert len(principles_txt.splitlines()) <= 65, f"principles.md grew too long ({len(principles_txt.splitlines())} lines > 65)"
    assert len(principles_txt) <= 5800, f"principles.md grew too large ({len(principles_txt)} chars > 5800)"
    for metric_pat in (r"\b\d+(?:\.\d+)?\s*(?:mm|cm)\b", r"\b0\.\d+\s*m\b"):
        if re.search(metric_pat, principles_txt, flags=re.IGNORECASE):
            hits.append(f"principles.md metric constant: {metric_pat}")
    for path in py_targets:
        txt = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns[2:]:  # Official docstrings in py may mention 'never accesses scoring'
            if re.search(pat, txt, flags=re.IGNORECASE):
                hits.append(f"{path.relative_to(REPO_ROOT)}: {pat}")
        for tname in official_34_tasks:
            if re.search(rf"\b{re.escape(tname)}\b", txt, flags=re.IGNORECASE):
                hits.append(f"{path.relative_to(REPO_ROOT)}: task_name:{tname}")
    assert not hits, f"task-prior, scoring, or budget-branch patterns found: {hits}"
