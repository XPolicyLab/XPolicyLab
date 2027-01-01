"""Install and audit the opt-in HarnessTree skill overlay."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

from .rsi_tool import TASKS


TS = {"TABLE_Z", "T_TOP", "T_POLY", "T_CENTROID_X", "S_STEM", "Z_GRIP"}
REMOVED = {TASKS[0]: TS | {"PAD_POLY", "PAD_CENTROID_X"},
           TASKS[1]: TS | {"GRASP_OPEN"},
           TASKS[2]: {"TABLE_Z", "HEIGHTS", "AREA_RATIO", "TABLES", "OBL_BH"}}
DOLL_BOOTSTRAP = '''
from XPolicyLab.policy.HarnessTree.rsi.rsi_tool import doll_calibration, stock_wrist_segment
HEIGHTS, AREA_RATIO, TABLES, OBL_BH, GRASP_WIDTH = doll_calibration(
    _rsi, KINDS, LOOK_H[0], OBL_D, OBL_PITCH
)
'''


class DollCalibrationRefs(ast.NodeTransformer):
    def visit_FunctionDef(self, node):
        substitutions = {
            "hx": {"[0.02, 0.027, 0.034, 0.041, 0.049]": '_rsi["SIZE_LADDER"]["hx"]'},
            "hy": {"[0.025, 0.034, 0.043, 0.053, 0.063]": '_rsi["SIZE_LADDER"]["hy"]'},
            "body_r": {"[0.016, 0.022, 0.027, 0.033, 0.039][min(o.rank, 4)]":
                       "GRASP_WIDTH[min(o.rank, 4)] / 2"},
            "look": {"safe_segment(p, cam)": "stock_wrist_segment(robo, safe_segment, p, cam, exp)"},
            "grasp_geom": {"[0.028, 0.039, 0.05, 0.061, 0.072]": "GRASP_WIDTH",
                           "(0.022, 0.038)": "(0.022, width + 0.01)",
                           "(0.035, 0.048)": "(0.035, width + 0.01)"},
        }.get(node.name)
        if substitutions is None:
            return node
        for child in ast.walk(node):
            for field, value in ast.iter_fields(child):
                replacement = substitutions.get(ast.unparse(value)) if isinstance(value, ast.expr) else None
                if replacement is not None:
                    setattr(child, field, ast.parse(replacement, mode="eval").body)
        return node


def overlay_source(task, source):
    """Strip metadata assignments/functions before the skill is ever compiled."""
    expected = REMOVED[task]
    parsed = ast.parse(source)
    removed = set()
    for node in parsed.body:
        if isinstance(node, ast.Assign):
            names = {target.id for target in node.targets if isinstance(target, ast.Name)}
            removed.update(names & expected)
    if removed != expected:
        raise ValueError(f"{task}: unrecognized upstream metadata assignments; missing {expected - removed}")
    body = []
    for node in parsed.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id in expected
                                                 for target in node.targets):
            continue
        if task == TASKS[2] and isinstance(node, ast.Try):
            body.extend(ast.parse(DOLL_BOOTSTRAP).body)
        if task == TASKS[2]:
            node = DollCalibrationRefs().visit(node)
        body.append(node)
    bootstrap = (
        "from XPolicyLab.policy.HarnessTree.rsi.rsi_tool import estimate_for_skill\n"
        f"_rsi = estimate_for_skill(robo, {task!r})\nTABLE_Z = _rsi['TABLE_Z']\n"
    )
    if task in TASKS[:2]:
        names = ["T_TOP", "T_POLY", "T_CENTROID_X"]
        if task == TASKS[0]:
            names += ["PAD_POLY", "PAD_CENTROID_X"]
        bootstrap += "".join(f"{name} = _rsi[{name!r}]\n" for name in names)
        bootstrap += "S_STEM = 0.075 * (max(T_POLY[:, 0]) - min(T_POLY[:, 0]))\nZ_GRIP = T_TOP + 0.002\n"
        if task == TASKS[1]:
            bootstrap += (
                "GRASP_OPEN = min(1.0, ((T_POLY[4, 1] - T_POLY[3, 1] if len(T_POLY) == 8 "
                "else max(T_POLY[:, 1]) - min(T_POLY[:, 1])) + 0.031) / 0.109)\n"
            )
    overlay = ast.unparse(ast.Module(body=ast.parse(bootstrap).body + body, type_ignores=[])) + "\n"
    compile(overlay, f"<rsi:{task}>", "exec")
    return overlay


def install(audit_dir):
    from XPolicyLab.policy.HarnessTree import episode_runner

    load_original = episode_runner.load_skill_source

    def load_skill_source(task):
        if task not in TASKS:
            raise ValueError(f"refusing non-overlay skill {task!r}")
        _, original = load_original(task)
        source = overlay_source(task, original)
        path = Path(audit_dir) / f"{task}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        print(f"[RSI] overlay {path}: stripped {json.dumps(sorted(REMOVED[task]))}", flush=True)
        return path, source

    episode_runner.load_skill_source = load_skill_source


def main():
    audit_dir = sys.argv.pop(1)
    install(audit_dir)
    import setup_policy_server

    setup_policy_server.main(setup_policy_server.parse_args_and_config())


if __name__ == "__main__":
    main()
