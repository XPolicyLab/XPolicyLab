"""Inventory exact evaluation prompts from local RoboDojo sources and saved layouts.

Only the instruction methods are evaluated, with a small layout metadata facade;
the simulator and its task modules are never imported. All native layouts,
including spare layouts used after unstable resets, are included.
"""

import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path
import re
from types import SimpleNamespace

import torch

from .data import DEFAULT_PROMPT
from .inference_text_cache import DEFAULT_INSTRUCTION, FORMAT, file_sha256, write_json_atomic

OBJECT_TYPES = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")
PARSER_METHODS = {"get_label_cat_index", "get_label_by_prefix", "get_category_by_label"}


class Sources:
    def __init__(self):
        self.hashes = {}

    def read(self, path):
        path = Path(path).resolve()
        content = path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if str(path) in self.hashes and self.hashes[str(path)] != digest:
            raise ValueError(f"Source changed during inventory: {path}")
        self.hashes[str(path)] = digest
        return content.decode("utf-8")

    def json(self, path):
        return json.loads(self.read(path))


def instruction_method(path, sources):
    """Extract the actual instruction function, excluding simulator imports."""
    tree = ast.parse(sources.read(path), filename=str(path))
    methods = [node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name == "gen_instruction"]
    if len(methods) != 1:
        raise ValueError(f"Expected one gen_instruction method: {path}")
    method = methods[0]
    if method.decorator_list or method.args.defaults or method.args.kw_defaults:
        raise ValueError(f"Unsupported instruction method signature: {path}")
    for node in ast.walk(method):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError(f"Unsupported instruction dependency: {path}")
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            allowed = {"len", "str"} | {
                f"self.reward_manager.func_parser.{name}" for name in PARSER_METHODS
            }
            if name not in allowed:
                raise ValueError(f"Unsupported instruction call {name!r}: {path}")
    namespace = {"__builtins__": {"len": len, "str": str}}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["gen_instruction"]


class LayoutLabels:
    """Match LayoutManager's model_name/model_id and the three parser queries."""
    def __init__(self, layout):
        self.labels = {}
        for kind in OBJECT_TYPES:
            for category, instances in layout.get(kind, {}).items():
                for instance in instances:
                    label = instance.get("label")
                    if label is None:
                        continue
                    if not isinstance(label, str) or not label or label in self.labels:
                        raise ValueError(f"Invalid or duplicate layout label: {label!r}")
                    self.labels[label] = (kind, category, instance)

    def get_label_cat_index(self, labels):
        return [[self.labels[label][2]["category_idx"]] for label in labels]

    def get_label_by_prefix(self, prefix):
        return [[label for label, (kind, _, _) in self.labels.items()
                 if kind != "Dynamic" and label.startswith(prefix)]]

    def get_category_by_label(self, label, env_idx):
        return self.labels[label][1]


def layout_instructions(method, layout, assets, sources):
    parser = LayoutLabels(layout)
    holder = SimpleNamespace(reward_manager=SimpleNamespace(func_parser=parser))
    templates = method(holder, env_idx=0)
    if not isinstance(templates, list) or not templates:
        raise ValueError("Instruction method must return a nonempty list")
    instructions = []
    for template in templates:
        if not isinstance(template, str) or not template.strip():
            raise ValueError("Empty or non-string instruction template")
        labels = list(dict.fromkeys(re.findall(r"<([^<>]+)>", template)))
        choices = []
        for label in labels:
            kind, category, instance = parser.labels[label]
            if instance.get("type") == "cluttered":
                kind = "Clutter"
            path = (Path(assets) / "Object/RoboDojo" / kind / category
                    / f"{int(instance['category_idx']):05d}" / "description.json")
            description = sources.json(path).get("description", [])
            if isinstance(description, str):
                description = [description] if description else []
            if (not isinstance(description, list) or not description
                    or any(not isinstance(text, str) or not text.strip() for text in description)):
                raise ValueError(f"Missing usable descriptions for {label!r}: {path}")
            choices.append(description)
        for replacements in itertools.product(*choices):
            instruction = template
            for label, replacement in zip(labels, replacements):
                instruction = instruction.replace(f"<{label}>", replacement)
            if "<" in instruction or ">" in instruction:
                raise ValueError(f"Unresolved instruction placeholder: {instruction!r}")
            # Model._get_instruction strips scalar strings before templating.
            instructions.append(instruction.strip())
    return list(dict.fromkeys(instructions))


def collect_prompts(root, tasks_file, seeds, base_prompts, training_prompts=None):
    root = Path(root).resolve()
    sources = Sources()
    tasks = sources.read(tasks_file).split()
    if (not tasks or len(tasks) != len(set(tasks))
            or any(not re.fullmatch(r"[A-Za-z0-9_]+", task) for task in tasks)):
        raise ValueError("Task inventory must contain unique task names")
    if not seeds or len(seeds) != len(set(seeds)) or any(seed < 0 for seed in seeds):
        raise ValueError("Seeds must be distinct nonnegative integers")
    base = set(base_prompts)
    training = set(sources.json(training_prompts)) if training_prompts else None
    methods = {task: instruction_method(root / f"task/RoboDojo/tasks/{task}.py", sources)
               for task in tasks}
    # Pin the runtime rules against which this offline extraction was audited.
    for relative in ("env/description_manager/desc_manager.py", "utils/load_file.py",
                     "env/scene_manager/layout_manager.py", "env/reward_manager/func_parser.py",
                     "env/seed_manager/seed_manager.py"):
        sources.read(root / relative)
    for path in (Path(__file__), Path(__file__).with_name("data.py"),
                 Path(__file__).parent / "datasets/lerobot/video_event_dataset.py",
                 Path(__file__).parents[2] / "policy/XX_WAM_MEM/model.py"):
        sources.read(path)
    rows, per_seed, per_task = [], {}, {}
    all_prompts = set()
    for seed in seeds:
        directory = root / f"Assets/Eval_Layout/RoboDojo/arx_x5/{seed}"
        seed_prompts = set()
        seed_layouts = 0
        for task in tasks:
            pattern = re.compile(re.escape(task) + r"_(\d+)\.json")
            files = sorted((p for p in directory.iterdir() if pattern.fullmatch(p.name)),
                           key=lambda p: int(pattern.fullmatch(p.name)[1]))
            if not files:
                raise ValueError(f"No native layouts for task={task}, seed={seed}: {directory}")
            task_prompts = set()
            for layout_id, path in enumerate(files):
                try:
                    instructions = layout_instructions(methods[task], sources.json(path),
                                                       root / "Assets", sources)
                except (KeyError, ValueError, TypeError, FileNotFoundError) as exc:
                    raise ValueError(f"Cannot resolve instructions for {path}: {exc}") from exc
                prompts = [DEFAULT_PROMPT.format(task=text) for text in instructions]
                task_prompts.update(prompts)
                rows.append(dict(task=task, seed=seed, layout_id=layout_id,
                                 file_id=int(pattern.fullmatch(path.name)[1]),
                                 path=str(path.resolve()), instructions=instructions, prompts=prompts))
            entry = per_task.setdefault(task, dict(by_seed={}, prompts=set()))
            entry["by_seed"][str(seed)] = dict(layouts=len(files), unique=len(task_prompts),
                                              missing=len(task_prompts - base))
            entry["prompts"].update(task_prompts)
            seed_prompts.update(task_prompts)
            seed_layouts += len(files)
        per_seed[str(seed)] = dict(layouts=seed_layouts, unique=len(seed_prompts),
                                   existing=len(seed_prompts & base), missing=len(seed_prompts - base))
        all_prompts.update(seed_prompts)
    for entry in per_task.values():
        prompts = entry.pop("prompts")
        entry.update(unique=len(prompts), existing=len(prompts & base),
                     missing=len(prompts - base), missing_prompts=sorted(prompts - base))
        if training is not None:
            entry["missing_in_training"] = len((prompts - base) & training)
    missing = sorted(all_prompts - base)
    final = list(dict.fromkeys([*base_prompts, *sorted(all_prompts),
                               DEFAULT_PROMPT.format(task=DEFAULT_INSTRUCTION)]))
    summary = dict(tasks=len(tasks), seeds=seeds, layouts=len(rows),
                   evaluation_unique=len(all_prompts), evaluation_existing=len(all_prompts & base),
                   missing=len(missing), missing_tasks=sum(e["missing"] > 0 for e in per_task.values()),
                   retained_base=len(base), final=len(final))
    if training is not None:
        summary.update(missing_in_training=len(set(missing) & training),
                       missing_not_in_training=len(set(missing) - training))
    report = dict(format="xx_wam_mem-robodojo-prompt-coverage-v1", robodojo_root=str(root),
                  embodiment="arx_x5", tasks=tasks, seeds=seeds, prompt_template=DEFAULT_PROMPT,
                  summary=summary, per_seed=per_seed, per_task=per_task,
                  base_prompts=list(base_prompts), evaluation_prompts=sorted(all_prompts),
                  layouts=rows, inputs=sources.hashes)
    return final, missing, report


def validate_coverage(report, prompts, *, check_sources=True):
    if report.get("format") != "xx_wam_mem-robodojo-prompt-coverage-v1":
        raise ValueError("Unknown prompt coverage format")
    required = {prompt for row in report["layouts"] for prompt in row["prompts"]}
    if required != set(report["evaluation_prompts"]):
        raise ValueError("Layout prompt coverage does not match the evaluation inventory")
    expected = required | set(report["base_prompts"]) | {
        DEFAULT_PROMPT.format(task=DEFAULT_INSTRUCTION)
    }
    if expected != set(prompts) or len(prompts) != report["summary"]["final"]:
        raise ValueError("Cache prompts do not match the complete coverage inventory")
    pairs = {(row["task"], row["seed"]) for row in report["layouts"] if row["prompts"]}
    if pairs != set(itertools.product(report["tasks"], report["seeds"])):
        raise ValueError("Incomplete task/seed coverage")
    if check_sources:
        for path, digest in report["inputs"].items():
            if file_sha256(path) != digest:
                raise ValueError(f"Prompt source changed; rebuild the inventory: {path}")
        # Catch added layouts as well as changed/deleted files.
        root = Path(report["robodojo_root"]) / "Assets/Eval_Layout/RoboDojo/arx_x5"
        for task, seed in pairs:
            pattern = re.compile(re.escape(task) + r"_\d+\.json")
            current = {str(p.resolve()) for p in (root / str(seed)).iterdir()
                       if pattern.fullmatch(p.name)}
            recorded = {r["path"] for r in report["layouts"]
                        if r["task"] == task and r["seed"] == seed}
            if current != recorded:
                raise ValueError(f"Layout inventory changed for task={task}, seed={seed}")
    return dict(layouts=len(report["layouts"]), task_seed_pairs=len(pairs),
                evaluation_prompts=len(required), cache_misses=len(required - set(prompts)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, default=Path("configs/robodojo/tasks54.txt"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--base-cache", type=Path, required=True)
    parser.add_argument("--training-prompts", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    payload = torch.load(args.base_cache, map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT or not isinstance(payload.get("entries"), dict):
        raise ValueError("Expected a v1 inference base cache")
    base = list(payload["entries"])
    if not base or any(not isinstance(p, str) or not p.strip() for p in base):
        raise ValueError("Invalid base-cache prompt inventory")
    prompts, missing, report = collect_prompts(args.robodojo_root, args.tasks, args.seeds,
                                               base, args.training_prompts)
    digest = file_sha256(args.base_cache)
    report["base_cache"] = dict(path=str(args.base_cache.resolve()), sha256=digest,
                                environment=payload.get("environment"))
    report["inputs"][str(args.base_cache.resolve())] = digest
    validate_coverage(report, prompts)
    for name, content in (("prompts.json", prompts), ("missing_prompts.json", missing),
                          ("coverage.json", report)):
        write_json_atomic(args.output_dir / name, content)
    print(json.dumps(dict(summary=report["summary"], per_seed=report["per_seed"],
                          missing_tasks={t: e for t, e in report["per_task"].items() if e["missing"]}),
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
