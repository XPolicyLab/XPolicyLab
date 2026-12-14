from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noe_robotwin.config import load_config, relocated_split_manifest, require_contract


def require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def require_dir(path: Path) -> None:
    if not path.is_dir():
        raise FileNotFoundError(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--check-assets", action="store_true")
    args = parser.parse_args()
    project = args.project.resolve()

    excluded = {
        "validation",
        "assets",
        "checkpoints",
        "data",
        "outputs",
        ".asset-downloads",
    }
    python_files = sorted(
        path
        for path in project.rglob("*.py")
        if not excluded.intersection(path.relative_to(project).parts)
    )
    modules = {}
    for path in python_files:
        parts = list(path.relative_to(project).with_suffix("").parts)
        if parts[0] == "vendor":
            parts.pop(0)
        if parts[-1] == "__init__":
            parts.pop()
        modules[".".join(parts)] = (
            path,
            ast.parse(path.read_text(), filename=str(path)),
        )
    for name, (path, tree) in modules.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                targets = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = ""
                if node.level:
                    prefix = (
                        ".".join(
                            package.split(".")[
                                : len(package.split(".")) - node.level + 1
                            ]
                        )
                        + "."
                    )
                targets = [(prefix + (node.module or "")).rstrip(".")]
            for target in targets:
                if (
                    target.startswith(("noe_wam.", "noe_robotwin."))
                    and target not in modules
                ):
                    raise ImportError(
                        f"{path}:{node.lineno}: missing local module {target}"
                    )
    if (project / "vendor/noe_wam/dataloader/lance_dataloader").exists():
        raise ValueError("Retired Lance data backend remains in the project")
    for name in (
        "README.md",
        "__init__.py",
        "install.sh",
        "eval.sh",
        "setup_eval_policy_server.sh",
        "setup_eval_env_client.sh",
        "deploy.yml",
        "deploy.py",
        "model.py",
        "process_data.sh",
        "train.sh",
    ):
        require_file(project / name)
    deploy = yaml.safe_load((project / "deploy.yml").read_text())
    if deploy.get("policy_name") != "Noe-0-Preview" or deploy.get("protocol") != "ws":
        raise ValueError("XPolicyLab deployment contract differs")

    config_path = project / "configs/spaceaug_global.yaml"
    config = load_config(config_path)
    require_contract(config)
    if config["policy_name"] != "Noe-0-Preview":
        raise ValueError("Unexpected policy_name")
    if any(key in config for key in ("trainer", "trackers", "versioning")):
        raise ValueError(
            "Unused upstream training sections remain in the canonical YAML"
        )

    dataset = config["datasets"]["vla_data"]
    roots = [Path(path) for path in dataset["dataset_dirs"]]
    if len(roots) != 50 or len({path.name for path in roots}) != 50:
        raise ValueError("Expected 50 unique RoboTwin dataset roots")
    if dataset.get("text_embedding_cache_dir") is not None:
        raise ValueError("Text embedding cache must remain disabled")
    if bool((dataset.get("visual_augmentation") or {}).get("enabled", False)):
        raise ValueError("PatchWAM must remain disabled")

    manifest = relocated_split_manifest(config)
    configured_roots = {str(path) for path in roots}
    manifest_roots = {
        row["root"]
        for split in ("train", "validation_split")
        for key in ("val_episodes", "roots")
        for row in manifest[split].get(key, [])
        if isinstance(row, dict) and "root" in row
    }
    if not manifest_roots or not manifest_roots.issubset(configured_roots):
        raise ValueError("Split manifest roots differ from canonical dataset roots")

    require_file(project / "noe_robotwin/dataset_stats.json")
    require_file(project / "noe_robotwin/episode_ids.json")
    parent = Path(config["runtime"]["parent_checkpoint"])

    if args.check_assets:
        require_file(parent / "READY")
        require_file(parent / "model.pt")
        require_dir(Path(config["runtime"]["video_assets"]))
        for root in roots:
            require_dir(root)
        actual_roots = {
            path.name
            for path in Path(dataset["dataroot_dir"]).iterdir()
            if path.is_dir()
        }
        if actual_roots != {path.name for path in roots}:
            raise ValueError("Physical dataset directory set differs from YAML")

    print(
        json.dumps(
            {
                "status": "PASS",
                "project": str(project),
                "python_files": len(python_files),
                "dataset_roots": len(roots),
                "parent_checkpoint": str(parent),
                "wan_assets": config["runtime"]["video_assets"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
