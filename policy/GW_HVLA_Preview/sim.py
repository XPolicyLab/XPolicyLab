"""Run the official serial driver with a private copy of its depth-enabled config."""

import os
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory

import yaml

sys.path.insert(0, str(Path(os.environ["ROBOTWIN2_SRC"]) / "scripts"))
import eval_policy_xpolicylab as driver


def main():
    # Follow RoboTwin's eval_policy.sh one-argument-per-line convention.
    if os.environ.get("ROBOTWIN_EVAL_ARGS_FILE"):
        sys.argv.extend(Path(os.environ["ROBOTWIN_EVAL_ARGS_FILE"]).read_text().splitlines())
    args = driver.parse_args()
    name = args["task_config"]
    if name not in ("demo_clean", "demo_randomized") or args["eval_batch"]:
        raise ValueError("Use serial demo_clean or demo_randomized")
    with TemporaryDirectory() as temp:
        config_root = Path(temp) / "task_config"
        shutil.copytree(driver.TASK_CONFIG_ROOT, config_root)
        target = config_root / (name + ".yml")
        cfg = yaml.safe_load(target.read_text())
        cfg["data_type"]["depth"] = True
        cfg["eval_video_log"] = False
        target.write_text(yaml.safe_dump(cfg, sort_keys=False))
        driver.TASK_CONFIG_ROOT = config_root
        args.update(expert_check=True, frequency=30)
        random.seed(0)
        print(f"[CLIENT] {name} depth=true eval_video_log=false expert_check=true frequency=30")
        driver.main(args)


if __name__ == "__main__":
    main()
