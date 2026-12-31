from __future__ import annotations

import hashlib
from pathlib import Path
import sys


SOURCE_SHA256 = "ef1f159717e750b0f6cedf906915e2ca784e6bf993947eeaae29c589b99f26c3"

REPLACEMENTS = (
    (
        "ROBOTWIN_ROOT = Path(__file__).resolve().parents[1]",
        'ROBOTWIN_ROOT = Path(os.environ["NOE_ROBOTWIN_ROOT"])',
    ),
    (
        'st_seed = 100000 * (1 + seed)\n    test_num = int(usr_args.get("test_num", 100))',
        'st_seed = int(os.environ["NOE_EVAL_SEED_START"])\n    test_num = int(usr_args.get("test_num", 100))',
    ),
    ("_, suc_num = eval_remote_policy(", "_, suc_num, completed = eval_remote_policy("),
    (
        "file.write(str(suc_num / test_num))",
        'file.write(str(suc_num / completed) if completed else "no valid episodes")',
    ),
    (
        'print(f"Final success rate: {suc_num}/{test_num} = {round(suc_num / test_num * 100, 1)}%")',
        'print(f"Final shard result: {suc_num}/{completed} valid episodes")',
    ),
    (
        ') -> tuple[int, int]:\n    print(f"\\033[34mTask Name:',
        ') -> tuple[int, int, int]:\n    print(f"\\033[34mTask Name:',
    ),
    (
        "    while succ_seed < test_num:\n",
        '    seed_stop = int(os.environ["NOE_EVAL_SEED_STOP"])\n    while succ_seed < test_num and now_seed < seed_stop:\n',
    ),
    (
        "    return now_seed, task_env.suc\n",
        "    return now_seed, task_env.suc, task_env.test_num\n",
    ),
)


def prepare(source: Path, destination: Path) -> None:
    original = source.read_bytes()
    if hashlib.sha256(original).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Unreviewed RoboTwin evaluation version: {source}")
    text = original.decode("utf-8")
    for before, after in REPLACEMENTS:
        if text.count(before) != 1:
            raise ValueError(
                f"Expected exactly one occurrence in RoboTwin evaluator: {before!r}"
            )
        text = text.replace(before, after)
    destination.write_text(text)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
