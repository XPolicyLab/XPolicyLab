"""Files written for one episode, all inside ``<result_dir>/<task>_s<seed>_l<layout>-<time>/``.

Written at the end: ``result.json`` (outcome, token and time costs, settings) and ``transcript.json`` (the message history, in
which each image is a file reference).  Written at the start: ``prompt.md``, holding the system prompt followed by the task
card.  Appended while the episode runs, one JSON object per line: ``events.jsonl`` for model requests, motions, nudges, window
trims and the like; ``cells.jsonl`` for every executed cell together with its output, error, duration, robot calls and step
numbers; ``states.jsonl`` for joint angles, link6 pose and gripper of both arms after each action.  Folders: ``cells/`` has each
cell's source as ``NNN.py``, ``pictures/`` every JPEG the model saw, ``frames/`` JPEG snapshots of the three cameras taken after
a cell that advanced the step count, and ``workspace/`` is the cells' working directory.
"""

from __future__ import annotations

import functools
import itertools
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..sight.drawing import as_jpeg


_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")  #: runs of characters a file name here does not use
_FOLDERS = ("cells", "pictures", "frames", "workspace")  #: made inside each episode's folder


def _file_name(text: Any) -> str:
    pieces = filter(None, _UNSAFE.split(str(text)))  # the runs of usable characters (and of "-")
    return "-".join(pieces).strip("-") or "x"


def _json_ready(value: Any) -> Any:
    """Plain data for JSON; what has no such form as its repr."""
    if isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    return value if value is None or isinstance(value, (str, int, float, bool)) else repr(value)


def _line(record: dict[str, Any], **layout) -> str:
    return json.dumps(_json_ready(record), ensure_ascii=False, **layout)


def _episode_name(info: dict[str, Any]) -> str:
    seed, layout = ("x" if info.get(key) is None else info[key] for key in ("eval_seed", "layout"))
    return f"{_file_name(info.get('task_name') or 'task')}_s{seed}_l{layout}"


def _free_folder(root: Path, name: str) -> Path:
    """``root/name``, or else the first of ``root/name-2``, ``-3``, ... that does not exist yet."""
    tries = itertools.chain([name], (f"{name}-{again}" for again in itertools.count(2)))
    return next(path for path in map(root.joinpath, tries) if not path.exists())


class Records:
    def __init__(self, root: Path, info: dict[str, Any], name: str | None = None):
        stamped = (_file_name(name) if name else _episode_name(info)) + time.strftime("-%Y%m%dT%H%M%S")
        root.mkdir(parents=True, exist_ok=True)
        self.dir = _free_folder(root, stamped)
        for sub in _FOLDERS:
            self.dir.joinpath(sub).mkdir(parents=True)
        self.workspace, self.began = self.dir / "workspace", time.time()
        self._lock, self._files = threading.Lock(), {}  #: _files: the open .jsonl files by name

    def _open(self, name: str):
        handle = self._files[name] = open(self.dir / name, "a", encoding="utf-8")
        return handle

    def _append(self, name: str, record: dict[str, Any]) -> None:
        line = _line(record)
        with self._lock:
            print(line, file=self._files.get(name) or self._open(name), flush=True)

    def _timed(self, name: str, head: dict[str, Any], rest: dict[str, Any]) -> None:
        """Appends ``head``, then ``t`` (seconds since the records began), then ``rest``."""
        line = dict(head, t=round(time.time() - self.began, 3))
        line.update(rest)
        self._append(name, line)

    #: one line of events.jsonl, ``t`` first
    def event(self, record: dict[str, Any]) -> None:
        self._timed("events.jsonl", {}, record)

    #: state(record): one line of states.jsonl
    state = functools.partialmethod(_append, "states.jsonl")

    def cell(self, number: int, code: str, record: dict[str, Any]) -> None:
        self.write_text(f"cells/{number:03d}.py", code)
        rest = {"code": code, **record}
        self._timed("cells.jsonl", dict(cell=number), rest)

    def picture(self, number: int, kind: str, data: bytes) -> str:
        """Saves a JPEG shown to the model under pictures/ and returns that relative path."""
        return self._put(f"pictures/{number:03d}_{_file_name(kind)}.jpg", data)

    def _put(self, name, data):
        self.dir.joinpath(name).write_bytes(data)
        return name

    def frames(self, label: str, images: dict[str, np.ndarray]) -> None:
        prefix = _file_name(label)
        for cam, data in ((cam, as_jpeg(image, 85)) for cam, image in images.items()):  # each written before the next is encoded
            self._put(f"frames/{prefix}_{cam}.jpg", data)

    def write_json(self, name: str, data: Any) -> None:
        self.write_text(name + ".tmp", _line(data, indent=1))
        os.replace(self.dir / (name + ".tmp"), self.dir / name)

    def write_text(self, name: str, text: str) -> None:
        write = self.dir.joinpath(name).write_text
        write(text, "utf-8")

    def close(self) -> None:
        with self._lock:
            for name in reversed([*self._files]):  # the latest opened first
                self._files.pop(name).close()
