"""The episode's own skill, which the model writes from one official demonstration before its first move.

For the tasks the setting ``demo_tasks`` lists, one video per task lies in ``demos/<bench>/<task>.mp4``: the head
camera's preview video of episode 0 in RoboDojo's official dataset (``demos/<bench>/manifest.json``; install.sh
downloads it, :func:`fetch`).  When the episode has started, :func:`pictures` turns it into a few sheets: the first and
the last picture, what differs between them, enlarged, and key frames in order.  One request without tool calls
(``prompts/demo.md``, the same for every task) shows them after the task card, and the text of the reply, the skill,
follows the task card for the rest of the episode, through compactions too (:meth:`Episode._watch_demo`).  The sheets
are in that request only: no later one carries them, nothing is kept for another episode, and the model gets no
trajectory, only pictures.

The idea - look at an official demonstration first, keep only one's own text of it - is Galbot-RUA's
(policy/Galbot_RUA, see NOTICE); the video reader, the choice of pictures and the prompt here are HexaShell's.

    python -m hexashell.runtime.demo fetch                # download the videos of the tasks deploy.yml lists
    python -m hexashell.runtime.demo stack_bowls OUT_DIR  # the sheets of a task's video, for looking at them
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .card import PROMPTS, ROOT

DEMOS = ROOT / "demos"
#: key frames per video, and how a sheet of them is laid out (columns, rows, width and height of one)
KEY_FRAMES = 45
GRID = (3, 3)
TILE = (426, 320)
#: the enlarged start/end pairs: how many at most, the side of one picture, and how many pairs share a sheet
PAIRS = 4
PAIR_SIDE = 480
PAIRS_PER_SHEET = 2
#: a pixel differs between start and end when a colour channel does by more than this (of 255, after blurring)
DIFFERENT = 30
#: requests for the skill at most: a reply without text is asked for once more
ATTEMPTS = 2

#: what goes in front of the skill in the conversation
HEADER = ("# Your skill for this episode\n\n"
          "You wrote it before the first move, from a demonstration video of this task in another scene; the video's "
          "pictures are not shown again. Where it differs from the task card, the task card counts. Take every "
          "position from this scene, and depart from the skill where this scene shows something else.\n\n")


@dataclass(frozen=True)
class Sheet:
    name: str
    caption: str
    image: np.ndarray  # RGB


# -- which video -------------------------------------------------------------------------------------------
def _manifest(bench: str) -> dict:
    return json.loads((DEMOS / bench / "manifest.json").read_text(encoding="utf-8"))


def tasks_of(bench: str, setting: str) -> list[str]:
    """The tasks a ``demo_tasks`` setting names: comma-separated, or ``all`` for every task in the manifest."""
    if (setting or "").strip().lower() == "all":
        return [name.removesuffix(".mp4") for name in _manifest(bench)["files"]]
    return [t.strip() for t in (setting or "").split(",") if t.strip()]


def video_for(bench: str, setting: str, task: str | None) -> Path | None:
    """The video of ``task`` when the setting ``demo_tasks`` lists it (a ``_random`` variant counts as its task)."""
    name = str(task or "").removesuffix("_random")
    return DEMOS / bench / f"{name}.mp4" if name and name in tasks_of(bench, setting) else None


def _problem(path: Path, entry: dict | None) -> str | None:
    if entry is None:
        return f"{path.stem!r} is not in {path.parent / 'manifest.json'}"
    if not path.exists():
        return f"{path} is missing"
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        return f"{path} is not the file manifest.json describes (sha256)"
    return None


def check(bench: str, setting: str) -> None:
    """Every listed task has its video, as the manifest has it: found out when the policy server starts, not in the
    middle of a batch."""
    tasks = tasks_of(bench, setting)
    files = _manifest(bench)["files"] if tasks else {}
    problems = [p for p in (_problem(DEMOS / bench / f"{t}.mp4", files.get(f"{t}.mp4")) for t in tasks) if p]
    if problems:
        raise ValueError(f"demo_tasks: {problems[0]}" + (f" (and {len(problems) - 1} more)" if problems[1:] else "")
                         + "; download the videos with `python -m hexashell.runtime.demo fetch` (install.sh does), or "
                           "turn the demonstrations off with HEXASHELL_DEMO_TASKS= (empty)")


def fetch(bench: str, setting: str) -> None:
    """Download the listed tasks' videos that are not there yet: from the official dataset, at the manifest's
    revision.  The dataset is public: no token is needed, and none is sent."""
    import httpx

    manifest = _manifest(bench)
    hub = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    for task in tasks_of(bench, setting):
        path = DEMOS / bench / f"{task}.mp4"
        entry = manifest["files"].get(path.name)
        if entry is not None and _problem(path, entry) is not None:
            url = f"{hub}/datasets/{manifest['dataset']}/resolve/{manifest['revision']}/{entry['source']}"
            try:
                answer = httpx.get(url, follow_redirects=True, timeout=60)
                answer.raise_for_status()
            except httpx.HTTPError as exc:
                raise SystemExit(f"[demo] {url}: {type(exc).__name__}: {exc}\n[demo] run this again (it goes on where "
                                 f"it stopped), set HF_ENDPOINT to a mirror, or save that file as {path}") from exc
            part = path.with_suffix(".part")
            part.write_bytes(answer.content)
            os.replace(part, path)
        problem = _problem(path, entry)
        if problem:
            raise SystemExit(f"[demo] {problem}")
        print(f"[demo] {path.relative_to(ROOT)}", flush=True)


# -- the pictures ------------------------------------------------------------------------------------------
def _frames(path: Path):
    """The video's pictures one by one (RGB): a whole video in memory would be a gigabyte."""
    video = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                return
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        video.release()


def _rate(path: Path) -> float:
    video = cv2.VideoCapture(str(path))
    try:
        return float(video.get(cv2.CAP_PROP_FPS)) or 25.0
    finally:
        video.release()


def key_frames(small: np.ndarray, count: int = KEY_FRAMES) -> list[int]:
    """The numbers of ``count`` pictures that show how the work went, the first and the last among them.

    ``small``: the video in small grey pictures (n, h, w).  The pictures are spread evenly over a clock that runs half
    on time and half on how much the picture changes, so that neither a quick stage nor a long still one is left out;
    each is then moved to the stillest picture near it (up to a third of the way to the next one on either side), where a
    hand grips, lets go or turns back."""
    n = len(small)
    if n <= count:
        return list(range(n))
    change = np.abs(np.diff(small.astype(np.int16), axis=0)).mean(axis=(1, 2))
    clock = np.r_[0.0, np.cumsum(change / max(change.sum(), 1e-9) + 1.0 / (n - 1))] / 2
    marks = np.interp(np.linspace(0.0, clock[-1], count), clock, np.arange(n))
    motion = np.r_[change[0], (change[1:] + change[:-1]) / 2, change[-1]]
    out = [0]
    for before, mark, after in zip(marks, marks[1:], marks[2:]):
        low = max(round(mark - (mark - before) / 3), out[-1] + 1)
        high = min(max(round(mark + (after - mark) / 3), low), n - 2)
        if low <= high:
            out.append(low + int(np.argmin(motion[low:high + 1])))
    return out + [n - 1]


def changed_places(first: np.ndarray, last: np.ndarray, count: int = PAIRS) -> list[tuple[int, int, int]]:
    """(x, y, side) of the squares in which the last picture differs from the first, the largest change first."""
    height, width = first.shape[:2]
    a, b = (cv2.GaussianBlur(image, (5, 5), 0).astype(np.int16) for image in (first, last))
    mask = (np.abs(a - b).max(axis=2) > DIFFERENT).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((13, 13), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out: list[tuple[int, int, int]] = []
    for x, y, w, h, area in sorted(stats[1:].tolist(), key=lambda s: -s[4]):
        if area < width * height / 2000 or len(out) == count:
            break
        side = min(max(int(1.3 * max(w, h)), height // 6), height)
        left = min(max(x + w // 2 - side // 2, 0), width - side)
        top = min(max(y + h // 2 - side // 2, 0), height - side)
        centre = (left + side / 2, top + side / 2)
        if not any(px <= centre[0] <= px + ps and py <= centre[1] <= py + ps for px, py, ps in out):
            out.append((left, top, side))
    return out


def _labelled(image: np.ndarray, size: tuple[int, int], label: str) -> np.ndarray:
    grows = size[0] > image.shape[1]
    out = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC if grows else cv2.INTER_AREA)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(out, (0, 0), (w + 10, h + 12), (0, 0, 0), -1)
    cv2.putText(out, label, (5, h + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def pictures(path: Path) -> list[Sheet]:
    """What the model is shown of the video."""
    small = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (160, 120), interpolation=cv2.INTER_AREA)
             for f in _frames(path)]
    if len(small) < 2:
        raise RuntimeError(f"cannot read the demonstration video {path}")
    numbers, rate = key_frames(np.stack(small)), _rate(path)
    wanted = set(numbers)
    kept = {i: f for i, f in enumerate(_frames(path)) if i in wanted}
    first, last = kept[0], kept[numbers[-1]]
    height, width = first.shape[:2]
    end = f"{numbers[-1] / rate:.1f} s"

    ends = np.hstack([_labelled(first, (width, height), "first, 0.0 s"),
                      _labelled(last, (width, height), f"last, {end}")])
    sheets = [Sheet("first_and_last", "the demonstration's first picture (left) and its last (right)", ends)]

    places = changed_places(first, last)
    for i in range(0, len(places), PAIRS_PER_SHEET):
        rows = [np.hstack([_labelled(image[y:y + s, x:x + s], (PAIR_SIDE, PAIR_SIDE), f"{'ABCDEFGH'[i + k]} {when}")
                           for image, when in ((first, "first"), (last, "last"))])
                for k, (x, y, s) in enumerate(places[i:i + PAIRS_PER_SHEET])]
        sheets.append(Sheet(f"changed_{i // PAIRS_PER_SHEET + 1}",
                            "the demonstration's first (left) and last picture (right) enlarged where they differ, one "
                            "place per row", np.vstack(rows)))

    columns, per_sheet = GRID[0], GRID[0] * GRID[1]
    for i in range(0, len(numbers), per_sheet):
        tiles = [_labelled(kept[n], TILE, f"#{i + k + 1}  {n / rate:.1f} s")
                 for k, n in enumerate(numbers[i:i + per_sheet])]
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
        shown = f"{i + 1} to {min(i + per_sheet, len(numbers))} of {len(numbers)}"
        sheets.append(Sheet(f"key_frames_{i // per_sheet + 1}",
                            f"the demonstration's key frames {shown}, row by row, with the time in the video",
                            np.vstack([np.hstack(tiles[r:r + columns]) for r in range(0, len(tiles), columns)])))
    return sheets


# -- the request -------------------------------------------------------------------------------------------
def prompt() -> str:
    return (PROMPTS / "demo.md").read_text(encoding="utf-8").strip()


def request(sheets: list[Sheet], urls: list[str]) -> dict:
    """The message that follows the task card in the one request that shows the video."""
    parts: list[dict] = [{"type": "text", "text": prompt()}]
    for sheet, url in zip(sheets, urls):
        parts += [{"type": "text", "text": f"[{sheet.caption}]"}, {"type": "image_url", "image_url": {"url": url}}]
    return {"role": "user", "content": parts}


def _main(args: list[str]) -> None:
    if args == ["fetch"]:
        import yaml

        from .episode import Settings

        cfg = yaml.safe_load((ROOT / "deploy.yml").read_text(encoding="utf-8"))
        return fetch("robodojo", Settings.from_config(cfg).demo_tasks)
    from ..vision.overlay import jpeg

    task, folder = args[0].removesuffix("_random"), Path(args[1])
    folder.mkdir(parents=True, exist_ok=True)
    for number, sheet in enumerate(pictures(DEMOS / "robodojo" / f"{task}.mp4"), 1):
        (folder / f"{number:02d}_{sheet.name}.jpg").write_bytes(jpeg(sheet.image))
        print(f"{number:02d}_{sheet.name}.jpg", sheet.image.shape[1::-1], sheet.caption)


if __name__ == "__main__":
    import sys

    _main(sys.argv[1:])
