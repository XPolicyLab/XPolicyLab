"""The episode's own skill, which the model writes from one official demonstration before its first move.

The setting ``demonstration`` turns this on or off for every task alike.  One video per task lies in
``demos/<bench>/<task>.mp4``: the head camera's preview video of episode 0 in RoboDojo's official dataset
(``demos/<bench>/manifest.json``; install.sh downloads them, :func:`fetch`).  When the episode has started,
:func:`pictures` turns it into a few sheets: the first and the last picture, what differs between them, enlarged, and
key frames in order.  One request without tool calls
(``prompts/demo.md``, the same for every task) shows them after the task card, and the text of the reply, the skill,
follows the task card for the rest of the episode, through compactions too (:meth:`Episode._watch_demo`).  The sheets
are in that request only: no later one carries them, nothing is kept for another episode, and the model gets no
trajectory, only pictures.

The idea - look at an official demonstration first, keep only one's own text of it - is Galbot-RUA's
(policy/Galbot_RUA, see NOTICE); the video reader, the choice of pictures and the prompt here are HexaShell's.

    python -m hexashell.runtime.demo fetch                # download the videos
    python -m hexashell.runtime.demo stack_bowls OUT_DIR  # the sheets of a task's video, for looking at them
"""

from __future__ import annotations

import hashlib
import json
import re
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
#: a place that changed is also shown through the video: at most this many of its states at rest, 3 to a row, when it is
#: smaller than this share of the picture's height (a larger one is no larger in them than in the key frames)
STATES = 6
STATES_BELOW = 0.6
#: and each wrist camera at the moments its hand stood still, at most this many
STILL_VIEWS = 9
#: side of the small grey squares and pictures in which rest is looked for; the mean change of grey (of 255) from one picture
#: to the next below which a place is at rest, and how long; the difference that makes a new state (of the tenth of
#: its pixels that differ most)
REST_SIDE = 48
REST_CHANGE = 2.0
REST_PICTURES = 4
NEW_STATE = 27.0
#: a pixel differs between start and end when a colour channel does by more than this (of 255, after blurring)
DIFFERENT = 30
#: the time in the video is also given in steps of the robot, of this many seconds each
STEP_S = 0.04
#: requests for the skill at most: a reply without text is asked for once more
ATTEMPTS = 2

#: what goes in front of the skill in the conversation
HEADER = ("# Your skill for this episode\n\n"
          "You wrote it before the first move, from a demonstration video of this task in another scene; the video's "
          "pictures are not shown again. Where it differs from the task card, the task card counts. Take every "
          "position from this scene. Where this scene asks for it, do a stage in another way, but keep the end state: "
          "before you grasp, carry or hand over otherwise than written here, or leave a stage out, work out which side "
          "will be up and which way it will face at the end, and compare that with the end state. The video took "
          "{steps} steps; the results of your motions say how many you have used. When you fall behind your timetable, "
          "leave out what does not bring the task forward.\n\n")


@dataclass(frozen=True)
class Sheet:
    name: str
    caption: str
    image: np.ndarray  # RGB


# -- which video -------------------------------------------------------------------------------------------
def _manifest(bench: str) -> dict:
    return json.loads((DEMOS / bench / "manifest.json").read_text(encoding="utf-8"))


def video_for(bench: str, task: str | None) -> Path | None:
    """The video of ``task`` (a ``_random`` variant shares its task's); None for a task the manifest does not have."""
    name = f"{str(task or '').removesuffix('_random')}.mp4"
    return DEMOS / bench / name if name in _manifest(bench)["files"] else None


def _problem(path: Path, entry: dict) -> str | None:
    if not path.exists():
        return f"{path} is missing"
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
        return f"{path} is not the file manifest.json describes (sha256)"
    return None


def check(bench: str) -> None:
    """Every video of the manifest is there and as it says: found out when the policy server starts, not in the middle
    of a batch."""
    problems = [p for name, entry in _manifest(bench)["files"].items() if (p := _problem(DEMOS / bench / name, entry))]
    if problems:
        raise ValueError(f"demonstration: {problems[0]}" + (f" (and {len(problems) - 1} more)" if problems[1:] else "")
                         + "; download the videos with `python -m hexashell.runtime.demo fetch` (install.sh does), or "
                           "turn the demonstrations off with HEXASHELL_DEMONSTRATION=0")


def fetch(bench: str) -> None:
    """Download the manifest's videos that are not there yet: from the official dataset, at the manifest's revision.
    The dataset is public: no token is needed, and none is sent."""
    import httpx

    manifest = _manifest(bench)
    hub = (os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    for name, entry in manifest["files"].items():
        path = DEMOS / bench / name
        if _problem(path, entry) is not None:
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


def steps_in(path: Path) -> int:
    """How many steps of the robot the video lasts."""
    video = cv2.VideoCapture(str(path))
    try:
        return max(1, round((video.get(cv2.CAP_PROP_FRAME_COUNT) - 1) / _rate(path) / STEP_S))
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


def compared(first: np.ndarray, last: np.ndarray, whose: str, count: int = PAIRS) -> list[Sheet]:
    """What differs between two pictures of the head camera, enlarged: a sheet per PAIRS_PER_SHEET places, one place per
    row, ``first`` on the left.  ``whose``: the scene they show, for the caption."""
    sheets, places = [], changed_places(first, last, count)
    for i in range(0, len(places), PAIRS_PER_SHEET):
        rows = [np.hstack([_labelled(image[y:y + s, x:x + s], (PAIR_SIDE, PAIR_SIDE), f"{'ABCDEFGH'[i + k]} {which}")
                           for image, which in ((first, "first"), (last, "last"))])
                for k, (x, y, s) in enumerate(places[i:i + PAIRS_PER_SHEET])]
        sheets.append(Sheet(f"changed_{i // PAIRS_PER_SHEET + 1}",
                            f"{whose} first (left) and last picture (right) enlarged where they differ, one place per row",
                            np.vstack(rows)))
    return sheets


def _difference(a: np.ndarray, b: np.ndarray) -> float:
    """How much two small grey pictures differ, by the tenth of their pixels that differ most."""
    off = np.abs(cv2.GaussianBlur(a, (3, 3), 0).astype(np.float32) - cv2.GaussianBlur(b, (3, 3), 0).astype(np.float32))
    return float(np.sort(off, axis=None)[-max(off.size // 10, 1):].mean())


def _thinned(numbers: list[int], small: np.ndarray, count: int, ends: int) -> list[int]:
    """``numbers`` without those that differ least from the one before them, until ``count`` are left; ``ends`` 1: the first
    and the last stay."""
    out = list(numbers)
    while len(out) > count:
        del out[min(range(1, len(out) - ends), key=lambda k: _difference(small[out[k - 1]], small[out[k]]))]
    return out


def states(small: np.ndarray, count: int = STATES) -> list[int]:
    """The numbers of up to ``count`` pictures of one place (small and grey: n, h, w) that show its states at rest, one after
    the other, the first and the last picture among them: what a later stage covers or takes away is in one of them."""
    n = len(small)
    change = np.r_[0.0, np.abs(np.diff(small.astype(np.int16), axis=0)).mean(axis=(1, 2))]
    out, begin = [0], 0
    for i in range(1, n + 1):
        if i < n and change[i] < REST_CHANGE:
            continue
        if i - begin >= REST_PICTURES and _difference(small[out[-1]], small[i - 1]) > NEW_STATE:
            out.append(i - 1)
        begin = i
    if out[-1] != n - 1:
        if len(out) > 1 and _difference(small[out[-1]], small[n - 1]) <= NEW_STATE:
            out.pop()
        out.append(n - 1)
    return _thinned(out, small, count, ends=1)


def still_moments(small: np.ndarray, count: int = STILL_VIEWS) -> list[int]:
    """The numbers of up to ``count`` pictures of a wrist camera (small and grey: n, h, w) at which its hand stood still - it
    looks, grips, hands over or lets go -, those at its start pose left out."""
    n = len(small)
    change = np.r_[0.0, np.abs(np.diff(small.astype(np.int16), axis=0)).mean(axis=(1, 2))]
    motion = np.convolve(np.pad(change, 1, mode="edge"), np.ones(3) / 3, "valid")
    away = [k for k in range(n) if _difference(small[0], small[k]) > NEW_STATE]
    out: list[int] = []
    for k in sorted(away, key=lambda k: motion[k])[:max(int(0.6 * len(away)), 1)]:
        # a rest of its own: apart from those found, with a quicker stretch between them
        if all(abs(k - o) >= 2 * REST_PICTURES
               and motion[min(k, o):max(k, o) + 1].max() > 2.5 * max(motion[k], motion[o], 0.4) for o in out):
            out.append(k)
    return _thinned(sorted(out), small, count, ends=0)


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


def _small(image: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), size, interpolation=cv2.INTER_AREA)


def _grid(tiles: list[np.ndarray], columns: int = 3) -> np.ndarray:
    tiles = tiles + [np.zeros_like(tiles[0])] * (-len(tiles) % columns)
    return np.vstack([np.hstack(tiles[r:r + columns]) for r in range(0, len(tiles), columns)])


def histories(path: Path, places: list[tuple[int, int, int]], when) -> list[Sheet]:
    """Per changed place its states at rest through the video, enlarged.  ``when``: a picture's number as a label."""
    places = [(k, place) for k, place in enumerate(places)]
    small: dict[int, list[np.ndarray]] = {k: [] for k, _ in places}
    height = 0
    for image in _frames(path):
        height = image.shape[0]
        for k, (x, y, s) in places:
            small[k].append(_small(image[y:y + s, x:x + s], (REST_SIDE, REST_SIDE)))
    places = [(k, place) for k, place in places if place[2] < STATES_BELOW * height]
    chosen = {k: states(np.stack(small[k])) for k, _ in places}
    wanted = {n for numbers in chosen.values() for n in numbers}
    kept = {n: image for n, image in enumerate(_frames(path)) if n in wanted}
    return [Sheet(f"place_{'ABCDEFGH'[k]}", f"the demonstration's place {'ABCDEFGH'[k]} through the video, enlarged: its states at "
                  "rest one after the other, also those that a later stage covers",
                  _grid([_labelled(kept[n][y:y + s, x:x + s], (TILE[0], TILE[0]), f"{'ABCDEFGH'[k]}{i + 1}  {when(n)}")
                         for i, n in enumerate(chosen[k])]))
            for k, (x, y, s) in places]


def wrist_views(path: Path, when) -> list[Sheet]:
    """Each wrist camera at the moments its hand stood still, from the videos beside the head camera's (those there are)."""
    sheets = []
    for arm in ("left", "right"):
        video = path.with_name(f"{path.stem}.{arm}_wrist.mp4")
        if not video.is_file():
            continue
        small = [_small(image, (4 * REST_SIDE // 3, REST_SIDE)) for image in _frames(video)]
        chosen = still_moments(np.stack(small)) if len(small) > 1 else []  # (one that cannot be read is left out)
        if chosen:
            kept = {n: image for n, image in enumerate(_frames(video)) if n in set(chosen)}
            sheets.append(Sheet(f"{arm}_wrist", f"the demonstration's {arm} wrist camera at moments its hand stood still: where the pads "
                                "sit on a thing, and how it lies in the hand",
                                _grid([_labelled(kept[n], TILE, f"{arm} wrist  {when(n)}") for n in chosen])))
    return sheets


def pictures(path: Path) -> list[Sheet]:
    """What the model is shown of the video."""
    small = [_small(image, (160, 120)) for image in _frames(path)]
    if len(small) < 2:
        raise RuntimeError(f"cannot read the demonstration video {path}")
    numbers, rate = key_frames(np.stack(small)), _rate(path)
    wanted = set(numbers)
    kept = {i: f for i, f in enumerate(_frames(path)) if i in wanted}
    first, last = kept[0], kept[numbers[-1]]
    height, width = first.shape[:2]
    when = lambda n: f"{n / rate:.1f} s  step {n / rate / STEP_S:.0f}"  # noqa: E731

    ends = np.hstack([_labelled(first, (width, height), f"first  {when(0)}"),
                      _labelled(last, (width, height), f"last  {when(numbers[-1])}")])
    sheets = [Sheet("first_and_last", "the demonstration's first picture (left) and its last (right)", ends),
              *compared(first, last, "the demonstration's"), *histories(path, changed_places(first, last), when),
              *wrist_views(path, when)]

    columns, per_sheet = GRID[0], GRID[0] * GRID[1]
    for i in range(0, len(numbers), per_sheet):
        tiles = [_labelled(kept[n], TILE, f"#{i + k + 1}  {when(n)}")
                 for k, n in enumerate(numbers[i:i + per_sheet])]
        shown = f"{i + 1} to {min(i + per_sheet, len(numbers))} of {len(numbers)}"
        sheets.append(Sheet(f"key_frames_{i // per_sheet + 1}",
                            f"the demonstration's key frames {shown}, row by row, with the time in the video and in steps",
                            _grid(tiles, columns)))
    return sheets


# -- once more at the end ------------------------------------------------------------------------------------
def last_check(start: np.ndarray | None, now: np.ndarray | None, demonstration: list[tuple[str, bytes]]) -> tuple[str, list[Sheet]]:
    """What the model is told and shown when it first calls finish("done"): the text, and the head camera's pictures at the
    ``start`` and ``now``.  ``demonstration``: the sheets of the video's end that follow them, if any."""
    text = (PROMPTS / "finish.md").read_text(encoding="utf-8").strip()
    text = re.sub(r"\{demo:([^}]*)\}", r"\1" if demonstration else "", text)
    if start is None or now is None:
        return text, []
    height, width = now.shape[:2]
    both = np.hstack([_labelled(start, (width, height), "at the start"), _labelled(now, (width, height), "now")])
    return text, [Sheet("start_and_now", "this scene at the start (left) and now (right)", both), *compared(start, now, "this scene's")]


def end_state(skill: str) -> str:
    """The skill's part on the end state, as one paragraph ("" when it has none under that heading)."""
    part = re.search(r"^#+[^\n]*end state[^\n]*\n(.*?)(?=^#+ |\Z)", skill, re.IGNORECASE | re.MULTILINE | re.DOTALL)
    return " ".join(part[1].split()) if part else ""


# -- the request -------------------------------------------------------------------------------------------
def prompt(steps: int) -> str:
    """``steps``: how many the video lasts."""
    return (PROMPTS / "demo.md").read_text(encoding="utf-8").strip().replace("{steps}", str(steps))


def request(sheets: list[Sheet], urls: list[str], steps: int) -> dict:
    """The message that follows the task card in the one request that shows the video."""
    parts: list[dict] = [{"type": "text", "text": prompt(steps)}]
    for sheet, url in zip(sheets, urls):
        parts += [{"type": "text", "text": f"[{sheet.caption}]"}, {"type": "image_url", "image_url": {"url": url}}]
    return {"role": "user", "content": parts}


def _main(args: list[str]) -> None:
    if args == ["fetch"]:
        return fetch("robodojo")
    from ..vision.overlay import jpeg

    task, folder = args[0].removesuffix("_random"), Path(args[1])
    folder.mkdir(parents=True, exist_ok=True)
    for number, sheet in enumerate(pictures(DEMOS / "robodojo" / f"{task}.mp4"), 1):
        (folder / f"{number:02d}_{sheet.name}.jpg").write_bytes(jpeg(sheet.image))
        print(f"{number:02d}_{sheet.name}.jpg", sheet.image.shape[1::-1], sheet.caption)


if __name__ == "__main__":
    import sys

    _main(sys.argv[1:])
