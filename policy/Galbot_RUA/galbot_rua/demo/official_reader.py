"""Read official RoboDojo demonstrations after episode start for Turn 0 only.

Only files below the dataset's data/ tree are used. Video and end-effector
states provide visual examples and qualitative cues, never executable actions.
No demonstration cache or episode state is shared between requests.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import re
from typing import Any, Sequence

import numpy as np

from .storyboard import (
    DemoStage,
    build_contact_pair_zoom_b64,
    build_montage_grids_b64,
    build_per_object_end_zooms_b64,
    build_start_end_diff_b64,
    build_wrist_strip_b64,
    detect_event_anchors_from_eef,
    detect_final_stage_occlusion,
    extract_macro_cycles_from_eef,
    select_visual_change_indices,
    synthesize_cross_demo_summary,
)


OFFICIAL_DATASET_ID = "RoboDojo-Benchmark/RoboDojo"
OFFICIAL_DATASET_COMMIT = "7289160159f9"
CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
_LEROBOT = "RoboDojo_ee_lerobot_v30_video"


def _inside(path: Path, root: Path) -> bool:
    return path.is_relative_to(root) and path.resolve() == path


def _task_rows(path: Path, root: Path) -> list[tuple[int | None, str]]:
    """Read official task labels without treating row number as a task ID."""
    if not _inside(path, root) or not path.is_file():
        return []
    try:
        import pyarrow.parquet as pq

        columns = pq.read_table(path).to_pydict()
        names = columns.get("task") or columns.get("__index_level_0__") or columns.get("description") or []
        ids = columns.get("task_index", [None] * len(names))
        return [
            (int(idx) if idx is not None else None, name.strip())
            for idx, name in zip(ids, names)
            if isinstance(name, str) and name.strip()
        ]
    except (ImportError, OSError, TypeError, ValueError):
        return []


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[^\W_]+", text.casefold()))


def _terms(text: str) -> set[str]:
    return {
        word[:-1] if len(word) >= 4 and word.endswith("s") and not word.endswith("ss") else word
        for word in _tokens(text)
        if word
        not in {"a", "an", "the", "of", "and", "to", "on", "in", "into", "with", "by", "all", "each", "for"}
    }


def _match(query: str, labels: dict[str, list[str]]) -> str | None:
    """Prefer exact descriptions. Require distinctive overlap and reject ties."""
    phrase = _tokens(query)
    if not phrase:
        return None
    exact = [key for key, texts in labels.items() if any(_tokens(t) == phrase for t in texts)]
    if exact:
        return exact[0] if len(exact) == 1 else None

    query_terms = _terms(query)
    docs = {key: [_terms(t) for t in texts] for key, texts in labels.items()}
    counts = Counter(term for sets in docs.values() for term in set().union(*sets))

    def weight(terms: set[str]) -> float:
        return math.fsum(1 + math.log((len(docs) + 1) / (counts[t] + 1)) for t in terms)

    scores = []
    for key, sets in docs.items():
        score = 0.0
        for terms in sets:
            common = query_terms & terms
            if len(common) < 2:
                continue
            hits = weight(common)
            coverage = hits / weight(terms)
            similarity = hits / weight(query_terms | terms)
            if coverage >= 0.75 and (terms <= query_terms or similarity >= 0.55):
                score = max(score, 0.65 * coverage + 0.35 * similarity)
        if score:
            scores.append((score, key))
    scores.sort(reverse=True)
    if not scores or (len(scores) > 1 and scores[0][0] - scores[1][0] < 0.08):
        return None
    return scores[0][1]


_STOPWORDS = frozenset(
    {
        "the", "and", "into", "from", "with", "for", "all", "each", "then", "onto", "of", "in",
        "to", "by", "as", "is", "are", "its", "that", "this", "on", "at", "an", "be", "using",
        "one", "two", "three", "four", "five", "both", "arm", "arms", "hand", "hands", "other",
        "when", "after", "before", "until", "back", "over", "out", "off", "together", "same",
        "left", "right", "front", "side", "sides", "pick", "place", "put", "use", "keep",
        "make", "ensure", "must", "should", "while", "their",
    }
)


def _norm_tokens(text: str) -> set[str]:
    out: set[str] = set()
    for word in re.findall(r"[a-z0-9]+", text.casefold()):
        if len(word) <= 2 or word in _STOPWORDS:
            continue
        out.add(word)
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            out.add(word[:-1])
        if len(word) > 4 and word.endswith("ed"):
            out.add(word[:-2])
            if len(word) > 5 and word[-3] == word[-4]:
                out.add(word[:-3])
        if len(word) > 5 and word.endswith("ing"):
            out.add(word[:-3])
    return out


def _align_dirs_to_lerobot_rows(
    sorted_dirs: Sequence[str], rows: Sequence[tuple[int, str]]
) -> dict[str, tuple[int, str]]:
    """Order-preserving DP alignment of sorted official task directories onto sorted LeRobot rows."""
    m, n = len(sorted_dirs), len(rows)
    if m == 0 or n < m:
        return {}
    dp = [[-1e9] * (n + 1) for _ in range(m + 1)]
    bt: list[list[tuple[int, int, bool] | None]] = [[None] * (n + 1) for _ in range(m + 1)]
    for j in range(n + 1):
        dp[0][j] = 0.0
    for i in range(1, m + 1):
        dt = _norm_tokens(sorted_dirs[i - 1].replace("_", " "))
        for j in range(i, n + 1):
            if dp[i][j - 1] > dp[i][j]:
                dp[i][j] = dp[i][j - 1]
                bt[i][j] = (i, j - 1, False)
            st = _norm_tokens(rows[j - 1][1])
            sim = len(dt & st) / float(max(1, len(dt)))
            if dp[i - 1][j - 1] + sim > dp[i][j]:
                dp[i][j] = dp[i - 1][j - 1] + sim
                bt[i][j] = (i - 1, j - 1, True)
    aligned: dict[str, tuple[int, str]] = {}
    i, j = m, n
    while i > 0 and bt[i][j] is not None:
        pi, pj, matched = bt[i][j]
        if matched:
            aligned[sorted_dirs[i - 1]] = rows[j - 1]
        i, j = pi, pj
    return aligned


def _match_idf2(
    instruction: str,
    dir_names: Sequence[str],
    desc_by_dir: dict[str, str],
) -> str | None:
    """Match a live detailed_instruction against official descriptions + directory names via IDF^2 recall."""
    q_low = instruction.strip().casefold()
    if not q_low:
        return None
    for dname in dir_names:
        desc = (desc_by_dir.get(dname) or "").strip().casefold()
        if desc and (desc == q_low or desc in q_low):
            return dname
    qt = _norm_tokens(instruction)
    if not qt:
        return None
    dir_toks = {d: _norm_tokens(d.replace("_", " ")) for d in dir_names}
    desc_toks = {d: _norm_tokens(desc_by_dir.get(d, "")) for d in dir_names}
    comb_toks = {d: (dir_toks[d] | desc_toks[d]) for d in dir_names}
    df = Counter(w for toks in comb_toks.values() for w in toks)
    idf = {w: math.log((len(comb_toks) + 1.0) / (c + 0.5)) + 0.5 for w, c in df.items()}
    scored: list[tuple[float, str]] = []
    for d in dir_names:
        st, dt = desc_toks[d], dir_toks[d]
        if st:
            sc_s = sum(idf[w] ** 2 for w in (qt & st)) / max(1e-9, sum(idf[w] ** 2 for w in st))
            sc_d = sum(idf[w] ** 2 for w in (qt & dt)) / max(1e-9, sum(idf[w] ** 2 for w in dt)) if dt else 0.0
            sc = 0.75 * sc_s + 0.25 * sc_d
        else:
            sc = sum(idf[w] ** 2 for w in (qt & dt)) / max(1e-9, sum(idf[w] ** 2 for w in dt)) if dt else 0.0
        scored.append((sc, d))
    scored.sort(reverse=True)
    if not scored or scored[0][0] < 0.25:
        return None
    if len(scored) > 1 and (scored[0][0] - scored[1][0]) < 0.04:
        return None
    return scored[0][1]


def _resolve_task(
    demo_root: Path, instruction: str, task_name: str | None = None
) -> tuple[str | None, int | None]:
    """Bind directory and optional LeRobot task ID by official metadata, independent of row order."""
    data = demo_root.resolve() / "data"
    videos = data / "RoboDojo"
    if not _inside(videos, data) or not videos.is_dir():
        return None, None
    sorted_dirs: list[str] = []
    labels: dict[str, list[str]] = {}
    has_per_task_meta = False
    for directory in sorted(videos.iterdir()):
        if not _inside(directory, videos) or not directory.is_dir():
            continue
        sorted_dirs.append(directory.name)
        rows = _task_rows(directory / "arx_x5/meta/tasks.parquet", data)
        if rows:
            has_per_task_meta = True
        labels[directory.name] = [directory.name, *(name for _, name in rows)]
    if not sorted_dirs:
        return None, None

    # Link global LeRobot meta/tasks.parquet descriptions to official task directories.
    # Use direct content matching when per-task metadata exists; fall back to order-preserving
    # DP alignment when the official dataset only ships the global LeRobot meta/tasks.parquet.
    global_rows = [
        (idx, text)
        for idx, text in _task_rows(data / _LEROBOT / "meta/tasks.parquet", data)
        if idx is not None
    ]
    linked: dict[str, dict[str, list[str]]] = {}
    for idx, text in global_rows:
        name = _match(text, labels)
        if name:
            linked.setdefault(name, {}).setdefault(str(idx), []).append(text)
    if not has_per_task_meta and len(linked) < len(sorted_dirs) and len(global_rows) >= len(sorted_dirs):
        dp_aligned = _align_dirs_to_lerobot_rows(sorted_dirs, sorted(global_rows, key=lambda r: r[0]))
        for dname, (idx, text) in dp_aligned.items():
            if dname not in linked:
                linked.setdefault(dname, {}).setdefault(str(idx), []).append(text)

    desc_by_dir: dict[str, str] = {}
    for dname in sorted_dirs:
        parts = [s for s in labels[dname][1:] if s]
        for texts in linked.get(dname, {}).values():
            parts.extend(texts)
        desc_by_dir[dname] = " ".join(parts)

    if task_name:
        selected = task_name if task_name in labels else task_name.removesuffix("_random")
        if selected not in labels:
            return None, None
    else:
        for key, table in linked.items():
            labels[key].extend(s for texts in table.values() for s in texts)
        selected = _match(instruction, labels)
        if selected is None:
            selected = _match_idf2(instruction, sorted_dirs, desc_by_dir)
    if selected is None:
        return None, None
    candidates = linked.get(selected, {})
    best = next(iter(candidates)) if len(candidates) == 1 else _match(instruction, candidates)
    return selected, int(best) if best is not None else None


def resolve_task_name_from_instruction(demo_root: Path, instruction: str) -> str | None:
    return _resolve_task(demo_root, instruction)[0]


def _load_eef_by_demo_id(demo_root: Path, task_index: int | None, ids: Sequence[int]) -> dict[int, np.ndarray]:
    """Keep preview IDs attached through reordering and missing data."""
    if task_index is None or not ids:
        return {}
    data = demo_root / "data"
    directory = data / _LEROBOT / "data"
    if not _inside(directory, data) or not directory.is_dir():
        return {}
    try:
        import pyarrow.parquet as pq

        # Merged files use global episode indices. Find the block offset from
        # the preceding task. Never compact gaps in the available episode IDs.
        task_ids: set[int] = set()
        others: set[int] = set()
        selected_shards = []
        for shard in sorted(directory.rglob("*.parquet")):
            if not _inside(shard, directory):
                continue
            table = pq.read_table(shard, columns=["task_index", "episode_index"])
            tasks, episodes = table["task_index"].to_numpy(), table["episode_index"].to_numpy()
            mask = tasks == task_index
            if mask.any():
                task_ids.update(int(i) for i in np.unique(episodes[mask]))
                selected_shards.append(shard)
            others.update(int(i) for i in np.unique(episodes[~mask]))
        if not task_ids:
            return {}
        first = min(task_ids)
        if task_ids & others:
            return {}
        offset = first if first - 1 in others else 0
        if offset and any(first < i < max(task_ids) for i in others):
            return {}
        wanted = {offset + i: i for i in ids if offset + i in task_ids}
        if not wanted:
            return {}

        streams: dict[int, list[tuple[int, Any]]] = {}
        for shard in selected_shards:
            columns = ["episode_index", "observation.state"]
            if "frame_index" in pq.read_schema(shard).names:
                columns.append("frame_index")
            rows = pq.read_table(
                shard,
                columns=columns,
                filters=[("task_index", "=", task_index), ("episode_index", "in", list(wanted))],
            ).to_pydict()
            for i, ep in enumerate(rows["episode_index"]):
                pairs = streams.setdefault(wanted[ep], [])
                frame = int(rows["frame_index"][i]) if "frame_index" in rows else len(pairs)
                pairs.append((frame, rows["observation.state"][i]))
        result = {}
        for demo_id, pairs in streams.items():
            pairs.sort(key=lambda pair: pair[0])
            if len(pairs) < 4 or any(frame != i for i, (frame, _) in enumerate(pairs)):
                continue
            try:
                states = np.asarray([state for _, state in pairs], dtype=float)
            except (ValueError, TypeError):
                continue
            if states.shape == (len(pairs), 16) and np.isfinite(states).all():
                result[demo_id] = states
        return result
    except (ImportError, OSError, ValueError, TypeError, KeyError):
        # The RGB overview remains available without the optional state data.
        return {}


def _read_video_frames_at(
    mp4_path: Path, indices: Sequence[int], *, source_count: int | None = None
) -> list[np.ndarray]:
    """Keep labels aligned by returning a complete sequence or no sequence."""
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            return []
        frames = []
        for idx in indices:
            if source_count and source_count > 1 and source_count != total:
                idx = round(idx * (total - 1) / (source_count - 1))
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, int(idx))))
            ok, bgr = cap.read()
            if not ok or bgr is None:
                return []
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()


def _video_frame_count(mp4_path: Path) -> tuple[int, float]:
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    try:
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    finally:
        cap.release()


def select_closest_demo_index(
    live_head_rgb: np.ndarray,
    demo_start_frames: Sequence[np.ndarray | None],
) -> int:
    """Pick the official demo whose t=0 overhead workspace layout is visually closest to live t=0.

    Pure deterministic RGB grid L1 distance over the central tabletop workspace ROI after mean subtraction.
    """
    from PIL import Image

    def _embed(rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(rgb, dtype=np.uint8)
        h, w = arr.shape[:2]
        # Focus on tabletop workspace ROI (exclude static ceiling/floor margins)
        y0, y1 = int(0.18 * h), int(0.86 * h)
        x0, x1 = int(0.08 * w), int(0.92 * w)
        crop = arr[y0 : max(y0 + 1, y1), x0 : max(x0 + 1, x1)]
        small = np.asarray(Image.fromarray(crop).resize((32, 24), Image.BILINEAR), dtype=np.float32)
        # Zero-mean normalize per channel for mild lighting invariance
        small = small - np.mean(small, axis=(0, 1), keepdims=True)
        return small

    if not demo_start_frames:
        return 0
    try:
        live_vec = _embed(live_head_rgb)
    except (TypeError, ValueError):
        return 0
    best_idx = 0
    best_dist = float("inf")
    for idx, df in enumerate(demo_start_frames):
        if df is None:
            continue
        try:
            d_vec = _embed(df)
            dist = float(np.mean(np.abs(live_vec - d_vec)))
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        except (TypeError, ValueError):
            continue
    return best_idx


class OfficialDemoSession:
    """Episode-local, test-time-only handle to official RoboDojo demonstrations."""

    def __init__(
        self,
        demo_root: Path,
        task_name: str | None = None,
        *,
        official_instruction: str | None = None,
        episode_started: bool,
        storyboard_frames: int = 27,
        grid_cols: int = 3,
        grid_rows: int = 3,
        tile_edge: int = 320,
        endpoint_edge: int = 640,
    ):
        if not episode_started:
            raise RuntimeError("Official demonstration reading is only permitted after episode start.")
        if task_name and ("/" in task_name or "\\" in task_name or ".." in task_name):
            raise ValueError("Invalid task identifier for official demonstration lookup.")
        self.demo_root = Path(demo_root).resolve()
        self.task_name, self.task_index = _resolve_task(self.demo_root, official_instruction or "", task_name)
        self.storyboard_frames = max(2, storyboard_frames)
        self.grid_cols = grid_cols
        self.grid_rows = grid_rows
        self.tile_edge = tile_edge
        self.endpoint_edge = endpoint_edge

        self.demo_episodes: list[dict[str, Path]] = []
        self.demo_episode_ids: list[int] = []
        self.stages: list[DemoStage] = []
        self.anchor_indices: list[int] = []
        self.total_frames = 0
        self.fps = 25.0
        if self.task_name:
            self._locate_demo_episodes(max_demos=5)
        self.videos = self.demo_episodes[0] if self.demo_episodes else {}

    def _locate_demo_episodes(self, *, max_demos: int) -> None:
        if not self.task_name:
            return
        task = self.demo_root / "data" / "RoboDojo" / self.task_name
        folder = task / "arx_x5" / "preview_video"
        if not _inside(folder, task) or not folder.is_dir():
            return
        for path in sorted(folder.glob("episode_*_cam_head.mp4")):
            m = re.fullmatch(r"episode_(\d{7})_cam_head\.mp4", path.name)
            if not m or not path.is_file() or not _inside(path, folder):
                continue
            videos = {}
            for cam in CAMERAS:
                video = folder / f"episode_{m[1]}_{cam}.mp4"
                if video.is_file() and _inside(video, folder):
                    videos[cam] = video
            self.demo_episodes.append(videos)
            self.demo_episode_ids.append(int(m[1]))
            if len(self.demo_episodes) >= max_demos:
                break

    @staticmethod
    def _unavailable(reason: str) -> dict[str, Any]:
        return {
            "status": "unavailable",
            "dataset": OFFICIAL_DATASET_ID,
            "reason": reason,
            "images_b64": [],
            "summary_text": "",
        }

    def build_initial_overview(self, *, live_head_rgb: np.ndarray | None = None) -> dict[str, Any]:
        """Choose a visually similar primary demonstration, then summarize only aligned evidence."""
        if not self.task_name:
            return self._unavailable("No unambiguous official task match")
        if not self.demo_episodes:
            return self._unavailable("No official preview video for the matched task")

        # Filter unreadable previews before ranking, keeping their actual IDs.
        endpoints = {}
        metadata = {}
        videos_by_id = dict(zip(self.demo_episode_ids, self.demo_episodes))
        for demo_id, videos in videos_by_id.items():
            path = videos["cam_head"]
            count, fps = _video_frame_count(path)
            if count < 2:
                continue
            pair = _read_video_frames_at(path, [0, count - 1])
            if len(pair) == 2:
                endpoints[demo_id] = pair
                metadata[demo_id] = (count, fps)
        if not endpoints:
            return self._unavailable("No readable official preview video")

        ids = list(endpoints)
        primary_selected_by_sim = (
            isinstance(live_head_rgb, np.ndarray)
            and live_head_rgb.ndim == 3
            and live_head_rgb.shape[2] == 3
            and live_head_rgb.size > 0
            and len(ids) > 1
        )
        if primary_selected_by_sim:
            best = select_closest_demo_index(live_head_rgb, [endpoints[i][0] for i in ids])
            ids.insert(0, ids.pop(best))
        self.demo_episode_ids = ids
        self.demo_episodes = [videos_by_id[i] for i in ids]
        self.videos = self.demo_episodes[0]
        primary_ep_id = ids[0]
        self.total_frames, self.fps = total, fps = metadata[primary_ep_id]
        head_mp4 = self.videos["cam_head"]

        streams = _load_eef_by_demo_id(self.demo_root, self.task_index, ids)
        eef = streams.get(primary_ep_id)
        analyses = {i: dict(extract_macro_cycles_from_eef(streams[i]), demo_id=i) for i in ids if i in streams}
        analysis = analyses.get(primary_ep_id, {})
        cross_demo_lines = synthesize_cross_demo_summary(list(analyses.values()), primary_demo_id=primary_ep_id)
        if eef is not None:
            anchors, stages = detect_event_anchors_from_eef(eef, target_frames=self.storyboard_frames)
            scale = (total - 1) / (len(eef) - 1)
            self.anchor_indices = sorted({round(i * scale) for i in anchors})
            self.stages = [
                replace(
                    s,
                    start_idx=round(s.start_idx * scale),
                    end_idx=round(s.end_idx * scale),
                    anchor_idx=round(s.anchor_idx * scale),
                )
                for s in stages
            ]
        else:
            # Never borrow an auxiliary demonstration's states for the primary timeline.
            probe_idx = np.linspace(0, total - 1, min(total, 120)).round().astype(int).tolist()
            probe = _read_video_frames_at(head_mp4, probe_idx)
            if not probe:
                return self._unavailable("Cannot sample the primary preview")
            selected = select_visual_change_indices(probe, target_frames=self.storyboard_frames)
            self.anchor_indices = [probe_idx[i] for i in selected]
            bounds = np.linspace(0, len(selected) - 1, min(len(selected), 10)).round().astype(int)
            frames = [self.anchor_indices[i] for i in bounds]
            self.stages = [
                DemoStage(i + 1, a, b, (a + b) // 2, "auto", "visual", "visual-stage", "visual")
                for i, (a, b) in enumerate(zip(frames, frames[1:]))
            ]

        anchor_frames = _read_video_frames_at(head_mp4, self.anchor_indices)
        if len(anchor_frames) < 2:
            return self._unavailable("Cannot decode the primary keyframes")
        labels = [f"#{k + 1} f={idx}" for k, idx in enumerate(self.anchor_indices)]
        grids_b64 = build_montage_grids_b64(
            anchor_frames,
            labels,
            cols=self.grid_cols,
            rows=self.grid_rows,
            tile_edge=self.tile_edge,
        )
        sel_note = " (closest t=0 visual layout match)" if primary_selected_by_sim else ""
        summary_lines = [
            f"Official demonstration overview ({OFFICIAL_DATASET_ID}@{OFFICIAL_DATASET_COMMIT}, episode-local test-time only):",
            f"- Demonstrations loaded: {len(ids)} video episode(s) (ids={ids}), aligned state streams for "
            f"ids={list(analyses)}. Primary ep{primary_ep_id}{sel_note}: {total} frames ({fps:.0f} fps).",
            *cross_demo_lines,
            f"- Primary demo (ep{primary_ep_id}) stage timeline:",
            *[f"  {s.to_summary_line()}" for s in self.stages],
        ]

        extra_imgs: list[str] = []
        if len(ids) > 1:
            for offset in range(0, len(ids), 3):
                group = ids[offset : offset + 3]
                strip = build_wrist_strip_b64(
                    [endpoints[i][1] for i in group],
                    [f"ep{i} GOAL END" for i in group],
                    tile_edge=480,
                )
                if strip:
                    extra_imgs.append(strip)

        pre_index = _pre_final_frame(eef, analysis, total)
        pre_frames = _read_video_frames_at(head_mp4, [pre_index]) if total >= 5 else []
        pre_final = pre_frames[0] if pre_frames else None
        if pre_final is not None:
            strip = build_wrist_strip_b64(
                [pre_final, anchor_frames[-1]],
                [f"ep{primary_ep_id} PRE-FINAL MILESTONE (f={pre_index})", f"ep{primary_ep_id} GOAL END"],
                tile_edge=480,
            )
            if strip:
                extra_imgs.append(strip)
            if detect_final_stage_occlusion(anchor_frames[0], pre_final, anchor_frames[-1]):
                summary_lines.append(
                    "- Possible occlusion: the final change overlaps the earlier manipulation region. "
                    "Verify the intermediate result before it is covered."
                )
        extra_imgs.extend(
            build_per_object_end_zooms_b64(
                anchor_frames[0],
                anchor_frames[-1],
                pre_final_rgb=pre_final,
                max_regions=3,
                tile_edge=512,
                label_prefix=f"ep{primary_ep_id}",
            )
        )
        if analysis and total >= 5:
            extra_imgs.extend(_event_images(self.videos, analysis, total))

        return {
            "status": "ok",
            "dataset": OFFICIAL_DATASET_ID,
            "dataset_commit": OFFICIAL_DATASET_COMMIT,
            "demos_loaded": len(ids),
            "demos_loaded_ids": list(ids),
            "eef_demo_ids": list(analyses),
            "primary_demo_id": primary_ep_id,
            "primary_demo_frames": total,
            "primary_selected_by_sim": primary_selected_by_sim,
            "anchors_sampled": len(anchor_frames),
            "stages_count": len(self.stages),
            "images_b64": [
                build_start_end_diff_b64(
                    anchor_frames[0], anchor_frames[-1], tile_edge=min(480, self.endpoint_edge)
                ),
                *grids_b64,
                *extra_imgs,
            ],
            "summary_text": "\n".join(summary_lines),
        }


def _pre_final_frame(eef: np.ndarray | None, analysis: dict[str, Any], total: int) -> int:
    """Prefer an unobstructed view after the preceding release, before the last operation."""
    fallback = round(0.68 * (total - 1))
    if eef is None or len(eef) < 8:
        return fallback
    cycles = analysis["cycles"]
    events = [cycle for cycle in cycles if cycle["has_grasp_or_release"]]
    if not events:
        return fallback
    last = events[-1]["end_frame"]
    has_final_motion = len(eef) - 1 - last >= max(12, int(0.15 * len(eef)))
    base = events[-2]["end_frame"] if len(events) > 1 and not has_final_motion else last
    base = max(1, min(len(eef) - 3, base))
    active = 0 if eef[base, 2] <= eef[base, 10] else 8
    z = eef[:, active + 2]
    peak = z[base]
    stop = min(len(eef) - 3, base + max(18, int(0.08 * len(eef))))
    grip = eef[:, [7, 15]]
    mid = (grip.min(axis=0) + grip.max(axis=0)) / 2
    moving = np.ptp(grip, axis=0) > 0.15
    for frame in range(base + 1, stop + 1):
        peak = max(peak, z[frame])
        if peak - z[base] >= 0.025 and peak - z[frame] >= 0.025:
            stop = frame - 1
            break
        if frame >= base + 4 and np.any(moving & (grip[frame - 1] >= mid) & (grip[frame] < mid)):
            stop = frame - 2
            break
    frames = np.arange(max(1, base - 4), stop + 1)
    center = eef[base, active : active + 2]
    clearance = np.minimum(
        np.linalg.norm(eef[frames, :2] - center, axis=1),
        np.linalg.norm(eef[frames, 8:10] - center, axis=1),
    )
    openness = (grip[frames] / np.maximum(grip.max(axis=0), 1e-4)).sum(axis=1)
    elevation = eef[frames, 2] + eef[frames, 10]
    score = 0.55 * openness + 2.2 * elevation + 1.8 * np.minimum(clearance, 0.35) - 0.001 * abs(frames - base)
    chosen = int(frames[np.argmax(score)])
    return max(1, min(total - 2, round(chosen * (total - 1) / (len(eef) - 1))))


def _event_images(videos: dict[str, Path], analysis: dict[str, Any], total: int) -> list[str]:
    """Align state events to each camera by duration. Render only qualitative motion labels."""
    images = []
    scale = (total - 1) / (analysis["total_eef_frames"] - 1)

    def read(camera: str, *indices: int) -> list[np.ndarray]:
        if camera not in videos:
            return []
        return _read_video_frames_at(videos[camera], [round(i * scale) for i in indices], source_count=total)

    def add_strip(frames: list[np.ndarray], labels: list[str]) -> None:
        encoded = build_wrist_strip_b64(frames, labels, tile_edge=512)
        if encoded:
            images.append(encoded)

    for event, key, label in (
        ("release_lift_anchors", "frame", "POST-RELEASE"),
        ("grasp_engage_anchors", "pre_frame", "GRASP-ENGAGE"),
    ):
        points = analysis[event]
        if len(points) > 4:
            points = [points[i] for i in np.linspace(0, len(points) - 1, 4).round().astype(int)]
        frames, labels = [], []
        for rank, point in enumerate(points, start=1):
            arm = point["arm"]
            frame = read(f"cam_{arm}_wrist", point[key])
            if frame:
                frames.extend(frame)
                labels.append(f"{label} #{rank} {arm} wrist {point.get('grip_span', '')}".strip())
        for i in range(0, len(frames), 2):
            add_strip(frames[i : i + 2], labels[i : i + 2])

    contact = analysis["contact_anchor"]
    if contact:
        arm = contact["arm"]
        indices = contact["pre_frame"], contact["peak_frame"]
        frames = read(f"cam_{arm}_wrist", *indices)
        if frames:
            add_strip(frames, [f"PRE-CONTACT {arm} wrist", f"PEAK-CONTACT {arm} wrist"])

    handoffs = analysis["handoff_anchors"]
    rotation = analysis["reorient_anchor"]
    if handoffs:
        transfer = handoffs[0]
        frames, labels = [], []
        for cam in CAMERAS:
            frame = read(cam, transfer["frame"])
            if frame:
                frames.extend(frame)
                labels.append(f"HANDOFF {transfer['sender']}->{transfer['receiver']} {cam}")
        if frames:
            add_strip(frames, labels)
    elif rotation:
        pair = read("cam_head", rotation["before_frame"], rotation["after_frame"])
        if pair:
            zoom = build_contact_pair_zoom_b64(
                *pair,
                tile_edge=512,
                label_pre=f"IN-AIR REORIENT START ({rotation['arm']})",
                label_peak="IN-AIR REORIENT END",
            )
            if zoom:
                images.append(zoom)
    return images
