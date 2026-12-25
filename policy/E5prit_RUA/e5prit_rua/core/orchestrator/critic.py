"""Isolated visual verification auditor driven purely by public RGB views and telemetry."""

from __future__ import annotations

from collections import deque as _deque
import json as _json
import math as _math
import os as _os
from pathlib import Path as _Path
import shutil as _shutil
import subprocess as _sp
import tempfile as _tf
import time as _time
from typing import Any, Callable, Optional, Sequence

import numpy as _np
from PIL import Image as _Image, ImageDraw as _Draw

AUDIT_OUTPUT_SCHEMA: dict[str, Any] = {
    "additionalProperties": False,
    "required": ["live_vs_demo_diffs", "passed", "confidence", "failed_clauses", "visual_evidence", "fix_plan"],
    "properties": {
        "fix_plan": {"type": "string"},
        "visual_evidence": {"type": "string"},
        "failed_clauses": {"items": {"type": "string"}, "type": "array"},
        "confidence": {"type": "number"},
        "passed": {"type": "boolean"},
        "live_vs_demo_diffs": {
            "type": "array",
            "items": {
                "additionalProperties": False,
                "required": ["region", "live_state", "demo_state", "mismatch"],
                "properties": {
                    "mismatch": {"type": "boolean"},
                    "demo_state": {"type": "string"},
                    "live_state": {"type": "string"},
                    "region": {"type": "string"},
                },
                "type": "object",
            },
        },
    },
    "type": "object",
}

_DEFAULT_GUIDANCE = (
    "Judge placement depth, stability, and directional polarity strictly from the attached images "
    "and numeric readouts. Flag visible gaps, partial actuation, or slip, and ignore temporary "
    "mid-rollout motions that do not affect the ending frame."
)


def _decode_verdict_dict(blob: str) -> Optional[dict[str, Any]]:
    cleaned = str(blob or "").strip()
    if not cleaned:
        return None
    slices = [cleaned]
    lo, hi = cleaned.find("{"), cleaned.rfind("}")
    if 0 <= lo < hi:
        slices.append(cleaned[lo : hi + 1])
    for piece in slices:
        try:
            obj = _json.loads(piece)
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_audit_jsonl(raw_output: str) -> Optional[dict[str, Any]]:
    """Pull the latest structured audit decision from Codex JSONL event output."""
    messages: list[str] = []
    served_model: Optional[str] = None
    for row in str(raw_output or "").splitlines():
        stripped = row.strip()
        if not stripped:
            continue
        try:
            evt = _json.loads(stripped)
        except ValueError:
            continue
        if not isinstance(evt, dict):
            continue
        if evt.get("model"):
            served_model = str(evt["model"])
        kind = evt.get("type")
        if kind == "item.completed":
            payload = evt.get("item")
            if isinstance(payload, dict) and payload.get("type") in ("agent_message", "message"):
                raw_txt = payload.get("text")
                if isinstance(raw_txt, str) and raw_txt.strip():
                    messages.append(raw_txt)
                chunks = payload.get("content")
                if isinstance(chunks, list):
                    messages.extend(
                        blk["text"] for blk in chunks if isinstance(blk, dict) and isinstance(blk.get("text"), str)
                    )
        elif kind in ("agent_message", "response.output_text.done") and isinstance(evt.get("text"), str):
            messages.append(evt["text"])
        elif "passed" in evt and "failed_clauses" in evt:
            messages.append(stripped)

    for candidate in reversed(messages):
        parsed = _decode_verdict_dict(candidate)
        if parsed is None or "passed" not in parsed:
            continue
        raw_passed = parsed.get("passed")
        if type(raw_passed) is not bool:
            continue
        if "confidence" in parsed:
            raw_conf_val = parsed["confidence"]
            if isinstance(raw_conf_val, bool) or not isinstance(raw_conf_val, (int, float)):
                continue
            raw_conf = float(raw_conf_val)
            if not _math.isfinite(raw_conf):
                continue
        else:
            raw_conf = 0.5
        if "failed_clauses" in parsed:
            clause_src = parsed["failed_clauses"]
            if not isinstance(clause_src, list) or not all(isinstance(x, str) for x in clause_src):
                continue
            unmet = [x.strip() for x in clause_src if x.strip()]
        else:
            unmet = []
        diff_src = parsed.get("live_vs_demo_diffs")
        return {
            "live_vs_demo_diffs": diff_src if isinstance(diff_src, list) else [],
            "passed": bool(raw_passed and not unmet),
            "confidence": round(float(_np.clip(raw_conf, 0.0, 1.0)), 3),
            "failed_clauses": unmet,
            "visual_evidence": str(parsed.get("visual_evidence") or "").strip(),
            "fix_plan": str(parsed.get("fix_plan") or "").strip(),
            "model": served_model,
        }
    return None


def compose_audit_prompt(evidence: dict[str, Any]) -> str:
    """Format a stateless single-turn auditing prompt grounded solely in public evidence."""
    goal_text = str(evidence.get("instruction") or "(no instruction)")
    telemetry_dump = _json.dumps(evidence.get("telemetry") or evidence.get("proprio") or {}, ensure_ascii=False, indent=2)
    cluster_dump = _json.dumps(evidence.get("live_clusters_3d") or [], ensure_ascii=False)
    height_dump = _json.dumps(evidence.get("demo_3d_invariants") or {}, ensure_ascii=False)
    img_tags = "\n".join(f"  - Image {idx + 1}: {cap}" for idx, cap in enumerate(evidence.get("image_labels") or []))
    note_text = str(evidence.get("critic_addendum") or "").strip() or _DEFAULT_GUIDANCE

    return f"""# Stateless Visual Verification Audit

You are assessing a dual-arm tabletop manipulation outcome with no prior dialogue context.
Rely exclusively on the attached images and numeric readouts; consider every clause in the
Official Detail Description unconfirmed until directly supported visually.
Reply directly with schema-valid JSON—do not invoke shell, Python, or file tools.

## Attached Views
{img_tags}

## Official Detail Description
{goal_text}

## Proprioception and Metric Telemetry
{telemetry_dump}
Elevated live 3D clusters (meters above support): {cluster_dump}
Reference ending-frame heights: {height_dump}

## Checklist
1. **Seating & Placement**: Verify depth, vertical separation, and physical resting support across overhead, cropped, and wrist frames relative to reference panels.
2. **Orientation & Polarity**: Check asymmetric features (rims, hinges, seams, handles, openings, labels) for mirroring, tilt, or 90/180-degree flips.
3. **Completion & Counts**: Confirm every observable count, transfer, and actuator state.
4. **Stability & Clearance**: Fail tipped pieces, unintended drift, snagging, or unwanted contact.
5. **No Spurious Rejections**: Overlook harmless lighting variation, randomized layout poses, or vanished intermediate gestures.

## Reviewer Note
{note_text}

## Output Fields
- `live_vs_demo_diffs`: one item per handled object or fixture with `region`, `live_state`, `demo_state`, and `mismatch`.
- `passed`: true only when no meaningful mismatch persists and every visible requirement is met.
- `confidence`: numeric score between 0.0 and 1.0.
- `failed_clauses`: concise list of unmet requirements (empty when passed is true).
- `visual_evidence`: 2–4 factual sentences grounded in direct visual observations.
- `fix_plan`: concrete geometric remedy if passed is false, else empty string. After repairing, settle and call complete_episode(status='completed', report=...) again.
"""


class VisualAuditAgent:
    """Invokes an ephemeral single-turn vision audit inside the configured sandbox and proxy."""

    def __init__(
        self,
        *,
        run_dir: _Path,
        home_source: _Path,
        stage_root: _Path,
        contained: bool,
        iso: dict[str, Any],
        proxy_url: str,
        model_name: Optional[str] = None,
        effort: str = "high",
        binary: str = "codex",
        timeout_sec: float = 300.0,
        prepare_home_fn: Callable[..., _Path],
        recorder: Optional[Any] = None,
        harness_dir: Optional[_Path] = None,
        exec_fn: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.run_dir = _Path(run_dir)
        self.home_source = _Path(home_source)
        self.stage_root = _Path(stage_root)
        self.contained = bool(contained)
        self.iso = dict(iso)
        self.proxy_url = str(proxy_url)
        self.model_name = model_name
        self.effort = str(effort or "medium")
        self.binary = str(binary or "codex")
        self.timeout_sec = float(timeout_sec)
        self._prepare_home = prepare_home_fn
        self.recorder = recorder
        self.harness_dir: Optional[_Path] = _Path(harness_dir) if harness_dir else None
        self._exec_fn = exec_fn

    def _build_docker_argv(self, cmd_tail: list[str], *, cname: str, home_dir: _Path, ev_dir: _Path) -> list[str]:
        binds = [
            "--mount", f"type=bind,src={home_dir.resolve()},dst=/home/agent/.codex",
            "--mount", f"type=bind,src={ev_dir.resolve()},dst=/critic_evidence,readonly",
        ]
        vendor_root = self.iso.get("codex_vendor") or _os.environ.get("E5PRIT_RUA_CODEX_VENDOR")
        if vendor_root and _Path(vendor_root).is_dir():
            binds.extend(["--mount", f"type=bind,src={_Path(vendor_root).resolve()},dst=/opt/codex,readonly"])

        env_vars = {
            "HOME": "/home/agent", "CODEX_HOME": "/home/agent/.codex", "CODEX_CI": "1",
            "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8", "TERM": "xterm-256color",
            "PATH": "/opt/codex/bin:/opt/codex/codex-path:/usr/local/bin:/usr/bin:/bin",
            "HTTPS_PROXY": self.proxy_url, "HTTP_PROXY": self.proxy_url,
            "NO_PROXY": "localhost,127.0.0.1,::1",
        }
        net_name = self.iso.get("internal_network") or self.iso.get("network", "e5prit_rua-internal")
        mem_cap = int(min(int(self.iso.get("memory_mb", 4096)), 4096))
        cpu_cap = min(float(self.iso.get("cpus", 2)), 2.0)
        argv = [
            "docker", "run", "--rm", "-i", "--init", "--read-only",
            "--tmpfs", "/tmp:mode=1777", "--user", "0:0", "--workdir", "/tmp",
        ]
        for key, val in env_vars.items():
            argv.extend(["--env", f"{key}={val}"])
        argv.extend([
            "--network", str(net_name), "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(int(self.iso.get("pids", 256))),
            "--memory", f"{mem_cap}m", "--cpus", str(cpu_cap),
            "--label", f"e5prit_rua.run={self.run_dir.name}", "--name", cname,
            *binds, str(self.iso["image"]), *cmd_tail,
        ])
        return argv

    def _build_codex_argv(self, schema_path: str, img_args: list[str], *, workdir: Optional[str] = None) -> list[str]:
        head = (
            ["codex", "exec", "--ephemeral", "--dangerously-bypass-approvals-and-sandbox"]
            if self.contained
            else [self.binary, "exec", "--ephemeral", "--sandbox", "read-only"]
        )
        head.extend(["--skip-git-repo-check", "--json", "--output-schema", schema_path, *img_args])
        if not self.contained and workdir:
            head.extend(["-C", workdir])
        if self.model_name:
            head.extend(["-m", str(self.model_name)])
        if self.effort:
            head.extend(["-c", f'model_reasoning_effort="{self.effort}"'])
        # Disable interactive tools so the auditor answers in one vision-only JSON turn.
        for flag in ("shell_tool", "unified_exec", "unified_exec_tty", "view_image", "shell_snapshot"):
            head.extend(["-c", f"features.{flag}=false"])
        head.append("-")
        return head

    def __call__(self, evidence: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Run one ephemeral audit request; returns ``None`` on infrastructure or parse errors."""
        t_start = _time.monotonic()
        seq = int(evidence.get("attempt", 1))
        attached = [_Path(p) for p in (evidence.get("image_paths") or []) if _Path(p).is_file()]
        if not attached:
            return None

        ev_box = _tf.TemporaryDirectory(dir=self.stage_root, prefix=f"audit-ev-{_os.getpid()}-{seq}-")
        home_box = _tf.TemporaryDirectory(dir=self.stage_root, prefix=f"audit-home-{_os.getpid()}-{seq}-")
        cname = f"e5prit_rua-critic-{_os.getpid()}-{seq}"
        try:
            ev_root = _Path(ev_box.name)
            _os.chmod(ev_root, 0o755)
            _os.chmod(home_box.name, 0o755)
            schema_fp = ev_root / "schema.json"
            schema_fp.write_text(_json.dumps(AUDIT_OUTPUT_SCHEMA, indent=2), encoding="utf-8")
            _os.chmod(schema_fp, 0o644)

            img_flags: list[str] = []
            for slot, origin in enumerate(attached[:4]):
                copied = ev_root / f"img_{slot}.jpg"
                _shutil.copy2(origin, copied)
                _os.chmod(copied, 0o644)
                img_flags.extend(["-i", f"/critic_evidence/img_{slot}.jpg" if self.contained else str(copied)])

            codex_home = self._prepare_home(self.home_source, _Path(home_box.name) / "codex", contained=self.contained)
            schema_ref = "/critic_evidence/schema.json" if self.contained else str(schema_fp)
            inner = self._build_codex_argv(schema_ref, img_flags, workdir=None if self.contained else str(ev_root))
            full_cmd = (
                self._build_docker_argv(inner, cname=cname, home_dir=codex_home, ev_dir=ev_root)
                if self.contained
                else inner
            )
            proc_env = dict(_os.environ)
            if not self.contained:
                proc_env["CODEX_HOME"] = str(codex_home)

            prompt_text = compose_audit_prompt(dict(evidence))
            transcript = ""
            exit_code = -1
            try:
                if self._exec_fn is not None and not self.contained:
                    completed = self._exec_fn(
                        full_cmd, cwd=str(ev_root), input=prompt_text, timeout=self.timeout_sec,
                    )
                else:
                    completed = _sp.run(
                        full_cmd, input=prompt_text, capture_output=True, text=True,
                        env=proc_env, cwd=None if self.contained else str(ev_root),
                        timeout=self.timeout_sec,
                    )
                transcript = (completed.stdout or "") + (f"\n{completed.stderr}" if completed.stderr else "")
                exit_code = int(completed.returncode)
            except (_sp.TimeoutExpired, TimeoutError) as timeout_err:
                if self.contained:
                    _sp.run(["docker", "rm", "-f", cname], capture_output=True, timeout=15)
                raw_so = getattr(timeout_err, "stdout", "")
                transcript = raw_so.decode("utf-8", errors="replace") if isinstance(raw_so, bytes) else str(raw_so or "")
                exit_code = -9

            elapsed = round(_time.monotonic() - t_start, 2)
            log_dir = self.run_dir / "private"
            log_dir.mkdir(parents=True, exist_ok=True)
            critic_log = log_dir / f"critic_{seq:02d}.jsonl"
            critic_log.write_text(transcript, encoding="utf-8")
            try:
                from e5prit_rua.core.link.session_host import collect_codex_session_usage

                usage_snap = collect_codex_session_usage(codex_home, critic_log)
                (log_dir / f"critic_{seq:02d}_usage.json").write_text(
                    _json.dumps(usage_snap, indent=2) + "\n", encoding="utf-8",
                )
            except Exception:
                pass

            verdict = parse_audit_jsonl(transcript) if exit_code == 0 else None
            if verdict is not None:
                verdict.update({"elapsed_s": elapsed, "attempt": seq, "returncode": exit_code})
            if self.recorder is not None:
                self.recorder.record_private_audit(
                    "visual_critic_verdict", attempt=seq, returncode=exit_code, elapsed_s=elapsed, verdict=verdict
                )
            return verdict
        except Exception as err:  # noqa: BLE001
            if self.recorder is not None:
                self.recorder.record_private_audit("visual_critic_error", attempt=seq, error=f"{type(err).__name__}: {err}")
            return None
        finally:
            if self.contained:
                try:
                    _sp.run(["docker", "rm", "-f", cname], capture_output=True, timeout=10)
                except Exception:
                    pass
            token_file = _Path(home_box.name) / "codex" / "auth.json"
            if token_file.is_file():
                try:
                    token_file.unlink()
                except OSError:
                    pass
            ev_box.cleanup()
            home_box.cleanup()


def _label_panel(pixels: _np.ndarray, caption: str, dims: tuple[int, int]) -> _Image.Image:
    card = _Image.fromarray(_np.asarray(pixels, dtype=_np.uint8)).resize(dims, _Image.Resampling.BILINEAR)
    pen = _Draw.Draw(card)
    pen.rectangle([0, 0, dims[0], 18], fill=(15, 18, 24))
    pen.text((6, 3), caption[:64], fill=(245, 245, 245))
    return card


def _pack_sheet(cards: Sequence[_Image.Image], columns: int, pad: int = 4) -> _Image.Image:
    if not cards:
        return _Image.new("RGB", (320, 240), (20, 20, 24))
    cw, ch = cards[0].size
    cols = max(1, columns)
    rows = int(_math.ceil(len(cards) / cols))
    canvas = _Image.new("RGB", (cols * cw + (cols + 1) * pad, rows * ch + (rows + 1) * pad), (18, 20, 26))
    for pos, card in enumerate(cards):
        ry, rx = divmod(pos, cols)
        canvas.paste(card, (pad + rx * (cw + pad), pad + ry * (ch + pad)))
    return canvas


def _gradient_mag(rgb_band: _np.ndarray) -> _np.ndarray:
    luma = 0.299 * rgb_band[:, :, 0] + 0.587 * rgb_band[:, :, 1] + 0.114 * rgb_band[:, :, 2]
    gx = _np.diff(luma, axis=1, append=luma[:, -1:])
    gy = _np.diff(luma, axis=0, append=luma[-1:, :])
    return _np.hypot(gx, gy)


def _expand_crop_box(
    frame: _np.ndarray,
    bounds: tuple[int, int, int, int],
    margin: float,
) -> tuple[_np.ndarray, tuple[int, int, int, int]]:
    fh, fw = frame.shape[:2]
    x_lo, y_lo, x_hi, y_hi = bounds
    span_w = min(int(fw * 0.60), max(160, int((x_hi - x_lo) * (1.0 + 2.0 * margin))))
    span_h = min(int(fh * 0.60), max(120, int((y_hi - y_lo) * (1.0 + 2.0 * margin))))
    if span_w * 3 < span_h * 4:
        span_w = min(int(fw * 0.60), int(_math.ceil(span_h * 4.0 / 3.0)))
    else:
        span_h = min(int(fh * 0.60), int(_math.ceil(span_w * 3.0 / 4.0)))
    mid_x, mid_y = 0.5 * (x_lo + x_hi), 0.5 * (y_lo + y_hi)
    ox0 = int(_np.clip(round(mid_x - 0.5 * span_w), 0, max(0, fw - span_w)))
    oy0 = int(_np.clip(round(mid_y - 0.5 * span_h), 0, max(0, fh - span_h)))
    ox1, oy1 = min(fw, ox0 + span_w), min(fh, oy0 + span_h)
    return frame[oy0:oy1, ox0:ox1], (ox0, oy0, ox1, oy1)


def _detect_changed_crops(
    now_img: _np.ndarray,
    ref_img: Optional[_np.ndarray],
    *,
    limit: int = 2,
    margin: float = 0.24,
) -> list[tuple[_np.ndarray, tuple[int, int, int, int]]]:
    """Locate foreground crops where appearance and edge energy shifted relative to tick 0."""
    fh, fw = now_img.shape[:2]
    default_rect = (fw // 4, int(fh * 0.08), (3 * fw) // 4, int(fh * 0.68))
    if ref_img is None or ref_img.shape != now_img.shape:
        return [(now_img[default_rect[1] : default_rect[3], default_rect[0] : default_rect[2]], default_rect)]

    band_h = max(16, int(fh * 0.76))
    cur_f, ref_f = now_img[:band_h].astype(_np.float32), ref_img[:band_h].astype(_np.float32)
    diff_map = _np.mean(_np.abs(cur_f - ref_f), axis=-1)
    mask = diff_map >= max(20.0, float(_np.percentile(diff_map, 93)))
    if int(mask.sum()) < 25:
        return [(now_img[default_rect[1] : default_rect[3], default_rect[0] : default_rect[2]], default_rect)]

    edge_gain = _gradient_mag(cur_f) - _gradient_mag(ref_f)
    # Prioritize regions with newly added edges over vacated starting silhouettes.
    boost = _np.where(
        edge_gain >= 0.0,
        1.0 + 2.5 * _np.minimum(edge_gain, 60.0) / 25.0,
        _np.maximum(0.15, 1.0 + edge_gain / 18.0),
    )
    weighted = diff_map * boost
    stride = 8
    nh, nw = max(1, band_h // stride), max(1, fw // stride)
    grid_occ = mask[: nh * stride, : nw * stride].reshape(nh, stride, nw, stride).mean(axis=(1, 3)) >= 0.12
    grid_wt = weighted[: nh * stride, : nw * stride].reshape(nh, stride, nw, stride).mean(axis=(1, 3))
    grid_gn = edge_gain[: nh * stride, : nw * stride].reshape(nh, stride, nw, stride).mean(axis=(1, 3))

    visited = _np.zeros((nh, nw), dtype=bool)
    clusters: list[tuple[float, float, int, int, int, int]] = []
    for sr in range(nh):
        for sc in range(nw):
            if not grid_occ[sr, sc] or visited[sr, sc]:
                continue
            bfs: _deque[tuple[int, int]] = _deque([(sr, sc)])
            visited[sr, sc] = True
            wt_acc = gn_acc = 0.0
            cells = 0
            lo_r = hi_r = sr
            lo_c = hi_c = sc
            while bfs:
                rr, cc = bfs.popleft()
                wt_acc += float(grid_wt[rr, cc])
                gn_acc += float(grid_gn[rr, cc])
                cells += 1
                lo_r, hi_r = min(lo_r, rr), max(hi_r, rr)
                lo_c, hi_c = min(lo_c, cc), max(hi_c, cc)
                for off_r in range(-2, 3):
                    for off_c in range(-2, 3):
                        nr, nc = rr + off_r, cc + off_c
                        if 0 <= nr < nh and 0 <= nc < nw and grid_occ[nr, nc] and not visited[nr, nc]:
                            visited[nr, nc] = True
                            bfs.append((nr, nc))
            clusters.append((wt_acc, gn_acc / max(1, cells), lo_c * stride, lo_r * stride, (hi_c + 1) * stride, (hi_r + 1) * stride))

    if not clusters:
        rows, cols = _np.nonzero(mask)
        fallback = (int(_np.percentile(cols, 3)), int(_np.percentile(rows, 3)), int(_np.percentile(cols, 97)), int(_np.percentile(rows, 97)))
        return [_expand_crop_box(now_img, fallback, margin)]

    positive = [item for item in clusters if item[1] >= -1.5]
    ranked = sorted(positive or clusters, key=lambda item: item[0], reverse=True)
    picked = [ranked[0]]
    top_wt = ranked[0][0]
    for item in ranked[1:]:
        if len(picked) >= max(1, int(limit)):
            break
        if item[0] < 0.14 * top_wt or item[1] < -1.5:
            continue
        mx, my = 0.5 * (item[2] + item[4]), 0.5 * (item[3] + item[5])
        if all(_math.hypot(mx - 0.5 * (p[2] + p[4]), my - 0.5 * (p[3] + p[5])) >= 110.0 for p in picked):
            picked.append(item)
    picked.sort(key=lambda item: 0.5 * (item[2] + item[4]))
    return [_expand_crop_box(now_img, (p[2], p[3], p[4], p[5]), margin) for p in picked]


def _join_crop_strip(
    items: Sequence[tuple[_np.ndarray, tuple[int, int, int, int]]],
    dims: tuple[int, int] = (400, 300),
) -> _np.ndarray:
    if len(items) <= 1:
        return items[0][0]
    total_w, total_h = dims
    pane_w = (total_w - 4) // 2
    strip = _Image.new("RGB", (total_w, total_h), (22, 24, 30))
    for slot, (arr, _) in enumerate(items[:2]):
        patch = _Image.fromarray(arr).convert("RGB").resize((pane_w, total_h), _Image.Resampling.BILINEAR)
        strip.paste(patch, (slot * (pane_w + 4), 0))
    return _np.asarray(strip, dtype=_np.uint8)


def compose_wrists_plate(engine: Any, out_dir: _Path) -> Optional[_Path]:
    """Export paired close-up wrist RGB views as one JPEG contact sheet."""
    present = [cid for cid in ("left_wrist", "right_wrist") if cid in engine.obs.cameras]
    if not present:
        return None
    target_dir = _Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    cards = [_label_panel(engine.obs.cameras[cid].rgb, f"LIVE {cid.upper()} (tick={engine.tick})", (400, 300)) for cid in present]
    save_fp = target_dir / f"critic_wrists_t{engine.tick}.jpg"
    _pack_sheet(cards, columns=len(cards)).save(save_fp, format="JPEG", quality=90)
    return save_fp


def compose_before_after_plate(engine: Any, out_dir: _Path) -> Optional[_Path]:
    """Export live head, tick-0 baseline head, and zoomed changed-region crops."""
    if "head" not in engine.obs.cameras:
        return None
    target_dir = _Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    cur_head = engine.obs.cameras["head"].rgb
    init_head = getattr(engine, "_initial_head_rgb", None)
    comparable = init_head is not None and init_head.shape == cur_head.shape
    cards = [_label_panel(cur_head, f"LIVE HEAD NOW (tick={engine.tick})", (400, 300))]
    if comparable:
        cards.append(_label_panel(init_head, "INITIAL HEAD (tick=0)", (400, 300)))
    detected = _detect_changed_crops(cur_head, init_head, limit=2)
    cards.append(_label_panel(_join_crop_strip(detected, (400, 300)), f"LIVE CHANGED ROI ZOOM (tick={engine.tick})", (400, 300)))
    if comparable:
        rx0, ry0, rx1, ry1 = detected[0][1]
        cards.append(_label_panel(init_head[ry0:ry1, rx0:rx1], "INITIAL SAME ROI (tick=0)", (400, 300)))
    save_fp = target_dir / f"critic_before_after_t{engine.tick}.jpg"
    _pack_sheet(cards, columns=2).save(save_fp, format="JPEG", quality=92)
    return save_fp
