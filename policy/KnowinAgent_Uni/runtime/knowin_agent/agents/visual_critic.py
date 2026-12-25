"""Independent Fresh-Context Adversarial Visual Critic (Zero-Oracle Verification).

Compliance boundaries (RoboDojo Agent Track Sections 1-9):
- Operates EXCLUSIVELY on public sensory evidence:
  1. Verbatim Official Detail Description,
  2. Live calibrated multi-view RGB images + 3-panel Metric Orthographic 3D Blueprint,
  3. Side-by-side comparison against official preview demo RGB (when available),
  4. Public proprioception (at_initial_pose, gripper openings, settle telemetry).
- NEVER accesses evaluator termination, scoring, or hidden simulator state.
- Runs as a single-turn ``--ephemeral`` zero-history Codex call with ZERO tools inside the
  exact same read-only Docker ``--internal`` + ``ModelProxy`` sandbox, eliminating single-thread
  confirmation bias before ``finish('completed')``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

from knowin_agent.perception.demo_video import _changed_roi_crops, _compose_roi_panel, _label_tile, _make_grid

CRITIC_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "live_vs_demo_diffs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "region": {"type": "string"},
                    "live_state": {"type": "string"},
                    "demo_state": {"type": "string"},
                    "mismatch": {"type": "boolean"},
                },
                "required": ["region", "live_state", "demo_state", "mismatch"],
            },
        },
        "passed": {"type": "boolean"},
        "confidence": {"type": "number"},
        "failed_clauses": {"type": "array", "items": {"type": "string"}},
        "visual_evidence": {"type": "string"},
        "fix_plan": {"type": "string"},
    },
    "required": ["live_vs_demo_diffs", "passed", "confidence", "failed_clauses", "visual_evidence", "fix_plan"],
}


def build_wrists_plate(rt: Any, out_dir: Path) -> Optional[Path]:
    """Render side-by-side live left/right wrist close-ups for oblique Critic inspection."""
    cams = [c for c in ("left_wrist", "right_wrist") if c in rt.obs.cameras]
    if not cams:
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = [_label_tile(rt.obs.cameras[c].rgb, f"LIVE {c.upper()} (tick={rt.tick})", (400, 300)) for c in cams]
    plate = _make_grid(tiles, cols=len(tiles))
    path = out_dir / f"critic_wrists_t{rt.tick}.jpg"
    plate.save(path, format="JPEG", quality=90)
    return path


def build_live_before_after_plate(rt: Any, out_dir: Path) -> Optional[Path]:
    """When no official demo video exists, render Initial(t=0) vs Live(t=N) + Zoomed Changed ROI."""
    if "head" not in rt.obs.cameras:
        return None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    live_head = rt.obs.cameras["head"].rgb
    init_head = getattr(rt, "_initial_head_rgb", None)
    tiles = [_label_tile(live_head, f"LIVE HEAD NOW (tick={rt.tick})", (400, 300))]
    if init_head is not None and init_head.shape == live_head.shape:
        tiles.append(_label_tile(init_head, "INITIAL HEAD (tick=0)", (400, 300)))
    crops = _changed_roi_crops(live_head, init_head, max_clusters=2)
    zoom_panel = _compose_roi_panel(crops, (400, 300))
    tiles.append(_label_tile(zoom_panel, f"LIVE CHANGED ROI ZOOM (tick={rt.tick})", (400, 300)))
    if init_head is not None and init_head.shape == live_head.shape:
        x0, y0, x1, y1 = crops[0][1]
        tiles.append(_label_tile(init_head[y0:y1, x0:x1], "INITIAL SAME ROI (tick=0)", (400, 300)))
    plate = _make_grid(tiles, cols=2)
    path = out_dir / f"critic_before_after_t{rt.tick}.jpg"
    plate.save(path, format="JPEG", quality=92)
    return path


def build_critic_prompt(evidence: dict[str, Any]) -> str:
    """Build the strictly skeptical, zero-history adversarial verification prompt."""
    instruction = str(evidence.get("instruction") or "(no instruction)")
    proprio = json.dumps(evidence.get("proprio") or {}, ensure_ascii=False, indent=2)
    live_3d = json.dumps(evidence.get("live_clusters_3d") or [], ensure_ascii=False)
    demo_3d = json.dumps(evidence.get("demo_3d_invariants") or {}, ensure_ascii=False)
    image_labels = list(evidence.get("image_labels") or [])
    img_desc = "\n".join(f"  - Image {i + 1}: {lbl}" for i, lbl in enumerate(image_labels))

    return (
        "# Independent Adversarial Physical Verification Auditor\n\n"
        "You are an independent, strictly skeptical visual verification auditor for a bimanual tabletop manipulation robot.\n"
        "You have ZERO prior conversation history and MUST trust ONLY the attached visual evidence and metric 3D measurements.\n"
        "All full-frame and zoomed ~3x ROI comparison plates are already attached directly as input images — do NOT invoke any shell, bash, python, or file commands; inspect the attached images directly and emit ONLY the JSON verdict in a single turn.\n"
        "Assume the task is INCOMPLETE unless the live visual evidence proves EVERY single clause of the Official Detail Description is satisfied.\n\n"
        "## Attached Evidence Images\n"
        f"{img_desc}\n\n"
        "## Official Detail Description (Every Clause Must Be Satisfied)\n"
        f"{instruction}\n\n"
        "## Public Proprioception & Metric 3D Scene Summary\n"
        f"Proprioception:\n{proprio}\n"
        f"Live 3D Elevated Clusters (heights above table in meters): {live_3d}\n"
        f"Official Demo Goal 3D Height Invariants (if available): {demo_3d}\n\n"
        "## Strict Audit Checklist\n"
        "1. **Spatial & Contact Accuracy**: Compare LIVE FULL + ~3x LIVE ROI ZOOM and LIVE WRISTS against the Official Demo Goal (if shown) and the Official Detail Description. Verify full seating depth, required vertical elevation/clearance, and stable physical support.\n"
        "2. **3D Pose & Feature Polarity**: Compare asymmetric surface features (top/bottom edges, seams, hinges, openings, handles, ports, labels) side-by-side between LIVE WRIST views and DEMO GOAL WRIST views (if attached); flag any 90°/180° inversion, tilt, or mirrored facing.\n"
        "3. **Completeness**: Verify every visibly checkable terminal object state, count, transfer, and actuation specified in the Official Detail Description is achieved.\n"
        "4. **Stability & Hygiene**: Confirm no unintended collisions, toppling, residual displacement, or gripper snags.\n"
        "5. **Calibration Against False Rejections**: Evaluate ONLY physical states visibly verifiable in the attached terminal views and proprioception. Do NOT reject solely because past intermediate/sequential stages occurred earlier and are not pictured in the terminal snapshot, nor for harmless randomized workspace positions or rendering differences; reject ONLY when a visible terminal requirement or clear goal configuration visibly fails.\n\n"
        "Return ONLY valid JSON matching the output schema, observing visual differences BEFORE judging:\n"
        '- `live_vs_demo_diffs`: FIRST list one entry per manipulated object/fixture comparing LIVE vs OFFICIAL DEMO GOAL across both HEAD ROI and WRIST close-ups (`region`, `live_state`, `demo_state`, `mismatch`). Explicitly compare asymmetric top/bottom edges, seams, hinges, handles, openings, labels/markings orientation (upright vs inverted/mirrored), seating depth, and tilt; set `mismatch=true` for any functional pose, polarity, or depth discrepancy (ignore harmless randomized workspace offsets or color/lighting variations).\n'
        '- `passed`: true ONLY if no substantive `mismatch=true` remains and every visibly verifiable clause is satisfied, else false.\n'
        '- `confidence`: float in [0.0, 1.0].\n'
        '- `failed_clauses`: list of short specific unmet requirements (empty list if passed=true).\n'
        '- `visual_evidence`: 2-4 crisp sentences citing exact observations from the live views.\n'
        '- `fix_plan`: concrete geometric recovery instructions for the robot actor if passed=false, else empty string.\n'
    )


def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    s = str(text or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    # Fallback: extract outermost {...} block.
    lo = s.find("{")
    hi = s.rfind("}")
    if 0 <= lo < hi:
        try:
            obj = json.loads(s[lo : hi + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def parse_critic_codex_jsonl(raw_output: str) -> Optional[dict[str, Any]]:
    """Parse structured Critic verdict JSON from ``codex exec --json`` JSONL output."""
    candidate_texts: list[str] = []
    model_name: Optional[str] = None
    for line in str(raw_output or "").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("model"):
            model_name = str(ev["model"])
        etype = ev.get("type")
        if etype == "item.completed":
            item = ev.get("item")
            if isinstance(item, dict) and item.get("type") in ("agent_message", "message"):
                if isinstance(item.get("text"), str) and item["text"].strip():
                    candidate_texts.append(item["text"])
                content = item.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and isinstance(part.get("text"), str):
                            candidate_texts.append(part["text"])
        elif etype in ("agent_message", "response.output_text.done") and isinstance(ev.get("text"), str):
            candidate_texts.append(ev["text"])
        elif "passed" in ev and "failed_clauses" in ev:
            candidate_texts.append(s)

    for txt in reversed(candidate_texts):
        obj = _extract_json_object(txt)
        if obj is not None and "passed" in obj:
            passed = bool(obj.get("passed"))
            try:
                conf = float(obj.get("confidence", 0.5))
            except (TypeError, ValueError):
                conf = 0.5
            raw_clauses = obj.get("failed_clauses")
            clauses = [str(c).strip() for c in raw_clauses if str(c).strip()] if isinstance(raw_clauses, list) else []
            raw_diffs = obj.get("live_vs_demo_diffs")
            diffs = raw_diffs if isinstance(raw_diffs, list) else []
            return {
                "live_vs_demo_diffs": diffs,
                "passed": passed,
                "confidence": round(float(np.clip(conf, 0.0, 1.0)), 3),
                "failed_clauses": clauses,
                "visual_evidence": str(obj.get("visual_evidence") or "").strip(),
                "fix_plan": str(obj.get("fix_plan") or "").strip(),
                "model": model_name,
            }
    return None


class CodexVisualCritic:
    """Runs an isolated, ephemeral single-turn Codex VLM audit reusing the host's Docker + ModelProxy setup."""

    def __init__(
        self,
        *,
        run_dir: Path,
        home_source: Path,
        stage_root: Path,
        contained: bool,
        iso: dict[str, Any],
        proxy_url: str,
        model_name: Optional[str] = None,
        effort: str = "high",
        binary: str = "codex",
        timeout_sec: float = 300.0,
        prepare_home_fn: Callable[..., Path],
        recorder: Optional[Any] = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.home_source = Path(home_source)
        self.stage_root = Path(stage_root)
        self.contained = bool(contained)
        self.iso = dict(iso)
        self.proxy_url = str(proxy_url)
        self.model_name = model_name
        self.effort = str(effort or "medium")
        self.binary = str(binary or "codex")
        self.timeout_sec = float(timeout_sec)
        self._prepare_home = prepare_home_fn
        self.recorder = recorder

    def _build_critic_docker_cmd(
        self,
        inner: list[str],
        *,
        container_name: str,
        sess_home: Path,
        evidence_dir: Path,
    ) -> list[str]:
        mounts: list[str] = [
            "--mount", f"type=bind,src={Path(sess_home).resolve()},dst=/home/agent/.codex",
            "--mount", f"type=bind,src={Path(evidence_dir).resolve()},dst=/critic_evidence,readonly",
        ]
        vendor = self.iso.get("codex_vendor") or os.environ.get("KNOWIN_AGENT_CODEX_VENDOR")
        if vendor and Path(vendor).is_dir():
            mounts += ["--mount", f"type=bind,src={Path(vendor).resolve()},dst=/opt/codex,readonly"]
        env = {
            "HOME": "/home/agent",
            "CODEX_HOME": "/home/agent/.codex",
            "CODEX_CI": "1",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TERM": "xterm-256color",
            "PATH": "/opt/codex/bin:/opt/codex/codex-path:/usr/local/bin:/usr/bin:/bin",
            "HTTPS_PROXY": self.proxy_url,
            "HTTP_PROXY": self.proxy_url,
            "NO_PROXY": "localhost,127.0.0.1,::1",
        }
        net = self.iso.get("internal_network") or self.iso.get("network", "knowin_agent-internal")
        return [
            "docker", "run", "--rm", "-i", "--init", "--read-only",
            "--tmpfs", "/tmp:mode=1777", "--user", "0:0",
            "--workdir", "/tmp",
            *[tok for k, v in env.items() for tok in ("--env", f"{k}={v}")],
            "--network", str(net),
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", str(int(self.iso.get("pids", 256))),
            "--memory", f"{int(min(int(self.iso.get('memory_mb', 4096)), 4096))}m",
            "--cpus", str(min(float(self.iso.get("cpus", 2)), 2.0)),
            "--label", f"knowin_agent.run={self.run_dir.name}",
            "--name", container_name,
            *mounts,
            str(self.iso["image"]),
            *inner,
        ]

    def __call__(self, evidence: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Execute one ephemeral fresh-context Visual Critic audit. Returns ``None`` on infra failure."""
        started = time.monotonic()
        attempt = int(evidence.get("attempt", 1))
        src_images = [Path(p) for p in (evidence.get("image_paths") or []) if Path(p).is_file()]
        if not src_images:
            return None

        ev_tmp = tempfile.TemporaryDirectory(dir=self.stage_root, prefix=f"critic-ev-{os.getpid()}-{attempt}-")
        home_tmp = tempfile.TemporaryDirectory(dir=self.stage_root, prefix=f"critic-home-{os.getpid()}-{attempt}-")
        container_name = f"knowin_agent-critic-{os.getpid()}-{attempt}"
        try:
            ev_dir = Path(ev_tmp.name)
            os.chmod(ev_dir, 0o755)
            os.chmod(home_tmp.name, 0o755)
            schema_host = ev_dir / "schema.json"
            schema_host.write_text(json.dumps(CRITIC_OUTPUT_SCHEMA, indent=2), encoding="utf-8")
            os.chmod(schema_host, 0o644)

            staged_img_args: list[str] = []
            for idx, src in enumerate(src_images[:4]):
                dst = ev_dir / f"img_{idx}.jpg"
                shutil.copy2(src, dst)
                os.chmod(dst, 0o644)
                in_path = f"/critic_evidence/img_{idx}.jpg" if self.contained else str(dst)
                staged_img_args.extend(["-i", in_path])

            sess_home = self._prepare_home(self.home_source, Path(home_tmp.name) / "codex", contained=self.contained)
            schema_arg = "/critic_evidence/schema.json" if self.contained else str(schema_host)
            prompt = build_critic_prompt(evidence)

            if self.contained:
                inner = [
                    "codex", "exec",
                    "--ephemeral",
                    "--dangerously-bypass-approvals-and-sandbox",
                    "--skip-git-repo-check",
                    "--json",
                    "--output-schema", schema_arg,
                    *staged_img_args,
                ]
            else:
                inner = [
                    self.binary, "exec",
                    "--ephemeral",
                    "--skip-git-repo-check",
                    "--sandbox", "read-only",
                    "--json",
                    "--output-schema", schema_arg,
                    *staged_img_args,
                ]
            if self.model_name:
                inner += ["-m", str(self.model_name)]
            if self.effort:
                inner += ["-c", f'model_reasoning_effort="{self.effort}"']
            # Strictly disable shell/exec/file tools so the Critic ALWAYS produces a fast single-turn
            # pure-vision JSON verdict instead of wasting timeout running Python/bash image scripts.
            inner += [
                "-c", "features.shell_tool=false",
                "-c", "features.unified_exec=false",
                "-c", "features.unified_exec_tty=false",
                "-c", "features.view_image=false",
            ]
            inner.append("-")

            cmd = (
                self._build_critic_docker_cmd(
                    inner, container_name=container_name, sess_home=sess_home, evidence_dir=ev_dir
                )
                if self.contained
                else inner
            )

            env = dict(os.environ)
            if not self.contained:
                env["CODEX_HOME"] = str(sess_home)

            raw_out = ""
            rc = -1
            try:
                proc = subprocess.run(
                    cmd,
                    input=prompt,
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=self.timeout_sec,
                )
                raw_out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
                rc = int(proc.returncode)
            except subprocess.TimeoutExpired as exc:
                if self.contained:
                    subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=15)
                raw_out = (exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or ""))
                rc = -9

            elapsed_s = round(time.monotonic() - started, 2)
            # Persist full Critic JSONL transcript in private/ for forensic inspection.
            priv_dir = self.run_dir / "private"
            priv_dir.mkdir(parents=True, exist_ok=True)
            (priv_dir / f"critic_{attempt:02d}.jsonl").write_text(raw_out, encoding="utf-8")

            verdict = parse_critic_codex_jsonl(raw_out)
            if verdict is not None:
                verdict["elapsed_s"] = elapsed_s
                verdict["attempt"] = attempt
                verdict["returncode"] = rc
            if self.recorder is not None:
                self.recorder.record_private_audit(
                    "visual_critic_verdict",
                    attempt=attempt,
                    returncode=rc,
                    elapsed_s=elapsed_s,
                    verdict=verdict,
                )
            return verdict
        except Exception as exc:  # noqa: BLE001
            if self.recorder is not None:
                self.recorder.record_private_audit(
                    "visual_critic_error",
                    attempt=attempt,
                    error=f"{type(exc).__name__}: {exc}",
                )
            return None
        finally:
            if self.contained:
                try:
                    subprocess.run(["docker", "rm", "-f", container_name], capture_output=True, timeout=10)
                except Exception:
                    pass
            # Scrub temporary auth copy before deleting tempdir.
            auth_copy = Path(home_tmp.name) / "codex" / "auth.json"
            if auth_copy.is_file():
                try:
                    auth_copy.unlink()
                except OSError:
                    pass
            ev_tmp.cleanup()
            home_tmp.cleanup()
