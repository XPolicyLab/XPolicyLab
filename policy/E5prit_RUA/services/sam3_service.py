"""Loopback HTTP service for SAM3 / SAM3.1 segmentation aligned with core/vision/http_clients.py.

Endpoints:
  GET  /health/ready -> {"ready": true, "active": <bool>}
  GET  /v1/model     -> {"model": "facebook/sam3", "revision": ..., "checkpoint_sha256": ...}
  POST /v1/segment   -> multipart (image, text, min_score, max_masks) returning JSON masks
"""

from __future__ import annotations

import argparse
import base64
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import inspect
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import uuid

import numpy as np
from PIL import Image, UnidentifiedImageError

try:
    from ._http_utils import file_sha256, parse_multipart_form, read_bounded_body, send_json
except ImportError:
    from _http_utils import file_sha256, parse_multipart_form, read_bounded_body, send_json

SAM31_MODEL_ID = "facebook/sam3.1"
SAM31_WEIGHT_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
SAM3_LEGACY_MODEL_ID = "facebook/sam3"
SAM3_LEGACY_REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"
SAM3_LEGACY_WEIGHT_SHA256 = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"

MODEL_ID = SAM31_MODEL_ID
REVISION: str | None = None
OFFICIAL_WEIGHT_SHA256 = SAM31_WEIGHT_SHA256
MAX_BYTES = 10 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_BYTES + 64 * 1024
MAX_PIXELS = 4_194_304
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def _decode_png_rgb(raw: bytes) -> Image.Image:
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("image payload must be between 1 and 10485760 bytes")
    try:
        with Image.open(io.BytesIO(raw)) as img:
            if img.width * img.height > MAX_PIXELS:
                raise ValueError("image exceeds pixel limit")
            img.load()
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("invalid image") from exc


def _encode_mask_b64(mask_bool: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray((mask_bool.astype(np.uint8)) * 255).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _accepts_kwarg(fn: object, name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return True
    return any(p.name == name or p.kind == inspect.Parameter.VAR_KEYWORD for p in params)


class _MockSam3Runner:
    def segment(self, image: Image.Image, text: str, min_score: float, max_masks: int) -> list[dict]:
        del text
        if max_masks < 1 or min_score > 0.99:
            return []
        w, h = image.size
        mask = np.zeros((h, w), dtype=bool)
        x0, y0, x1, y1 = w // 4, h // 4, (3 * w) // 4, (3 * h) // 4
        mask[y0:y1, x0:x1] = True
        return [
            {
                "score": 0.92,
                "box_xyxy": [float(x0), float(y0), float(x1), float(y1)],
                "mask_png_base64": _encode_mask_b64(mask),
            }
        ]


class Sam3Runner:
    """Loads standard SAM3 image checkpoints (`sam3.pt`) via `build_sam3_image_model`."""

    def __init__(self, checkpoint: Path, *, device: str = "cuda", sam3_repo: Path | None = None) -> None:
        if sam3_repo is not None and sam3_repo.is_dir():
            repo_str = str(sam3_repo)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        self.device = device
        self.model = build_sam3_image_model(
            checkpoint_path=str(checkpoint),
            load_from_HF=False,
            device=device,
            compile=False,
        )
        self.processor = Sam3Processor(self.model, device=device)

    def segment(self, image: Image.Image, text: str, min_score: float, max_masks: int) -> list[dict]:
        torch = self.torch
        amp_ctx = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if str(self.device).startswith("cuda")
            else torch.cpu.amp.autocast(enabled=False)
        )
        with torch.inference_mode(), amp_ctx:
            state = self.processor.set_image(image)
            self.processor.set_confidence_threshold(min_score)
            out = self.processor.set_text_prompt(prompt=text, state=state)
            scores = out["scores"].float().cpu().numpy()
            boxes = out["boxes"].float().cpu().numpy()
            masks = out["masks"].cpu().numpy()
        order = scores.argsort()[::-1][:max_masks]
        rows: list[dict] = []
        for idx in order:
            mask_bool = masks[idx].squeeze() > 0.5
            rows.append(
                {
                    "score": float(scores[idx]),
                    "box_xyxy": [float(v) for v in boxes[idx].tolist()[:4]],
                    "mask_png_base64": _encode_mask_b64(mask_bool),
                }
            )
        return rows


class Sam31MultiplexRunner:
    """Loads SAM 3.1 multiplex checkpoints (`sam3.1_multiplex.pt`) with zero missing weights."""

    def __init__(
        self,
        checkpoint: Path,
        *,
        device: str = "cuda:0",
        sam3_repo: Path | None = None,
        temp_root: Path | None = None,
    ) -> None:
        if sam3_repo is not None and sam3_repo.is_dir():
            repo_str = str(sam3_repo)
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)
        import torch
        from sam3.model_builder import build_sam3_multiplex_video_predictor

        self.torch = torch
        self.device = str(device)
        self.temp_root = str(temp_root) if temp_root is not None else None
        if self.temp_root:
            Path(self.temp_root).mkdir(parents=True, exist_ok=True)
        if self.device.startswith("cuda"):
            torch.cuda.set_device(self.device)
            if not getattr(torch.Tensor.prod, "_e5prit_nvrtc_safe", False):
                try:
                    torch.tensor([[1, 2]], dtype=torch.long, device=self.device).prod(1)
                except RuntimeError as exc:
                    if "nvrtc" in str(exc).lower() or "gpu-architecture" in str(exc).lower():
                        orig_prod = torch.Tensor.prod

                        def _safe_prod(self_t: Any, *a: Any, **kw: Any) -> Any:
                            try:
                                return orig_prod(self_t, *a, **kw)
                            except RuntimeError as err:
                                if getattr(self_t, "is_cuda", False) and (
                                    "nvrtc" in str(err).lower() or "gpu-architecture" in str(err).lower()
                                ):
                                    return orig_prod(self_t.cpu(), *a, **kw).to(self_t.device)
                                raise

                        _safe_prod._e5prit_nvrtc_safe = True  # type: ignore[attr-defined]
                        torch.Tensor.prod = _safe_prod  # type: ignore[method-assign]

        self.predictor = build_sam3_multiplex_video_predictor(
            checkpoint_path=str(checkpoint),
            use_fa3=False,
            use_rope_real=True,
            compile=False,
            warm_up=False,
            async_loading_frames=False,
        )

    def _close_session(self, sid: str) -> None:
        if hasattr(self.predictor, "close_session"):
            with suppress(Exception):
                self.predictor.close_session(sid)
        all_states = getattr(self.predictor, "_all_inference_states", None)
        if isinstance(all_states, dict):
            session = all_states.pop(sid, None)
            if isinstance(session, dict):
                state = session.get("state")
                if isinstance(state, dict):
                    state.clear()
                session.clear()

    def segment(self, image: Image.Image, text: str, min_score: float, max_masks: int) -> list[dict]:
        torch = self.torch
        sid = uuid.uuid4().hex
        directory = Path(tempfile.mkdtemp(prefix="sam31-", dir=self.temp_root))
        try:
            image.save(directory / "000000.jpg", quality=98, subsampling=0)
            amp_ctx = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.device.startswith("cuda")
                else torch.cpu.amp.autocast(enabled=False)
            )
            if self.device.startswith("cuda"):
                torch.cuda.set_device(self.device)
            with torch.inference_mode(), amp_ctx:
                state = self.predictor.model.init_state(
                    resource_path=str(directory),
                    offload_video_to_cpu=False,
                    async_loading_frames=False,
                )
                now = time.time()
                self.predictor._all_inference_states[sid] = {
                    "state": state,
                    "session_id": sid,
                    "start_time": now,
                    "last_use_time": now,
                }
                call_kwargs: dict[str, object] = {"text": str(text)}
                if _accepts_kwarg(self.predictor.add_prompt, "output_prob_thresh"):
                    call_kwargs["output_prob_thresh"] = float(min_score)
                if (
                    not _accepts_kwarg(self.predictor.add_prompt, "frame_idx")
                    and _accepts_kwarg(self.predictor.add_prompt, "frame_index")
                ):
                    response = self.predictor.add_prompt(session_id=sid, frame_index=0, **call_kwargs)
                else:
                    response = self.predictor.add_prompt(session_id=sid, frame_idx=0, **call_kwargs)
            out = (response or {}).get("outputs", response) or {}
            masks = out.get("out_binary_masks")
            if masks is None:
                return []
            scores = out.get("out_probs")
            scores = () if scores is None else scores
            rows: list[dict] = []
            for idx, raw in enumerate(masks):
                if hasattr(raw, "detach"):
                    raw = raw.detach().float().cpu().numpy()
                mask = np.asarray(raw, dtype=bool)
                if mask.ndim == 3 and mask.shape[0] == 1:
                    mask = mask[0]
                score = float(scores[idx]) if idx < len(scores) else 1.0
                if mask.ndim != 2 or not mask.any() or not np.isfinite(score) or score < float(min_score):
                    continue
                ys, xs = np.nonzero(mask)
                rows.append(
                    {
                        "score": score,
                        "box_xyxy": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
                        "mask_png_base64": _encode_mask_b64(mask),
                    }
                )
            rows.sort(key=lambda item: item["score"], reverse=True)
            return rows[: max(0, int(max_masks))]
        finally:
            self._close_session(sid)
            shutil.rmtree(directory, ignore_errors=True)


def create_server(
    host: str,
    port: int,
    *,
    runner: object,
    checkpoint_sha256: str,
    model_id: str = MODEL_ID,
    revision: str | None = REVISION,
    backend: str = "multiplex",
    queue_seconds: float = 60.0,
    mock: bool = False,
) -> ThreadingHTTPServer:
    lock = threading.Lock()
    meta = {
        "model": model_id,
        "revision": revision,
        "backend": backend,
        "checkpoint_sha256": checkpoint_sha256,
        "mock": bool(mock),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            del format, args

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/health/ready":
                send_json(self, 200, {"ready": True, "active": lock.locked()})
                return
            if path == "/v1/model":
                send_json(self, 200, meta)
                return
            send_json(self, 404, {"error": "not_found"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path != "/v1/segment":
                send_json(self, 404, {"error": "not_found"})
                return
            try:
                body = read_bounded_body(self, MAX_REQUEST_BYTES)
                fields, files = parse_multipart_form(self.headers.get("Content-Type", ""), body)
            except OverflowError as exc:
                send_json(self, 413, {"error": str(exc)})
                return
            except ValueError as exc:
                send_json(self, 422, {"error": str(exc)})
                return

            text = str(fields.get("text", "")).strip()
            try:
                min_score = float(fields.get("min_score", "0.5"))
                max_masks = int(fields.get("max_masks", "16"))
            except ValueError:
                send_json(self, 422, {"error": "invalid segmentation parameters"})
                return
            if (
                not text
                or len(text) > 256
                or not 0.0 <= min_score <= 1.0
                or not 1 <= max_masks <= 32
                or "image" not in files
            ):
                send_json(self, 422, {"error": "invalid segmentation parameters"})
                return
            try:
                rgb = _decode_png_rgb(files["image"])
            except ValueError as exc:
                send_json(self, 422, {"error": str(exc)})
                return
            if not lock.acquire(timeout=queue_seconds):
                rgb.close()
                send_json(self, 429, {"error": "service busy"})
                return
            try:
                t0 = time.monotonic()
                masks = runner.segment(rgb, text, min_score, max_masks)  # type: ignore[attr-defined]
                send_json(
                    self,
                    200,
                    {
                        "width": rgb.width,
                        "height": rgb.height,
                        "text": text,
                        "masks": masks,
                        "elapsed_seconds": time.monotonic() - t0,
                        "checkpoint_sha256": checkpoint_sha256,
                    },
                )
            except Exception as exc:  # noqa: BLE001
                send_json(self, 500, {"error": f"{type(exc).__name__}: {exc}"})
            finally:
                rgb.close()
                lock.release()

    return ThreadingHTTPServer((host, int(port)), Handler)


def main() -> int:
    parser = argparse.ArgumentParser(description="SAM3 / SAM3.1 loopback segmentation service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("SAM3_PORT", "8035")))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--sam3-repo", type=Path, default=None)
    parser.add_argument("--backend", choices=("auto", "image", "multiplex"), default="auto")
    parser.add_argument("--temp-root", type=Path, default=(Path(os.environ["SAM3_TEMP_ROOT"]) if os.environ.get("SAM3_TEMP_ROOT") else None))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--expected-sha256", default=os.environ.get("SAM3_EXPECTED_SHA256", ""))
    parser.add_argument("--skip-sha256", action="store_true")
    parser.add_argument("--no-prewarm", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    if args.mock:
        runner: object = _MockSam3Runner()
        backend = "image" if args.backend == "image" else "multiplex"
        if backend == "multiplex":
            model_id = SAM31_MODEL_ID
            revision = None
            digest = SAM31_WEIGHT_SHA256
        else:
            model_id = SAM3_LEGACY_MODEL_ID
            revision = SAM3_LEGACY_REVISION
            digest = SAM3_LEGACY_WEIGHT_SHA256
    else:
        ckpt_raw = args.checkpoint or (Path(os.environ["SAM3_CHECKPOINT"]) if os.environ.get("SAM3_CHECKPOINT") else None)
        if ckpt_raw is None or not ckpt_raw.is_file():
            raise SystemExit("Set --checkpoint or SAM3_CHECKPOINT to the SAM3 checkpoint file.")
        name_low = ckpt_raw.name.lower()
        backend = args.backend
        if backend == "auto":
            backend = "multiplex" if ("multiplex" in name_low or "sam3.1" in name_low) else "image"
        if backend == "multiplex":
            model_id = SAM31_MODEL_ID
            revision = None
            default_sha = SAM31_WEIGHT_SHA256
        else:
            model_id = SAM3_LEGACY_MODEL_ID
            revision = SAM3_LEGACY_REVISION
            default_sha = SAM3_LEGACY_WEIGHT_SHA256
        digest = "unverified" if args.skip_sha256 else file_sha256(ckpt_raw)
        expected = args.expected_sha256 or default_sha
        if not args.skip_sha256 and expected and digest != expected:
            raise SystemExit(f"SAM3 checksum mismatch: got {digest}, expected {expected}")
        repo_raw = args.sam3_repo or (Path(os.environ["SAM3_REPO"]) if os.environ.get("SAM3_REPO") else None)
        if backend == "multiplex":
            runner = Sam31MultiplexRunner(ckpt_raw, device=args.device, sam3_repo=repo_raw, temp_root=args.temp_root)
        else:
            runner = Sam3Runner(ckpt_raw, device=args.device, sam3_repo=repo_raw)
        if not args.no_prewarm:
            blank = Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))
            runner.segment(blank, "object", 0.5, 4)  # type: ignore[attr-defined]
        print(f"[sam3_service] backend={backend} loaded={ckpt_raw.name}", flush=True)

    with create_server(
        args.host,
        args.port,
        runner=runner,
        checkpoint_sha256=digest,
        model_id=model_id,
        revision=revision,
        backend=backend,
        mock=args.mock,
    ) as server:
        print(f"[sam3_service] listening on http://{args.host}:{server.server_port} (mock={args.mock})", flush=True)
        server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
