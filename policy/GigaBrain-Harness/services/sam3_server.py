"""The policy's mask maker: a SAM3 model held on a single GPU and served over local HTTP.  PolicyHost
(RAASC/server/sam3_service.py) launches and stops it; it can also be started by hand and named in sam3_url.

Clients talk to it over loopback HTTP only, sending and receiving JSON; the standard library's ThreadingHTTPServer
does the serving.  Each connection gets a thread of its own, yet every piece of GPU work queues for one dedicated
worker thread and runs strictly in arrival order; two clients never see each other's results, and the CUDA libraries
keep a single set of handles.

Endpoints:
  /image    POST  a picture as exactly one of png_b64, jpeg_b64, or rgb_b64 (raw bytes) together with "shape": [h, w];
                  answers image_id, cached, h, w, ms
  /segment  POST  image_id and one prompt: text ("red cup"), points [[x, y], ...] with labels [1, 0, ...], a box
                  [x0, y0, x1, y1], or points plus a box; every prompt may add max_masks (default 8, null: no cap) and
                  min_score (default 0.0); answers masks (score, box, area, png_b64 each), kind, h, w, ms, wait_ms
  /health   GET   ok, gpu, mem_mb, images_cached, requests and more counters

Rules of the interface:
  - x counts columns and y counts rows, both from the picture's top-left pixel.  Boxes go in as [x0, y0, x1, y1] in
    pixels; the box reported with a mask names its outermost set column and row on each side, both ends included.
  - Clients can hash a picture themselves before uploading it: image_id is the sha256 hex of b"<h>x<w>:" and then the
    raw RGB bytes.
  - Every mask comes back as a full-size 1-bit PNG.
  - A text prompt returns every instance it matches, ranked by score.
  - For points, a box, or both, the masks are SAM's alternatives for a single object, highest score first.  One lone
    click yields three alternatives (whole, part, smaller part, say); with more points or a box SAM gives one mask, the
    right call when the prompt is clear.  Clients may decide this themselves through a boolean "multimask".
  - A mask with no pixels set, or scoring under min_score, is dropped; "masks" may be empty, for instance for a box
    drawn on empty table.
  - Failures answer {"error": ...}: 400 malformed request; 404 unknown path, or "unknown image" (upload the picture
    again); 405 or 501 wrong method; 411 or 413 body framing or size; 500; 503 when the GPU ran out of memory (retry) or
    a CUDA fault broke the service (restart it).

Memory: Linear and Conv weights of both encoders (image and text) are held as bfloat16.  Autocast casts those layers to
bf16 each time they run, so storing them pre-rounded saves 1.4 GB and changes no bit of any mask or score.  Only a
prompt's token ids cross to the host, where the 200 MB embedding table stays; the looked-up rows return as exact
copies.  A cached picture retains just the ViT trunk output (1024x72x72 bf16 = 10 MB, in a 16 MB pinned host
block), not SAM3's complete 170 MB GPU feature state; each request moves it back (below 1 ms) and reruns the light FPN
neck (a few ms), reproducing the features exactly, so caching takes no GPU memory and GPU use stays flat once warm.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import contextlib
import ctypes
import functools
import gc
import hashlib
import io
import itertools
import json
import math
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import warnings
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

DEFAULT_PORT = 18300  #: the service's default TCP port (any free port works)
DEFAULT_CHECKPOINT = str(Path(__file__).resolve().parents[1] / "checkpoints" / "sam3.pt")
SIDES = (8, 4096)  #: least and most pixels of a picture's side
MOST_POINTS, LONGEST_TEXT = 64, 300
MB = 2 ** 20
UPSAMPLE_PIXELS = 16 << 20  #: masks upsampled at once (~64 MB)
NO_DELAY = (socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  #: headers and body go out separately: Nagle and delayed ACK would add 40 ms


def picture_key(rgb: np.ndarray) -> str:
    """Hex sha256 over a size prefix and the pixel bytes of an RGB uint8 picture; segmenter.py derives it identically."""
    digest = hashlib.sha256()
    for part in (b"%dx%d:" % rgb.shape[:2], memoryview(np.ascontiguousarray(rgb)).cast("B")):
        digest.update(part)
    return digest.hexdigest()


STAMP = "%Y-%m-%d %H:%M:%S"  #: log line prefix (local time)


def log(text: str) -> None:
    """One stamped line on stderr, flushed at once."""
    stream, line = sys.stderr, "%s %s\n" % (time.strftime(STAMP), text)
    stream.write(line)
    stream.flush()


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        Exception.__init__(self, message)
        vars(self).update(status=status, message=message)


def bad(message: str) -> HttpError:
    return HttpError(400, message)


# -- host memory -------------------------------------------------------------------------------------
def _status_words(text: str, name: str) -> list[str] | None:
    """The first line of a /proc status text that begins with name, split at white space; None when no line does."""
    for line in text.splitlines():
        if line.startswith(name):
            return line.split()
    return None


def resident_mb() -> int | None:
    """VmRSS of this process in MB, or None when /proc does not say."""
    try:
        words = _status_words(Path("/proc/self/status").read_text(), "VmRSS:")
        return None if words is None else int(words[1]) // 1024
    except (OSError, ValueError):
        return None


def give_back_heap() -> None:
    """Collect garbage, then let glibc release free heap pages, above all those of the model copy built on the CPU."""
    gc.collect()
    with contextlib.suppress(OSError, AttributeError):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


# -- the model ---------------------------------------------------------------------------------------
class TrunkTap(nn.Module):
    """Wrapper round the ViT trunk: records what the trunk returns, or replays an earlier result without running it."""

    keep = False  #: while set, forward() keeps the trunk's result in kept
    kept = instead = None  #: instead, when set, is returned in place of running the trunk

    @classmethod
    def around(cls, vision: nn.Module) -> "TrunkTap":
        """Put a tap in place of vision.trunk (it becomes the tap's own child module) and hand it back."""
        tap = cls()
        tap.trunk, vision.trunk = vision.trunk, tap
        return tap

    def forward(self, x):
        replay = self.instead
        return self._ran(x) if replay is None else replay

    def _ran(self, x):
        """The trunk's own result, also left in kept while recording."""
        result = self.trunk(x)
        if not self.keep:
            return result
        self.kept = result
        return self.kept

    @contextlib.contextmanager
    def recording(self):
        """While inside, the trunk's result stays in .kept; both are reset on the way out."""
        self.keep = True
        try:
            yield
        finally:
            self.keep, self.kept = False, None

    @contextlib.contextmanager
    def replaying(self, outputs: list):
        """While inside, the trunk is skipped and outputs is what it returns."""
        self.instead = outputs
        try:
            yield
        finally:
            self.instead = None


class HostEmbedding(nn.Module):
    """Token lookup whose table never leaves host memory; just the selected rows travel to the device of the ids."""

    table: torch.Tensor  #: a plain attribute, not a buffer: model.to() leaves it on the host

    @classmethod
    def install(cls, encoder: nn.Module) -> None:
        """Swap the encoder's token_embedding for one of these, holding the same weights."""
        lookup = cls()
        vars(lookup)["table"] = encoder.token_embedding.weight.detach().cpu()  # what plain attribute assignment would do
        encoder.token_embedding = lookup

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return _rows_back(self.table, ids)


def _rows_back(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Pick the rows on the host, then move just them to where ids live."""
    home, on_host = ids.device, ids.cpu()
    return F.embedding(on_host, table).to(home)


def _weights_of(module: nn.Module):
    """Names of the weights that only ever run under bf16 autocast."""
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
        return "weight", "bias"
    if isinstance(module, nn.MultiheadAttention):
        return "in_proj_weight", "in_proj_bias"  # its out_proj is a Linear
    return ()


def _fp32_weights(model: nn.Module):
    """Each fp32 weight of the two encoders, checked only when reached, so a weight two modules share comes once."""
    backbone = model.backbone
    modules = itertools.chain(backbone.vision_backbone.modules(), backbone.language_backbone.modules())
    for module, names in ((m, _weights_of(m)) for m in modules):
        found = [getattr(module, name, None) for name in names]
        yield from (w for w in found if w is not None and w.dtype == torch.float32)


def _halved(weight) -> int:
    weight.data = weight.data.to(torch.bfloat16)
    return weight.numel()


def store_in_bf16(model: nn.Module) -> int:
    """Turn the fp32 Linear/Conv weights of both encoders into bf16 in place; returns how many values were turned."""
    return sum(map(_halved, _fp32_weights(model)))


@dataclass
class Encoded:
    """What the cache holds per picture: the trunk output tensors, plus height and width."""

    trunk: list
    h: int
    w: int

    @classmethod
    def kept_from(cls, outputs: list, size: tuple) -> "Encoded":
        """The trunk outputs as bf16 copies in page-locked host memory.  Each copy keeps its source's strides: the trunk
        hands out a channels-last view, and with any other layout the neck's convolutions would come out a little different."""
        copies = []
        for t in outputs:
            low = t.to(torch.bfloat16)
            host = torch.empty_strided(low.size(), low.stride(), dtype=low.dtype, pin_memory=True)
            copies.append(host.copy_(low))  # copy_ waits for the GPU and returns its target
            del low, host  # the bf16 temporary goes before the next one is made
        return cls(copies, *size)

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.trunk)


Found = list[tuple[np.ndarray, float]]  #: (bool HxW mask, score), best first


def _holding_lock(method):
    """Run the method with the instance's lock held."""
    @functools.wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


class LeastRecent:
    """A dictionary that forgets the least recently used entries beyond its capacity."""

    def __init__(self, capacity: int):
        self.capacity, self.forgotten = capacity, 0
        self._items: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    @_holding_lock
    def get(self, key):
        try:
            value = self._items[key]
        except KeyError:
            return None
        self._items.move_to_end(key)  # now the newest
        return value

    @_holding_lock
    def put(self, key, value) -> None:
        """Insert as the newest entry; then the oldest go until the capacity holds."""
        self._items.pop(key, None)
        self._items[key] = value
        self._drop_oldest(len(self._items) - self.capacity)

    def _drop_oldest(self, count: int) -> None:
        """Forget count entries from the old end; the caller holds the lock."""
        items = self._items
        for _ in range(count):
            items.popitem(last=False)
            self.forgotten += 1

    @_holding_lock
    def clear(self) -> None:
        self._items.clear()

    @_holding_lock
    def values(self) -> list:
        return list(self._items.values())


def _sam3_on_cpu(checkpoint: str):
    """(model, interpolate, Sam3Processor), imported quietly; the model is built on the CPU, so the fp32 copy of the
    converted weights never reaches the GPU."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from sam3.model.data_misc import interpolate
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        model = build_sam3_image_model(device="cpu", checkpoint_path=checkpoint, load_from_HF=False, enable_inst_interactivity=True)
    return model, interpolate, Sam3Processor


def _array_or_none(values, kind):
    return None if values is None else np.asarray(values, dtype=kind)


def _ranked(masks, scores, picture: Encoded, max_masks: int | None, min_score: float) -> Found:
    """SAM's candidates as (bool mask, score) pairs: best first (ties keep SAM's order), min_score and max_masks applied."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    masks = np.asarray(masks).reshape(len(scores), picture.h, picture.w) > 0
    kept = [k for k in np.argsort(-scores, kind="stable") if scores[k] >= min_score][:max_masks]
    return [(masks[k], float(scores[k])) for k in kept]


def _loaded_for_gpu(checkpoint: str, fp32_weights: bool):
    """(model on the GPU in eval mode, interpolate, Sam3Processor, values turned to bf16): TF32 allowed, the encoders' weights
    stored in bf16 unless fp32_weights, the token table kept on the host."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    model, interpolate, processor = _sam3_on_cpu(checkpoint)
    converted = 0 if fp32_weights else store_in_bf16(model)
    HostEmbedding.install(model.backbone.language_backbone.encoder)
    return model.to("cuda").eval(), interpolate, processor, converted  # to() and eval() return the model itself


def _instance_scores(out: dict) -> torch.Tensor:
    """Per query: its score times the presence score, as Sam3Processor computes it."""
    presence = out["presence_logit_dec"].sigmoid().unsqueeze(1)
    return (out["pred_logits"].sigmoid() * presence).squeeze(-1)[0]


def _best_order(scores: torch.Tensor, min_score: float, limit: int | None) -> torch.Tensor:
    """Query indices by falling score (ties in query order), those under min_score dropped, at most limit of them."""
    ranked, order = torch.sort(scores, descending=True, stable=True)
    passing = ranked >= min_score
    return order[passing][:limit]


TEXT_PARTS = ("language_features", "language_mask")  #: what is kept of forward_text's output


def _warm_up_picture() -> np.ndarray:
    """640x480: a grey ramp from left to right with a red rectangle in the middle."""
    ramp = np.linspace(40, 200, 640).astype(np.uint8)
    rgb = np.tile(ramp[:, None], (480, 1, 3))
    rgb[180:300, 250:390] = (200, 30, 30)
    return rgb


class Engine:
    """Owns SAM3 on device 0 of the visible GPUs; nothing but the service's GPU thread may call it."""

    def __init__(self, checkpoint: str, *, fp32_weights: bool = False, text_cache: int = 128):
        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device is visible")
        model, self.interpolate, make_processor, self.bf16_values = _loaded_for_gpu(checkpoint, fp32_weights)
        self.model, self.tap = model, TrunkTap.around(model.backbone.vision_backbone)
        self.processor = make_processor(model, device="cuda", confidence_threshold=0.0)
        self.gpu_name = torch.cuda.get_device_name(0)
        self._blank, self._texts = {}, LeastRecent(max(0, text_cache))  # blank pictures by (h, w); text features by prompt

    @staticmethod
    def _autocast():
        # no weight-cast cache: it would keep bf16 copies of fp32 weights alive (600 MB)
        options = {"dtype": torch.bfloat16, "cache_enabled": False}
        return torch.autocast("cuda", **options)

    # -- pictures
    @contextlib.contextmanager
    def _recorded(self):
        """Inference mode, bf16 autocast and a recording tap, entered in that order; gives the tap."""
        with torch.inference_mode(), self._autocast(), self.tap.recording():
            yield self.tap

    def encode(self, rgb: np.ndarray) -> Encoded:
        with self._recorded() as tap:
            self.processor.set_image(Image.fromarray(rgb))  # only the trunk's output is kept
            return Encoded.kept_from(tap.kept, rgb.shape[:2])

    def _blank_of(self, size: tuple[int, int]) -> torch.Tensor:
        """A black picture of this size on the GPU, made once per size: the trunk is replayed, not run, so only the size counts."""
        blank = self._blank.get(size)
        if blank is None:
            blank = self._blank[size] = torch.zeros((3, *size), dtype=torch.uint8, device="cuda")
        return blank

    def _features(self, picture: Encoded) -> dict:
        """Rebuild SAM3's feature state from the stored trunk output; the caller holds inference mode and autocast."""
        blank = self._blank_of((picture.h, picture.w))
        with self.tap.replaying([t.to("cuda", non_blocking=True) for t in picture.trunk]):
            return self.processor.set_image(blank)

    # -- prompts
    def _text_features(self, text: str) -> dict:
        known = self._texts.get(text)
        return self._encode_text(text) if known is None else known

    def _encode_text(self, text: str) -> dict:
        """Run the text encoder on one prompt and cache the parts the grounding step reads."""
        out = self.model.backbone.forward_text([text], device="cuda")
        features = {name: out[name] for name in TEXT_PARTS}
        self._texts.put(text, features)
        return features

    def _grounded(self, picture: Encoded, text: str) -> dict:
        """SAM3's grounding output for a text prompt on a cached picture; the caller holds inference mode and autocast."""
        features = {**self._features(picture)["backbone_out"], **self._text_features(text)}
        return self.model.forward_grounding(backbone_out=features, find_input=self.processor.find_stage,
                                            geometric_prompt=self.model._get_dummy_prompt(), find_target=None)

    def by_text(self, picture: Encoded, text: str, max_masks: int, min_score: float) -> Found:
        with torch.inference_mode(), self._autocast():
            out = self._grounded(picture, text)
            scores = _instance_scores(out)
            order = _best_order(scores, min_score, max_masks)
            if order.numel() == 0:
                return []
            masks = self._upsampled(out["pred_masks"][0, order].unsqueeze(1), picture)
            return list(zip(masks, scores[order].float().cpu().tolist()))

    def _upsampled(self, logits, picture: Encoded) -> np.ndarray:
        size = picture.h, picture.w
        chunk = max(1, UPSAMPLE_PIXELS // (picture.h * picture.w))
        return np.concatenate([
            (self.interpolate(logits[k:k + chunk], size, mode="bilinear", align_corners=False).sigmoid() > 0.5)[:, 0].cpu().numpy()
            for k in range(0, len(logits), chunk)])

    def by_prompt(self, picture: Encoded, points, labels, box, multimask: bool, max_masks: int, min_score: float) -> Found:
        clicks = {"point_coords": _array_or_none(points, np.float32),
                  "point_labels": None if points is None else _array_or_none(labels, np.int64)}
        corners = _array_or_none(box, np.float32)
        with torch.inference_mode(), self._autocast():
            masks, scores, _ = self.model.predict_inst(self._features(picture), **clicks, box=corners, multimask_output=multimask)
        return _ranked(masks, scores, picture, max_masks, min_score)

    # -- memory
    def warm_up(self) -> None:
        """Push one picture and every prompt kind through the model, so the first real request pays no kernel-building time."""
        picture = self.encode(_warm_up_picture())
        self.by_text(picture, "red square", 2, 0.0)
        clicks = (([[320, 240]], [1], None, True), ([[320, 240], [100, 100]], [1, 0], [240, 170, 400, 310], False))
        for points, labels, box, several in clicks:
            self.by_prompt(picture, points, labels, box, several, 3, 0.0)
        self._texts.clear()

    @staticmethod
    def memory() -> dict:
        cuda = torch.cuda
        readings = {"torch_alloc_mb": cuda.memory_allocated, "torch_reserved_mb": cuda.memory_reserved, "torch_peak_mb": cuda.max_memory_allocated}
        return {name: round(read() / MB) for name, read in readings.items()}

    @staticmethod
    def trim(slack_mb: float) -> None:
        """Give cached blocks back once reserved-but-unallocated memory goes past slack_mb."""
        if _pool_slack() > slack_mb * MB:
            _give_back_pool()


def _pool_slack() -> int:
    """Bytes the caching allocator holds but has not handed out."""
    reserved = torch.cuda.memory_reserved()
    return reserved - torch.cuda.memory_allocated()


def _give_back_pool() -> None:
    torch.cuda.empty_cache()


# -- requests ----------------------------------------------------------------------------------------
def check_size(w: int, h: int) -> None:
    if not all(SIDES[0] <= v <= SIDES[1] for v in (w, h)):
        raise bad(f"picture size {w}x{h} is outside {SIDES[0]}..{SIDES[1]} pixels")


def decode_picture(body: dict) -> np.ndarray:
    given = [key for key in ("png_b64", "jpeg_b64", "rgb_b64") if key in body]
    if len(given) != 1:
        raise bad("give the picture as exactly one of png_b64, jpeg_b64 or rgb_b64 (with shape)")
    key, data = given[0], body[given[0]]
    if not isinstance(data, str) or not data:
        raise bad(f"{key} must be a non-empty base64 string")
    try:
        raw = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        raise bad(f"{key} does not decode as base64") from None
    return _raw_picture(raw, body.get("shape")) if key == "rgb_b64" else _image_file(raw)


def _raw_picture(raw: bytes, shape) -> np.ndarray:
    """H x W x 3 uint8 bytes: no PNG encoding or decoding."""
    whole = isinstance(shape, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in shape)
    if not whole or len(shape) not in (2, 3) or shape[2:] not in ([], [3]):
        raise bad('rgb_b64 needs "shape": [h, w]')
    h, w = shape[:2]
    check_size(w, h)
    if len(raw) != h * w * 3:
        raise bad(f"rgb_b64 holds {len(raw)} bytes; a {w}x{h} RGB picture has {h * w * 3}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)


def _image_file(raw: bytes) -> np.ndarray:
    try:
        with Image.open(io.BytesIO(raw)) as image:
            check_size(*image.size)
            return np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))
    except HttpError:
        raise
    except Exception as exc:  # noqa: BLE001 - any decoder failure is a bad picture
        raise bad(f"cannot decode the picture: {exc}") from None


def _finite(value) -> bool:
    """A JSON number (not a bool) that is neither infinite nor NaN."""
    plain = isinstance(value, (int, float)) and not isinstance(value, bool)
    return plain and math.isfinite(value)


def number(value: Any, what: str) -> float:
    if not _finite(value):
        raise bad(f"{what} must be a finite number, got {value!r}")
    return float(value)


@dataclass
class Prompt:
    max_masks: int
    min_score: float
    multimask: bool | None = None
    text: str | None = None
    points: list | None = None
    labels: list | None = None
    box: list | None = None

    @property
    def kind(self) -> str:
        return "text" if self.text is not None else "+".join(name for name in ("points", "box") if getattr(self, name) is not None)

    @classmethod
    def read(cls, body: dict) -> "Prompt":
        max_masks, multimask = body.get("max_masks", 8), body.get("multimask")
        # null: no cap, every instance at or above min_score (the model's own query count bounds it)
        if max_masks is not None and (isinstance(max_masks, bool) or not isinstance(max_masks, int) or not 1 <= max_masks <= 64):
            raise bad("max_masks must be an integer from 1 to 64, or null for all")
        prompt = cls(max_masks, number(body.get("min_score", 0.0), "min_score"), multimask)
        if not 0.0 <= prompt.min_score <= 1.0:
            raise bad("min_score has to lie in [0, 1]")
        if multimask is not None and not isinstance(multimask, bool):
            raise bad("multimask must be true, false or left out")
        text, points, labels, box = (body.get(key) for key in ("text", "points", "labels", "box"))
        if text is not None:
            if not points is labels is box is None:
                raise bad("text cannot be combined with points or box")
            prompt.text, prompt.multimask = _read_text(text), None
            return prompt
        if points is None and box is None:
            raise bad("nothing to segment: send text, points (with labels) or a box")
        if points is not None:
            prompt.points = _read_points(points)
            prompt.labels = _read_labels(labels, len(points), box is not None)
        elif labels is not None:
            raise bad("labels were given without points")
        if box is not None:
            prompt.box = _read_box(box)
        return prompt

    def fit_to(self, picture: Encoded) -> None:
        """Refuse points outside the picture (usually swapped row and column) and clip the box."""
        w, h = picture.w, picture.h
        stray = _first_outside(self.points or (), w, h)
        if stray is not None:
            raise bad(f"no pixel ({stray[0]:g}, {stray[1]:g}) in the {w}x{h} picture; give points as (x=column, y=row)")
        if self.box is not None:
            self.box = _clipped_box(self.box, w, h)

    def several(self) -> bool:
        """Whether SAM is asked for several candidates: a lone click is ambiguous, more points or a box are not."""
        return (self.kind == "points" and len(self.points) == 1) if self.multimask is None else self.multimask


def _first_outside(points, w: int, h: int) -> tuple | None:
    """The first (x, y) that is no pixel of a w x h picture, or None."""
    for x, y in points:
        if not (0 <= x < w and 0 <= y < h):
            return x, y
    return None


def _clipped_box(box: list, w: int, h: int) -> list[float]:
    """box cut down to a w x h picture; refused when it lies wholly outside."""
    x0, y0, x1, y1 = box
    if x1 < 0 or y1 < 0 or x0 >= w or y0 >= h:
        raise bad(f"box {box} misses the {w}x{h} picture entirely")
    return [max(0.0, x0), max(0.0, y0), min(w - 1.0, x1), min(h - 1.0, y1)]


def _read_text(text) -> str:
    if not isinstance(text, str) or not text.strip():
        raise bad("send text as a string with at least one character")
    if len(text) > LONGEST_TEXT:
        raise bad(f"text is longer than {LONGEST_TEXT} characters")
    return text.strip()


def _read_points(points) -> list[list[float]]:
    if not isinstance(points, list) or not 1 <= len(points) <= MOST_POINTS:
        raise bad(f"send between 1 and {MOST_POINTS} points, each an [x, y] pair")
    pairs = []
    for point in points:
        if not isinstance(point, list) or len(point) != 2:
            raise bad(f"a point is an [x, y] pair, not {point!r}")
        pairs.append([number(value, f"point {axis}") for value, axis in zip(point, "xy")])
    return pairs


def _read_labels(labels, count: int, boxed: bool) -> list[int]:
    labels = [1] * count if labels is None else labels
    if not isinstance(labels, list) or len(labels) != count or any(v not in (0, 1) for v in labels):
        raise bad("labels needs one entry per point: 1 marks a point on the object, 0 a point off it")
    if not boxed and 1 not in labels:
        raise bad("at least one point must be positive (label 1) when there is no box")
    return [int(v) for v in labels]


def _read_box(box) -> list[float]:
    if not isinstance(box, list) or len(box) != 4:
        raise bad("a box is given by four numbers, [x0, y0, x1, y1]")
    x0, y0, x1, y1 = box = [number(v, "box coordinate") for v in box]
    if x1 <= x0 or y1 <= y0:
        raise bad("box must have x1 > x0 and y1 > y0")
    return box


def _inclusive_box(mask: np.ndarray) -> list[int]:
    """[first column, first row, last column, last row] holding any set pixel."""
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return [int(columns[0]), int(rows[0]), int(columns[-1]), int(rows[-1])]


def _png_b64(mask: np.ndarray) -> str:
    with io.BytesIO() as png:
        Image.fromarray(mask).save(png, format="PNG")  # a bool array saves as a 1-bit PNG
        return base64.b64encode(png.getvalue()).decode("ascii")


def mask_answer(mask: np.ndarray, score: float) -> dict:
    box = _inclusive_box(mask)
    return {"score": round(score, 4), "box": box, "area": int(mask.sum()), "png_b64": _png_b64(mask)}


CUDA_FAULTS = ("CUDA error", "illegal memory access", "device-side assert")  #: words of the faults that end the process


def breaks_cuda(exc: BaseException) -> bool:
    """True for CUDA faults after which the process cannot go on; running out of memory is not one of them."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return False
    text = str(exc)
    return any(words in text for words in CUDA_FAULTS)


def _ms_since(began: float) -> float:
    """Milliseconds from began to now, by perf_counter."""
    gone = time.perf_counter() - began
    return gone * 1000


COUNTED = ("image", "image_encoded", "segment", "health", "errors")  #: the request counters /health reports
SMI_QUERY = ("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")


def _gpu_thread() -> ThreadPoolExecutor:
    # the one thread that touches the GPU: every thread using CUDA would get its own library handles
    return ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")


def _smi_rows(listing: str):
    """The two cells (pid, used MB) of each line of nvidia-smi's csv listing that has exactly two."""
    for line in listing.splitlines():
        cells = [cell.strip() for cell in line.split(",")]
        if len(cells) == 2:
            yield cells


def _image_answer(key: str, size: tuple, cached: bool, ms: float) -> tuple[dict, str]:
    """The /image answer and its log note."""
    h, w = size
    note = f"{key[:10]} {w}x{h} {'cached' if cached else 'encoded'}"
    return {"image_id": key, "cached": cached, "h": h, "w": w, "ms": round(ms, 1)}, note


class Service:
    """Answers the requests; each answer comes with a note for the log."""

    broken: str | None = None  #: set after a CUDA failure; the process must be restarted
    _gpu_ms = 0.0  #: time spent on the GPU thread
    _smi: tuple[float, int | None] = (0.0, None)  #: (when, MB) of the last nvidia-smi reading

    def __init__(self, engine: Engine, cache_images: int, slack_mb: float, checkpoint: str):
        self.engine, self.slack_mb, self.checkpoint = engine, slack_mb, checkpoint
        self.pictures, self.gpu = LeastRecent(max(1, cache_images)), _gpu_thread()
        self.started = time.time()
        self._lock, self._counts = threading.Lock(), Counter(dict.fromkeys(COUNTED, 0))

    @_holding_lock
    def count(self, key: str) -> None:
        self._counts[key] += 1

    def _broken_text(self) -> str:
        return f"service is broken ({self.broken}); restart it"

    def _on_gpu(self, work, *args):
        """Run work(*args) on the GPU thread; gives back its result together with the ms it spent queued."""
        if self.broken:
            raise HttpError(503, self._broken_text())
        return self.gpu.submit(self._timed, time.perf_counter(), work, args).result()

    def _after_turn(self, began: float) -> None:
        """Trim the allocator and book the GPU time since began; runs whether or not the work failed."""
        self.engine.trim(self.slack_mb)
        self._book(_ms_since(began))

    @_holding_lock
    def _book(self, ms: float) -> None:
        self._gpu_ms += ms

    def _timed(self, asked: float, work, args: tuple):
        """Runs on the GPU thread: work(*args) paired with how long the job sat in the queue, in ms."""
        began = time.perf_counter()
        try:
            return work(*args), (began - asked) * 1000
        finally:
            self._after_turn(began)

    def _encode(self, key: str, rgb: np.ndarray) -> None:
        pictures = self.pictures
        if pictures.get(key) is not None:
            return  # another client sent it meanwhile
        encoded = self.engine.encode(rgb)
        pictures.put(key, encoded)
        self.count("image_encoded")

    def post_image(self, body: dict) -> tuple[dict, str]:
        began = time.perf_counter()
        rgb = decode_picture(body)
        key = picture_key(rgb)
        cached = self.pictures.get(key) is not None
        if not cached:
            self._on_gpu(self._encode, key, rgb)
        return _image_answer(key, rgb.shape[:2], cached, _ms_since(began))

    def _found(self, picture: Encoded, prompt: Prompt) -> tuple[Found, float]:
        """(masks and scores, ms waited) for the prompt, from the GPU thread."""
        limits = prompt.max_masks, prompt.min_score
        if prompt.kind == "text":
            return self._on_gpu(self.engine.by_text, picture, prompt.text, *limits)
        return self._on_gpu(self.engine.by_prompt, picture, prompt.points, prompt.labels, prompt.box, prompt.several(), *limits)

    def post_segment(self, body: dict) -> tuple[dict, str]:
        began = time.perf_counter()
        key = body.get("image_id")
        if not isinstance(key, str) or not key:
            raise bad("image_id must be the string that /image returned")
        prompt = Prompt.read(body)
        picture = self.pictures.get(key)
        if picture is None:
            raise HttpError(404, "unknown image")
        prompt.fit_to(picture)
        found, waited = self._found(picture, prompt)
        masks = [mask_answer(mask, score) for mask, score in found if mask.any()]
        answer = {"masks": masks, "kind": prompt.kind, "h": picture.h, "w": picture.w, "ms": round(_ms_since(began), 1),
                  "wait_ms": round(waited, 1)}
        top = f" top {masks[0]['score']:.3f}" if masks else ""
        return answer, f"{key[:10]} {prompt.kind if prompt.text is None else repr(prompt.text)} -> {len(masks)} masks{top}"

    def process_mb(self) -> int | None:
        """GPU memory of this process, CUDA context included, as nvidia-smi reports it; asked again after 5 s at the soonest."""
        asked, value = self._smi
        if time.time() - asked >= 5.0:
            self._smi = time.time(), self._ask_smi()
            value = self._smi[1]
        return value

    @staticmethod
    def _ask_smi() -> int | None:
        """MB that nvidia-smi lists for this pid (its last line for it), or None."""
        try:
            listing = subprocess.run(list(SMI_QUERY), capture_output=True, text=True, timeout=10).stdout
            used = [int(memory) for pid, memory in _smi_rows(listing) if pid == str(os.getpid())]
        except (OSError, subprocess.SubprocessError, ValueError):
            return None
        return used[-1] if used else None

    def _cache_figures(self) -> dict:
        pictures = self.pictures
        cached = pictures.values()
        held = sum(p.nbytes for p in cached)
        return dict(images_cached=len(cached), cache_capacity=pictures.capacity, cache_mb=round(held / MB, 1),
                    images_evicted=pictures.forgotten)

    def _identity(self) -> dict:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        return dict(ok=self.broken is None, gpu=visible, gpu_name=self.engine.gpu_name, mem_mb=self.process_mb())

    def _usage(self, counts: dict, gpu_ms: float) -> dict:
        engine = self.engine
        return dict(requests=counts["image"] + counts["segment"], counts=counts, gpu_busy_s=round(gpu_ms / 1000, 1),
                    bf16_weights_m=round(engine.bf16_values / 1e6, 1), checkpoint=self.checkpoint, pid=os.getpid(),
                    uptime_s=round(time.time() - self.started))

    def get_health(self, body: dict) -> tuple[dict, str]:
        with self._lock:
            counts, gpu_ms = dict(self._counts), self._gpu_ms
        answer = self._identity()  # the parts in this order: process_mb() and the uptime both read the clock
        for part in (self.engine.memory(), {"cpu_rss_mb": resident_mb()}, self._cache_figures(), self._usage(counts, gpu_ms)):
            answer.update(part)
        if self.broken:
            answer["error"] = self._broken_text()
        return answer, ""


ROUTES = {"/image": {"POST": ("image", Service.post_image)}, "/segment": {"POST": ("segment", Service.post_segment)},
          "/health": {"GET": ("health", Service.get_health)}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # keep-alive, so a client reuses its connection
    server_version = "RAASCSAM3/0.2"
    timeout = 300  # idle connections are dropped after this
    max_body = 100 * MB

    def setup(self) -> None:
        super().setup()
        sock = self.connection
        sock.setsockopt(*NO_DELAY)

    def do_GET(self) -> None:  # noqa: N802
        self._serve()

    do_POST = do_PUT = do_DELETE = do_GET

    def log_request(self, *_: Any) -> None:
        pass  # _serve writes one line per request

    def log_message(self, format, *args):  # noqa: A002
        log(f"http: {format % args}")

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        # what http.server finds itself (bad request line, unknown method ...): JSON as well, and the connection ends
        self.close_connection = True
        self._refuse(int(code), message or HTTPStatus(code).phrase)

    def _refuse(self, status: int, text: str) -> None:
        """Log the refusal with the start of the request line, then answer {"error": text}."""
        answer = {"error": text}
        log("%s %r %s" % (status, getattr(self, "requestline", "")[:100], text))
        self._send(status, answer)

    def _unreadable(self, status: int, message: str) -> HttpError:
        self.close_connection = True  # the body stays unread, so the connection cannot be reused
        return HttpError(status, message)

    def _body_size(self) -> int:
        """Bytes to read, from Content-Length (0 without one); a chunked, malformed or oversized body is refused."""
        size, refusal = _declared_size(self.headers, self.max_body)
        if refusal:
            raise self._unreadable(*refusal)
        return size

    def _read_body(self) -> bytes:
        size = self._body_size()
        return self.rfile.read(size) if size else b""

    @staticmethod
    def _json_body(raw: bytes) -> dict:
        body = _parsed(raw)
        if isinstance(body, dict):
            return body
        raise bad("the request body has to be a JSON object")

    def _answer(self, service: Service, path: str) -> tuple[int, dict, str]:
        """(status, answer, note for the log)."""
        raw, methods = self._read_body(), ROUTES.get(path)
        if methods is None:
            raise HttpError(404, f"no such endpoint: {self.command} {path}")
        if self.command not in methods:
            raise HttpError(405, f"{path} does not accept the {self.command} method")
        name, respond = methods[self.command]
        service.count(name)
        answer, note = respond(service, self._json_body(raw) if self.command == "POST" else {})
        return 503 if name == "health" and not answer["ok"] else 200, answer, note

    @staticmethod
    def _failed(service: Service, exc: Exception) -> tuple[int, dict]:
        log("request failed:\n" + traceback.format_exc())
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            _give_back_pool()
            return 503, {"error": "GPU out of memory; try again"}
        if breaks_cuda(exc):
            service.broken = f"{type(exc).__name__}: {str(exc)[:200]}"
        return 500, {"error": f"{type(exc).__name__}: {exc}"}

    def _serve(self) -> None:
        service: Service = self.server.service  # type: ignore[attr-defined]
        began, path, note = time.perf_counter(), self.path.partition("?")[0], ""
        try:
            status, answer, note = self._answer(service, path)
        except HttpError as exc:
            status, answer = exc.status, {"error": exc.message}
        except Exception as exc:  # noqa: BLE001 - the service must survive any request
            status, answer = self._failed(service, exc)
        if status >= 400:
            service.count("errors")
            note = f"{note} {answer.get('error')}".strip()
        self._send(status, answer)
        if path != "/health" or status != 200:
            log(f"{status} {self.command} {path} took {_ms_since(began):.0f}ms {note}")

    def _send(self, status: int, answer: dict) -> None:
        data = json.dumps(answer).encode("utf-8")
        try:
            self._write(status, data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the client hung up mid-answer

    def _write(self, status: int, data: bytes) -> None:
        self._head(status, len(data))
        self.wfile.write(data)

    def _head(self, status: int, length: int) -> None:
        """Status line and headers of a JSON answer of length bytes, up to the blank line."""
        extra = [("Connection", "close")] if self.close_connection else []
        self.send_response(status)
        for name, value in [("Content-Type", "application/json"), ("Content-Length", str(length)), *extra]:
            self.send_header(name, value)
        self.end_headers()


def _parsed(raw: bytes):
    try:
        return json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise bad(f"body is not valid JSON: {exc}") from None


def _declared_size(headers, most: int) -> tuple[int, tuple | None]:
    """(body size, None) from the headers, or (0, (status, text)) for a body that cannot be read."""
    if headers.get("Transfer-Encoding"):
        return 0, (411, "send a Content-Length, not a chunked body")
    try:
        size = int(headers.get("Content-Length", "0"))
    except ValueError:
        return 0, (400, "bad Content-Length")
    refusal = None if 0 <= size <= most else (413, f"body over {most // MB} MB")
    return size, refusal


def _in_background(work):
    threading.Thread(target=work, daemon=True).start()


def _on_signal(server: Server, number: int, frame: Any) -> None:  # noqa: ARG001
    log(f"signal {number}: shutting down")
    _in_background(server.shutdown)


def _client_left() -> bool:
    """Whether the exception now being handled only means that a client closed or dropped its end."""
    return isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError))


def _connection_failed(server, request: Any, client_address: Any) -> None:  # noqa: ARG001
    """Server.handle_error: log the traceback, unless the client merely went away."""
    if _client_left():
        return
    log(f"connection from {client_address} failed:\n{traceback.format_exc()}")


class Server(ThreadingHTTPServer):
    request_queue_size, handle_error = 64, _connection_failed
    daemon_threads = allow_reuse_address = True


# -- the process ---------------------------------------------------------------------------------------
def _arguments(argv) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAM3 segmentation service (127.0.0.1 only).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--checkpoint", default=os.environ.get("SAM3_CHECKPOINT_PATH") or DEFAULT_CHECKPOINT)
    parser.add_argument("--cache-images", type=int, default=128, help="pictures kept encoded; 16 MB of pinned CPU memory each, no GPU memory")
    parser.add_argument("--text-cache", type=int, default=256, help="text prompts kept encoded (a few KB each)")
    parser.add_argument("--slack-mb", type=float, default=1024.0,
                        help="hand unused allocator memory back to the GPU when more than this is held; requests need ~650 MB of working "
                             "memory, and freeing it every time makes them slower and jittery")
    parser.add_argument("--fp32-weights", action="store_true", help="keep all weights in fp32 (1.4 GB more, same masks)")
    parser.add_argument("--pid-file", default=None, help="write this process's pid here")
    parser.add_argument("--watch-pid", type=int, default=None,
                        help="shut down when this process (the policy that started the service) is gone, also during the start")
    return parser.parse_args(argv)


def _start(args, checkpoint: str) -> Service:
    began = time.time()
    engine = Engine(checkpoint, fp32_weights=args.fp32_weights, text_cache=args.text_cache)
    loaded, before = engine.memory()["torch_alloc_mb"], resident_mb()
    give_back_heap()
    log(f"CPU memory {before} MB after load, {resident_mb()} MB after giving back freed memory")
    service = Service(engine, args.cache_images, args.slack_mb, checkpoint)
    service.gpu.submit(engine.warm_up).result()  # its working memory stays reserved: the footprint is known now
    torch.cuda.reset_peak_memory_stats()
    log(f"model ready in {time.time() - began:.0f}s on {engine.gpu_name}: {engine.bf16_values / 1e6:.0f}M weight values in bf16, {loaded} MB "
        f"after load, {engine.memory()} after warm-up")
    return service


def _remove_own(pid_file: Path) -> None:
    try:
        if pid_file.read_text().strip() == str(os.getpid()):
            pid_file.unlink()
    except OSError:
        pass


def _watch(pid: int, holder: dict) -> None:
    """Shut down when ``pid`` is gone (a wrapper that does not exec keeps PR_SET_PDEATHSIG from reaching this process)."""
    while True:
        time.sleep(2.0)
        try:
            os.kill(pid, 0)
            if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":  # a zombie is gone too
                continue
        except PermissionError:
            continue
        except (ProcessLookupError, FileNotFoundError, IndexError):
            pass
        log(f"process {pid} that started the service is gone: shutting down")
        server = holder.get("server")
        if server is None:
            os._exit(4)
        server.shutdown()
        return


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    holder: dict = {}
    if args.watch_pid:
        threading.Thread(target=_watch, args=(args.watch_pid, holder), name="watch-pid", daemon=True).start()
    # grow allocator blocks in place instead of keeping many fixed ones; before CUDA starts
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if args.pid_file:
        Path(args.pid_file).write_text(f"{os.getpid()}\n")
    checkpoint = str(Path(args.checkpoint).expanduser())
    if not Path(checkpoint).is_file():
        log(f"checkpoint not found: {checkpoint}")
        return 2
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    log(f"starting: pid {os.getpid()}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, port {args.port}, checkpoint {checkpoint}")
    service = _start(args, checkpoint)
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        log(f"cannot listen on 127.0.0.1:{args.port}: {exc}")
        return 3
    server.service = service  # type: ignore[attr-defined]
    holder["server"] = server
    stop = functools.partial(_on_signal, server)
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, stop)
    log(f"listening on http://127.0.0.1:{args.port}; process GPU memory {service.process_mb()} MB")
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        service.gpu.shutdown(wait=True, cancel_futures=True)
        if args.pid_file:
            _remove_own(Path(args.pid_file))
        log("stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
