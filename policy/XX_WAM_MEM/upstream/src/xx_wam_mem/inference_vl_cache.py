"""Read immutable, layout-indexed RynnBrain visual-language contexts on demand."""

from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import torch


FORMAT = "xx_wam_mem-rynnbrain8b-inference-vl-layout-v1"


class RynnBrainVLCache:
    def __init__(self, directory):
        self.root = Path(directory)
        manifest = json.loads((self.root / "manifest.json").read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"Expected {FORMAT} in {self.root}/manifest.json")
        self.files = manifest["files_sha256"]
        self.encoder_sha256 = manifest["encoder_sha256"]
        if not self.files or len(self.files) != manifest["layout_count"]:
            raise ValueError(f"Invalid VL cache layout count in {self.root}/manifest.json")
        # Replanning and interleaved clients can revisit the same immutable entries.
        self._cached_entry = lru_cache(maxsize=64)(self._read_entry)

    def lookup(self, layout, prompt):
        if not isinstance(layout, dict):
            raise ValueError("RynnBrain VL cache requires seed, task and layout_id in get_action")
        seed, task, layout_id = (layout.get(k) for k in ("seed", "task", "layout_id"))
        if (type(seed) is not int or type(layout_id) is not int or not isinstance(task, str)
                or not task or Path(task).name != task or task == ".."):
            raise ValueError(f"Invalid RynnBrain VL layout identity: {layout!r}")
        cached_prompt, context, mask = self._cached_entry(seed, task, layout_id)
        if prompt != cached_prompt:
            raise ValueError(f"RynnBrain VL prompt mismatch for {layout}: expected {cached_prompt!r}, got {prompt!r}")
        return context, mask

    def _read_entry(self, seed, task, layout_id):
        name = f"seed_{seed}/{task}/layout_{layout_id:05d}.pt"
        if name not in self.files:
            raise ValueError(f"RynnBrain VL cache miss: {name}")
        raw = (self.root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.files[name]:
            raise ValueError(f"RynnBrain VL cache checksum mismatch: {name}")
        entry = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if (entry.get("format") != FORMAT or entry.get("encoder_sha256") != self.encoder_sha256
                or (entry.get("seed"), entry.get("task"), entry.get("layout_id")) != (seed, task, layout_id)):
            raise ValueError(f"RynnBrain VL entry identity mismatch: {name}")
        context, mask = entry.get("context"), entry.get("context_mask")
        if (not isinstance(context, torch.Tensor) or context.dtype != torch.bfloat16
                or context.shape != (1, 128, 4096) or not torch.isfinite(context).all()):
            raise ValueError(f"Invalid RynnBrain VL context: {name}")
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or mask.shape != (1, 128) or not mask.all()):
            raise ValueError(f"Invalid RynnBrain VL context mask: {name}")
        return entry["training_prompt"], context, mask
