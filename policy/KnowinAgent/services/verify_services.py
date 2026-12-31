"""Verify live MoGe-3 and SAM3 checkpoint SHA-256 identity and synthetic inference health."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1] / "runtime"
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from knowin_agent.backends.base import CameraFrame
from knowin_agent.perception.services import HttpPointDepth, HttpSegmenter, ServiceVerifier


def main() -> int:
    depth_mode = (os.environ.get("KNOWIN_AGENT_DEPTH_MODE") or "service").strip().lower()
    depth_enabled = depth_mode != "none"
    verifier = ServiceVerifier()
    identities = verifier.verify_identity(depth_enabled=depth_enabled)

    # Synthetic RGB probe confirming end-to-end inference wire contract.
    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    rgb[16:48, 16:48] = (200, 80, 60)
    k = np.array([[60.0, 0.0, 32.0], [0.0, 60.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    frame = CameraFrame(name="probe", rgb=rgb, intrinsics=k, extrinsics=np.eye(4))

    seg_client = HttpSegmenter(verifier.urls["segment"])
    _ = seg_client.segment(frame, "square", min_score=0.2, max_masks=4)

    if depth_enabled:
        depth_client = HttpPointDepth(verifier.urls["depth"])
        z = depth_client.depth(frame)
        if z.shape != (64, 64) or not np.isfinite(z).any():
            raise RuntimeError("MoGe-3 synthetic inference probe returned invalid depth map")

    print(json.dumps({"ok": True, "depth_enabled": depth_enabled, "identities": identities}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
