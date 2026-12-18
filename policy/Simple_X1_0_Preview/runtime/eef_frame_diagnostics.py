from __future__ import annotations

from collections import deque
import json
import logging
import os
from pathlib import Path
import tempfile
import time
import numpy as np


class EEFFrameMismatch(ValueError):
    def __init__(self, evidence):
        super().__init__("arm base/FK frame changed; reset or check observation conventions")
        self.evidence = evidence


class EEFFrameRecorder:
    def __init__(self, directory=None):
        directory = directory or os.environ.get("ROBODOJO_EEF_FRAME_DIAGNOSTICS")
        self.directory = Path(directory) if directory else None
        self.samples = {}
        self.initial = {}

    def reset(self, key):
        self.samples.pop(key, None)
        self.initial.pop(key, None)

    def observe(self, key, step, obs, bases):
        if self.directory is None:
            return
        state = {
            f"{side}_{field}": np.asarray(obs["state"][f"{side}_{field}"], dtype=float).tolist()
            for side in ("right", "left")
            for field in ("arm_joint_state", "ee_pose", "ee_joint_state")
        }
        sample = dict(step=int(step), state=state, inferred_bases=np.asarray(bases).tolist())
        self.initial.setdefault(key, sample)
        self.samples.setdefault(key, deque(maxlen=16)).append(sample)

    def mismatch(self, key, step, bases, calibrated, position, angle, normalizer, fk, *, continuing=False):
        evidence = dict(
            schema="robodojo_eef_frame_mismatch_v1",
            evaluation_id=key[0],
            env_idx=int(key[1]),
            step=int(step),
            arm_order=["right", "left"],
            position_error_m=np.asarray(position).tolist(),
            rotation_error_deg=np.asarray(angle).tolist(),
            thresholds=dict(position_m=0.0005, rotation_deg=0.1),
            calibrated_bases=np.asarray(calibrated).tolist(),
            inferred_bases=np.asarray(bases).tolist(),
            contract_sha256=normalizer.contract.sha256,
            stats_sha256=normalizer.sha256,
            urdf_sha256=fk.sha256,
            initial=self.initial.get(key),
            recent=list(self.samples.get(key, ())),
            behavior="Keep calibrated bases and continue." if continuing else "Original frame guard raises; no re-anchoring, tolerance change or action retry.",
        )
        if self.directory is not None:
            try:
                self.directory.mkdir(parents=True, exist_ok=True, mode=448)
                fd, name = tempfile.mkstemp(
                    prefix=f"frame-{time.time_ns()}-", suffix=".tmp", dir=self.directory
                )
                with os.fdopen(fd, "w") as stream:
                    json.dump(evidence, stream, allow_nan=False)
                    stream.write("\n")
                final = Path(name).with_suffix(".json")
                os.replace(name, final)
                logging.getLogger(__name__).warning("EEF frame evidence saved: %s", final)
            except OSError:
                logging.getLogger(__name__).exception("Could not save EEF frame evidence")
        return EEFFrameMismatch(evidence)
