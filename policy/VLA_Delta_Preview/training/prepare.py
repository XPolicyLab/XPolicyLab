"""Create aligned text, action codes and Slot targets from an audited bundle."""
import argparse
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np
from mibot.data.datasets.json_dataset import JsonDataset

SCHEMA = "robodojo_bimanual_slots_v1"
INDEX_VERSION = 2
TEXT_KEYS = ("Task_temporal", "Spatial_motion", "Contact_interaction", "Object_constraints")
CAMERAS = ("ego", "wrist_left", "wrist_right")
SLOT_FIELDS = {
    "q1.progress": ("valid_mask", (2,), (), "unit"),
    "q2.phase": ("valid_mask", (2, 2), (), 9),
    "q3.target_bbox": ("valid_mask", (6, 2), (4,), "box"),
    "q4.gripper_bbox": ("valid_mask", (2, 2), (4,), "box"),
    "q5.target_delta_m": ("target_valid_mask", (6,), (3,), None),
    "q5.gripper_delta_m": ("gripper_valid_mask", (2,), (3,), None),
    "q5.relative_delta_m": ("relative_valid_mask", (2, 6), (3,), None),
    "q6.contact_xy": ("valid_mask", (2, 6), (2,), "unit"),
    "q7.gripper_transition": ("valid_mask", (2,), (), 4),
    "q8.contact_transition": ("valid_mask", (2, 6), (), 4),
    "q9.obstacle_bbox": ("bbox_valid_mask", (4, 2), (4,), "box"),
    "q9.risk_score": ("risk_valid_mask", (4, 2), (), "unit"),
}


def difference_text(raw):
    if not all(isinstance(raw.get(k), str) and raw[k].strip() for k in TEXT_KEYS):
        return None
    return json.dumps({k: raw[k].strip() for k in TEXT_KEYS}, ensure_ascii=False, separators=(",", ":"))


def slot_targets(slot, cropped=False):
    """Return safe dense labels and boolean masks. Only valid entries are inspected."""
    if slot and (slot.get("schema_version") != SCHEMA or slot.get("arm_order") != ["left", "right"]
                 or slot.get("bbox_format") != "normalized_cxcywh" or slot.get("metric_coordinate_frame") != "scene"):
        raise ValueError("Unexpected audited Slot schema")
    occupied = np.asarray(slot["target_valid_mask"], dtype=bool) & (np.asarray(slot["target_ids"]) >= 0) if slot else np.zeros(6, bool)
    obstacles = np.asarray(slot["q9"]["obstacle_ids"]) >= 0 if slot else np.zeros(4, bool)
    result = {}
    for name, (mask_key, shape, vector, kind) in SLOT_FIELDS.items():
        head, key = name.split(".")
        dtype = np.int64 if isinstance(kind, int) else np.float32
        y, mask = np.zeros(shape + vector, dtype=dtype), np.zeros(shape, dtype=bool)
        if slot:
            label = np.asarray(slot[head][key])
            raw_mask = np.asarray(slot[head][mask_key])
            if label.shape != y.shape or raw_mask.shape != mask.shape or not np.isin(raw_mask, (0, 1)).all():
                raise ValueError(f"Unexpected audited field shape or mask: {name}")
            mask = raw_mask.astype(bool)
            if head == "q3":
                mask &= occupied[:, None]
            if name == "q5.target_delta_m":
                mask &= occupied
            if head in ("q6", "q8") or name == "q5.relative_delta_m":
                mask &= occupied[None, :]
            if head == "q9":
                mask &= obstacles[:, None]
            if head == "q6":
                frames = np.asarray(slot["q6"]["contact_frame"])
                first, last = slot["frame_indices"]
                if frames.shape != shape:
                    raise ValueError("Unexpected contact_frame shape")
                mask &= (frames >= first) & (frames <= last)
            if cropped and (kind == "box" or head in ("q6", "q9")):
                mask.fill(False)
            valid = np.asarray(label[mask], dtype=np.float64)
            good = np.isfinite(valid)
            if isinstance(kind, int):
                good &= (valid == np.floor(valid)) & (valid >= 0) & (valid < kind)
            elif kind == "unit":
                good &= (valid >= 0) & (valid <= 1)
            if kind == "box" and len(valid):
                center, extent = valid[:, :2], valid[:, 2:] / 2
                good &= np.column_stack((center - extent >= -1e-5, center + extent <= 1 + 1e-5))
                good[:, 2:] &= extent > 0
            if not good.all():
                # A damaged geometric item suppresses only its own supervision.
                flat_valid = good.all(axis=-1) if vector else good
                mask[mask.copy()] = flat_valid
                valid = valid[flat_valid]
            y[mask] = valid
        result[name] = {"value": y, "mask": mask}
    result["q5.relative_delta_m"]["mask"] &= (
        result["q5.gripper_delta_m"]["mask"][:, None] & result["q5.target_delta_m"]["mask"][None, :]
    )
    return result



def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Bundle path outside expected directory")
    return path


def examples(root):
    codec = json.loads((root / "derived/discrete_codec.json").read_text())
    if (codec["version"], codec["bins"], codec["horizon"]) != ("rex_ee14_t30_uniform_q01_q99_v1", 256, 30):
        raise ValueError("Expected the uniform 30 x 14 RoboDojo codec")
    low = np.asarray(codec["lower"])
    span = np.asarray(codec["upper"]) - low
    # The upstream arm transform needs only action_length and a trajectory.
    native = JsonDataset.__new__(JsonDataset)
    native.action_length = 30
    index = (root / "derived/annotation_index.sqlite").resolve().as_uri()
    db = sqlite3.connect(index + "?mode=ro", uri=True)
    try:
        for episode, frame, path, offset, cropped in db.execute(
            "SELECT episode,t,path,offset,cropped FROM pairs "
            "WHERE split='train' AND eligible=1 AND text_ok=1 ORDER BY episode,t"):
            file = Path(episode).relative_to("data")
            traj = native._read_json(str(inside(root / "source/data", file)))
            if frame < 0 or frame + 30 > int(traj["num_frames"]):
                continue
            with inside(root / "audited", path).open("rb") as src:
                src.seek(offset)
                ann = json.loads(src.readline())
            if ann["base_data"]["semantic_anchor_frame"] != frame:
                raise ValueError("Annotation index and anchor disagree")
            text = difference_text(ann["train_data"])
            slots = slot_targets(ann["slot_data"], bool(cropped))
            if not text or not any(v["mask"].any() for k, v in slots.items()
                                   if not k.startswith("q5.") and k != "q9.risk_score"):
                continue
            raw = np.concatenate([x for arm in ("left", "right")
                                  for x in native._arm_action(traj, arm, frame, 30)], axis=-1)
            if raw.shape != (30, 14) or not np.isfinite(raw).all():
                raise ValueError("Invalid action window")
            scaled = np.divide(raw - low, span, out=np.zeros_like(raw, dtype=float), where=span > 0)
            codes = np.minimum(np.floor(scaled.clip(0, 1) * 256), 255).astype(int)
            yield dict(file=str(file), frame_index=frame, text=text,
                       codes=codes.flatten().tolist(), slots=slots)
    finally:
        db.close()


def write_manifest(records, output, limit=None):
    if output.exists():
        raise FileExistsError(f"Manifest already exists: {output}")
    count = 0
    with TemporaryDirectory(dir=output.parent, prefix=".anchors-") as tmp:
        staged = Path(tmp) / "manifest.jsonl"
        with staged.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, default=lambda x: x.tolist(), ensure_ascii=False) + "\n")
                count += 1
                if count == limit:
                    break
        if not count:
            raise ValueError("No usable training anchors")
        # Publish atomically without overwriting a concurrent writer's manifest.
        os.link(staged, output)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    count = write_manifest(examples(args.bundle), args.output, args.limit)
    print(f"Wrote {count} anchors")
