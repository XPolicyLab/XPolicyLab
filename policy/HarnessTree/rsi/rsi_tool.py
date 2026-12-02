"""Convert label-free live RSI measurements to manipulation geometry."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .size_ladder import DOLL_COUNT, MIN_MATCH, DollMeas, invert_size_ladder


TASKS = ("push_T", "swap_T", "sort_nesting_dolls_by_size")
ARMS = ("left", "right")


@dataclass(frozen=True)
class Outline:
    polygon: np.ndarray
    yaw_deg: float
    centroid_x: float
    top_z: float


def _positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid measured extent: {value}")
    return value


def _outline(params, yaw_deg, top_z):
    length, width, crossbar, stem = params
    low, high = -length / 2, length / 2
    join = low + crossbar
    sides, neck = width / 2, stem / 2
    polygon = np.array([(low, -sides), (join, -sides), (join, -neck), (high, -neck),
                        (high, neck), (join, neck), (join, sides), (low, sides)])
    crossbar_area, stem_area = crossbar * width, (length - crossbar) * stem
    centroid = (crossbar_area * (low + join) + stem_area * (join + high)) / (2 * (crossbar_area + stem_area))
    return Outline(polygon, yaw_deg, centroid, float(top_z))


def _dimensions(outline):
    poly = outline.polygon
    return np.array([np.ptp(poly[:, 0]), np.ptp(poly[:, 1]), poly[1, 0] - poly[0, 0], poly[4, 1] - poly[3, 1]])


def _obb_outline(length, width, yaw, top):
    corners = np.array([[-length, -width], [length, -width], [length, width], [-length, width]]) / 2
    return Outline(corners, yaw, 0.0, top)


def t_outline(geom, footprint_xy=None, *, top_z=None):
    """Read the OBB heading and fit a T from observed footprint cross-sections.

    Fall back to the measured OBB when the footprint is missing or does not
    support a T fit, rather than guessing an unmeasured stem.
    """
    length = _positive(geom["length_m"])
    width = _positive(geom["width_m"])
    yaw = float(geom["long_axis_deg"])
    top = float(geom["top_z"] if top_z is None else top_z)
    if not math.isfinite(yaw) or not math.isfinite(top):
        raise ValueError("invalid measured heading or top Z")
    obb = _obb_outline(length, width, yaw, top)
    if footprint_xy is None:
        return obb
    points = np.asarray(footprint_xy, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 40 or not np.isfinite(points).all():
        return obb
    points = points - points.mean(axis=0)
    best = None
    for heading in (yaw, yaw + 90, yaw + 180, yaw + 270):
        angle = math.radians(heading)
        cs, sn = math.cos(angle), math.sin(angle)
        along, across = (points @ np.array([[cs, -sn], [sn, cs]])).T
        low, high = np.quantile(along, [0.005, 0.995])
        edges = np.linspace(low, high, 33)
        slices = [across[(along >= start) & (along < end)] for start, end in zip(edges, edges[1:])]
        if min(map(len, slices)) < 3:
            continue
        bands = np.array([np.quantile(section, [0.015, 0.985]) for section in slices])
        widths = np.ptp(bands, axis=1)
        for split in range(3, len(slices) - 3):
            cap = np.median(widths[:split])
            stem = np.median(widths[split:])
            if cap <= stem * 1.15 or stem <= 0:
                continue
            error = (np.abs(widths[:split] - cap).sum() + np.abs(widths[split:] - stem).sum()) / widths.sum()
            error += float(np.mean(np.abs(bands.mean(axis=1) - np.median(bands.mean(axis=1))))) / cap
            if best is None or error < best[0]:
                best = error, (high - low, cap, edges[split] - low, stem), heading
    if best is None:
        # Noisy masks often lose the stem; keep the measured OBB rather than aborting.
        return obb
    return _outline(best[1], (best[2] + 180) % 360 - 180, top)


def _evidence(entry):
    wrist = [look.get("best_wrist_match", 0.0) for look in entry.get("active_looks", [])]
    match = max([entry.get("match") or 0.0, *wrist])
    return match >= 0.75, entry.get("sam3_score", 0.0), match


def _doll_measurement(entry):
    geom = entry["geom"]
    prism = entry.get("prism_geom_before_vh")
    match, views = entry.get("match") or 0.0, entry.get("views", 0)
    looks = entry.get("active_looks", ())
    height_ok = views >= 2 and match >= MIN_MATCH
    footprint_ok = height_ok and sum((look.get("best_wrist_match") or 0.0) >= MIN_MATCH for look in looks) >= 2
    height_source = geom if height_ok or prism is None else prism
    measurement = DollMeas(
        sam_area=entry.get("area_px"), obl_bh_px=entry.get("obl_bh_px"),
        height_m=height_source.get("height_m"),
        length_m=geom.get("length_m") if footprint_ok else None,
        width_m=geom.get("width_m") if footprint_ok else None,
        views=views, match=match, score=entry.get("sam3_score", 0.0),
    )
    position = (prism or geom) if not footprint_ok else geom
    return measurement, {"center_xyz": position["center_xyz"], "weak": not footprint_ok,
                         "sam3_score": measurement.score, "prompt": entry["prompt"],
                         "area_px": measurement.sam_area, "cand_idx": entry["cand_idx"]}


def doll_calibration(priors, kinds, look_h, oblique_distance, oblique_pitch):
    """Convert one scene's mask areas to the stock wrist reference scale."""
    from XPolicyLab.policy.HarnessTree.colour_sight import WRIST_FOCAL_PX, head_view

    ladder = priors["SIZE_LADDER"]
    heights = ladder["heights_m"]
    if len(heights) != len(priors["DOLLS"]):
        raise ValueError("dolls calibration requires a full height ladder")
    measured = ladder["grasp_width"]
    if not measured or min(measured) <= 0:
        raise ValueError("dolls calibration requires positive grasp widths")
    scale = min(1.0, 0.072 / max(measured))
    gripper_widths = [max(0.028, width * scale) for width in measured]
    # sam_area ranks footprint size; even multi-view prism heights stay foreshortened
    # under the passive head pose. Recover metric HEIGHTS from gripper-limited widths.
    if ladder["height_scale"] != "metric" or ladder.get("cue") == "sam_area":
        height_over_width = 1.85
        heights = [float(max(0.035, min(0.14, width * height_over_width))) for width in gripper_widths]
    head = head_view()
    centers = np.asarray([doll["center_xyz"] for doll in priors["DOLLS"]], dtype=float)
    centers[:, 2] = priors["TABLE_Z"] + np.asarray(heights) / 2
    depth = float(np.median(head.project(centers)[2]))
    observed = [doll["area_px"] for doll in priors["DOLLS"]]
    ratios = [area / height**2 for area, height in zip(observed, heights) if area and area > 0]
    if not ratios or depth <= 0:
        raise ValueError("dolls calibration requires a visible head-mask area")
    area_per_height_sq = float(np.median(ratios))
    areas = sorted(
        (area if area and area > 0 else height**2 * area_per_height_sq)
        * (WRIST_FOCAL_PX * depth / (math.sqrt(head.fx * head.fy) * max(0.05, look_h - height / 2)))**2
        for area, height in zip(observed, heights)
    )
    area_ratio = ladder["area_ratio"] or [area / areas[0] for area in areas]
    oblique = ladder["obl_bh"]
    if len(oblique) != len(heights):
        pixels_per_meter = WRIST_FOCAL_PX * math.cos(math.radians(oblique_pitch)) / oblique_distance
        oblique = [height * pixels_per_meter for height in heights]
    tables = {kind: [areas] for kind in kinds}
    print(f"[RSI] stock dolls calibration {json.dumps(dict(HEIGHTS=heights, AREA_RATIO=area_ratio, TABLES=tables, OBL_BH=oblique, GRASP_WIDTH=gripper_widths))}", flush=True)
    return heights, area_ratio, tables, oblique, gripper_widths


def doll_prompt_kind(dolls):
    words = Counter(word for entry in dolls for word in set(entry["prompt"].lower().split()))
    for kind in ("duck", "penguin"):
        if words[kind] > len(dolls) / 2:
            return kind
    return "doll"


def near_doll_segment(robo, prompt, camera, expected_rc, *, radius, min_score, min_area):
    """Associate all live text masks with the expected projection, not the top score alone."""
    from XPolicyLab.policy.HarnessTree.sam3_http_client import _decode_mask_png, _encode_rgb_png

    image = _encode_rgb_png(robo.image(camera))
    response = robo._sam3._post("/segment", {"image": image, "prompt": prompt, "threshold": min_score})
    best = None
    for item in response.get("instances", ()):
        score = float(item["score"])
        if score < min_score:
            continue
        rows, cols = np.nonzero(_decode_mask_png(item["mask"]))
        if len(rows) < min_area:
            continue
        center = (float(rows.mean()), float(cols.mean()))
        distance = math.dist(expected_rc[:2], center)
        if distance <= radius and (best is None or (distance, -score) < best[0]):
            best = ((distance, -score), SimpleNamespace(found=True, score=score, centroid=center,
                                                        area_px=len(rows), box=item.get("box")))
    return best[1] if best else None


def stock_wrist_segment(robo, safe_segment, prompt, camera, expected_rc):
    """Keep a usable stock mask; otherwise check the same frame's nearby instances."""
    mask = safe_segment(prompt, camera)
    if (mask is not None and mask.found and mask.centroid is not None and (mask.score or 0) > 0.25
            and mask.area_px > 600 and math.dist(mask.centroid, expected_rc[:2]) < 75):
        return mask
    try:
        return near_doll_segment(robo, prompt, camera, expected_rc, radius=75, min_score=0.25, min_area=600)
    except Exception:
        return mask


def _swap_candidates(estimates):
    candidates = []
    for color in ("red", "blue"):
        matches = [entry for entry in estimates if not entry.get("is_flat_candidate") and
                   color in entry.get("prompt", "").lower().split()]
        if matches:
            candidates.append(max(matches, key=_evidence))
    if len(candidates) == 2:
        return candidates
    if len(estimates) == 2:
        return estimates
    raise ValueError("could not identify a distinct red and blue T block")


def _push_candidates(estimates):
    """Keep one measured T block and one flat pad; drop spurious mat / table masks."""
    blocks = [entry for entry in estimates if not entry.get("is_flat_candidate")]
    pads = [entry for entry in estimates if entry.get("is_flat_candidate")]
    if not blocks or not pads:
        raise ValueError("could not identify a T block and flat pad for push_T")
    return [max(blocks, key=_evidence), max(pads, key=_evidence)]


def convert_scene(scene, *, table_z, footprints=None):
    """Convert estimator output plus optional ground-plane footprint samples."""
    task = scene["task_name"]
    estimates = scene["estimates"]
    if task == TASKS[2]:
        measurements, dolls = [], []
        for entry in estimates:
            if entry.get("is_flat_candidate"):
                continue
            measurement, doll = _doll_measurement(entry)
            if not np.isfinite(doll["center_xyz"]).all():
                continue
            measurements.append(measurement)
            dolls.append(doll)
        ladder = invert_size_ladder(measurements)
        return {"TABLE_Z": table_z, "DOLLS": [dolls[idx] for idx in ladder.order],
                "SIZE_LADDER": asdict(ladder)}
    if task not in TASKS:
        raise ValueError(f"unsupported RSI task {task!r}")
    if task == "swap_T":
        estimates = _swap_candidates(estimates)
    elif task == "push_T":
        estimates = _push_candidates(estimates)
    blocks, pads = [], []
    for entry in estimates:
        is_pad = task == "push_T" and entry.get("is_flat_candidate", False)
        points = None if footprints is None else footprints[entry["cand_idx"]]
        outline = t_outline(entry["geom"], points, top_z=table_z if is_pad else None)
        (pads if is_pad else blocks).append(outline)
    expected = (1, 1) if task == "push_T" else (2, 0)
    if (len(blocks), len(pads)) != expected:
        raise ValueError(f"{task}: expected {expected} blocks/pads, got {(len(blocks), len(pads))}")
    top = float(np.median([block.top_z for block in blocks]))
    block = blocks[0]
    if len(blocks) > 1 and footprints is not None:
        fitted = [_dimensions(item) for item in blocks if len(item.polygon) == 8]
        if fitted:
            block = _outline(np.median(fitted, axis=0), block.yaw_deg, top)
        else:
            length, width = np.median([np.ptp(item.polygon, axis=0) for item in blocks], axis=0)
            block = _obb_outline(length, width, block.yaw_deg, top)
    priors = {"TABLE_Z": table_z, "T_TOP": top, "T_POLY": block.polygon.tolist(),
              "T_CENTROID_X": block.centroid_x, "T_YAW_DEG": [item.yaw_deg for item in blocks]}
    if pads:
        priors.update(PAD_POLY=pads[0].polygon.tolist(), PAD_CENTROID_X=pads[0].centroid_x, PAD_TOP=table_z,
                      PAD_YAW_DEG=pads[0].yaw_deg)
    return priors


def make_wrist_executor(env, robot_observation, initial_obs):
    """Use acknowledged joint actions; keep the other arm and both grippers still."""
    state = initial_obs["state"]
    home = {arm: np.asarray(state[f"{arm}_arm_joint_state"], dtype=float) for arm in ARMS}
    grippers = {arm: np.asarray(state[f"{arm}_ee_joint_state"], dtype=float).reshape(-1).tolist() for arm in ARMS}

    def move(arm, start, end, steps, settle):
        for step in range(1, steps + settle + 1):
            ratio = min(step / steps, 1.0)
            joints = {**home, arm: (1 - ratio) * start + ratio * end}
            action = {f"{side}_arm_joint_state": joints[side].tolist() for side in ARMS}
            action.update({f"{side}_ee_joint_state": grippers[side] for side in ARMS})
            obs, _, _, _ = env.step(action)
        return robot_observation(obs)

    def execute(plan):
        target = np.asarray(plan.target_q, dtype=float)
        captured = move(plan.arm, home[plan.arm], target, steps=10, settle=3)
        move(plan.arm, target, home[plan.arm], steps=8, settle=3)
        return captured

    return execute


def estimate_for_skill(robo, task):
    from XPolicyLab.policy.HarnessTree.bridge import robot_observation
    from . import rsi_estimator as estimator

    is_dolls = task == TASKS[2]
    cfg = estimator.preset_config("v0_baseline" if is_dolls else "v3_tuned_hull")
    if is_dolls:
        cfg = replace(cfg, max_active_looks_per_object=0, recover_weak_tall_views=False)
    initial = robot_observation(robo._env.get_obs())
    sam3 = robo._sam3
    head = initial["vision"]["cam_head"]["color"]
    candidates = estimator.segment_head_candidates(sam3, head, initial["state"], task, cfg)
    if is_dolls:
        candidates = sorted(candidates, key=lambda candidate: candidate["score"], reverse=True)[:DOLL_COUNT]
    execute_wrist_look = None if is_dolls else make_wrist_executor(robo._env, robot_observation, initial)
    scene = estimator.estimate_scene_closed_loop(sam3, initial, task, cfg, execute_wrist_look=execute_wrist_look,
                                                 head_candidates=candidates)
    print(f"[RSI] scene {json.dumps(scene)}", flush=True)
    table = float(estimator.kin.TABLE_Z)
    footprints = None
    if task in TASKS[:2]:
        view = estimator.sight.head_view()
        footprints = {}
        for entry in scene["estimates"]:
            idx = entry["cand_idx"]
            rows, cols = np.nonzero(candidates[idx]["mask"])
            plane = table if entry.get("is_flat_candidate") else entry["geom"]["top_z"]
            xy, valid = view.on_plane(rows, cols, plane)
            footprints[idx] = xy[valid]
    priors = convert_scene(scene, table_z=table, footprints=footprints)
    print(f"[RSI] geometry {json.dumps(priors)}", flush=True)
    for name in ("T_POLY", "PAD_POLY"):
        if name in priors:
            priors[name] = np.asarray(priors[name])
    return priors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="JSON emitted by estimate_scene_closed_loop (not a scored probe file)")
    parser.add_argument("--table-z", type=float, required=True, help="calibrated table plane in metres")
    args = parser.parse_args()
    print(json.dumps(convert_scene(json.loads(args.scene.read_text()), table_z=args.table_z), indent=2))


if __name__ == "__main__":
    main()
