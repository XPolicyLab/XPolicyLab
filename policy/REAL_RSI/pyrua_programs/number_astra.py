"""Read and rectify visible numeral silhouettes once per episode."""

import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from ..astra_api import landmarks, model_name


PIXEL_M = 0.0005


def crops(rgb, camera, plane):

    head = json.loads((Path(__file__).resolve().parents[1] / "camera_calib.json").read_text())["cameras"]["cam_head"]
    K = np.asarray(camera.get("intrinsic_matrix", head["K"]))
    E = np.asarray(camera.get("extrinsic_matrix", camera.get("extrinsics_matrix", head["T"])))

    res = 0.001
    r, c = np.mgrid[:800, :1200]
    world = np.stack([(c - 600) * res, (400 - r) * res, np.full(c.shape, plane)], -1)
    local = (world - E[:3, 3]) @ E[:3, :3]
    uv = (local * [1, -1, -1]) @ K.T
    uv = (uv[..., :2] / uv[..., 2:]).astype(np.float32)
    rect = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR)
    lab = cv2.cvtColor(rect, cv2.COLOR_RGB2LAB).astype(np.int16)
    delta = lab - cv2.medianBlur(lab.astype(np.uint8), 81)
    foreground = np.linalg.norm(delta * [0.5, 1, 1], axis=2) > 23

    chroma = np.linalg.norm(delta[..., 1:], axis=2)
    tiles = []
    for layer in (foreground, chroma > 40):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(layer.astype(np.uint8))
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if not (220 < area < 5000 and 15 < max(w, h) < 95):
                continue
            cx, cy = x + w // 2, y + h // 2
            if min(cx, cy, rect.shape[1] - cx, rect.shape[0] - cy) < 52:
                continue
            center = world[cy, cx, :2]
            if any(np.linalg.norm(center - prev) < 0.018 for _, _, prev in tiles):
                continue
            sl = np.s_[cy - 52 : cy + 52, cx - 52 : cx + 52]
            tiles.append((rect[sl], (labels[sl] == i).astype(np.uint8), center.tolist()))
    return tiles


def axis_ratio(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return None
    low, high = np.linalg.eigvalsh(np.cov(np.stack((xs, ys))))
    return float(np.sqrt(low / high)) if high > 0 else None


def split_one_seven(groups, chosen, tiles, record):

    candidates = [k for k, (_, d, _) in enumerate(chosen) if d in (1, 7)]
    if not candidates:
        return
    widths = {1: [], 7: []}
    for digit, values in widths.items():
        for font in (
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_PLAIN,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
            cv2.FONT_HERSHEY_COMPLEX_SMALL,
        ):
            for thickness in (3, 5, 7, 9):
                image = np.zeros((128, 128), np.uint8)
                cv2.putText(image, str(digit), (15, 95), font, 2, 1, thickness)
                values.append(axis_ratio(image))
    cutoff = (max(widths[1]) + min(widths[7])) / 2
    measured = {}
    for k in candidates:
        samples = [axis_ratio(tiles[i][1]) for i, _, _ in groups[k]]
        samples = [value for value in samples if value is not None]
        if samples:
            measured[k] = float(np.median(samples))

    for k, ratio in measured.items():
        if len(groups[k]) >= 2 and abs(ratio - cutoff) > 0.035:
            i, _, angle = chosen[k]
            chosen[k] = i, 7 if ratio > cutoff else 1, angle
    if (
        measured
        and min(measured.values()) < cutoff < max(measured.values())
        and max(measured.values()) - min(measured.values()) > 0.075
    ):
        for k, ratio in measured.items():
            i, digit, angle = chosen[k]
            chosen[k] = i, 7 if ratio > cutoff else 1, angle
    record["one_seven"] = {
        "font_cutoff": cutoff,
        "observed_spread": measured,
        "at_xy": [[*tiles[chosen[k][0]][2], float(ratio)] for k, ratio in measured.items()],
    }


def reconcile_views(rows, tiles, out, record):
    groups = []
    for i, digit, angle in sorted(rows):
        if type(i) != int or not 0 <= i < len(tiles) or type(digit) != int or not 0 <= digit <= 9:
            continue
        if not isinstance(angle, (int, float)) or not np.isfinite(angle) or abs(angle) > 180:
            continue
        center = tiles[i][2]
        group = next((g for g in groups if np.linalg.norm(np.subtract(tiles[g[0][0]][2], center)) < 0.03), None)
        if group is None:
            groups.append([(i, digit, angle)])
        else:
            group.append((i, digit, angle))
    chosen = [g[0] for g in groups]
    labels = [d for _, d, _ in chosen]
    uncertain = [
        k for k, group in enumerate(groups) if len({d for _, d, _ in group}) > 1 or labels.count(labels[k]) > 1
    ]
    if not uncertain:
        split_one_seven(groups, chosen, tiles, record)
        return chosen

    sheet = np.full((len(uncertain) * 140, 360, 3), 235, np.uint8)
    for row, k in enumerate(uncertain):
        for col, (i, _, _) in enumerate(groups[k][:3]):
            sheet[row * 140 : row * 140 + 104, col * 120 : col * 120 + 104] = tiles[i][0]
        cv2.putText(sheet, str(row), (46, row * 140 + 128), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    _, png = cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    (out / "number_review.png").write_bytes(png.tobytes())
    try:
        review = landmarks(
            png,
            "Use no tools. Each numbered ROW shows one physical toy digit, sometimes "
            "from multiple cameras. Compare the shapes across rows, including whether top bars are long "
            "(7) or short leading flags on a vertical stroke (1). Digits may repeat. Return JSON array of "
            "[row number, digit, rotation degrees from upright, positive counterclockwise].",
        )
        record["review"] = review
        for row, digit, angle in review:
            if (
                type(row) == int
                and 0 <= row < len(uncertain)
                and type(digit) == int
                and 0 <= digit <= 9
                and isinstance(angle, (int, float))
                and abs(angle) <= 180
            ):
                k = uncertain[row]
                i, old, old_angle = chosen[k]
                chosen[k] = i, digit, old_angle if digit == old else angle
    except (ValueError, TypeError, IndexError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        record["review_error"] = type(exc).__name__
    split_one_seven(groups, chosen, tiles, record)
    return chosen


def read_digits(camera, out, wrists=(), *, plane, measured_strokes=None):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = decode_image_bit(camera["color"])
    head_tiles = crops(rgb, camera, plane)
    tiles = []
    wrist_hashes = {}
    for name, wrist in wrists:
        view = decode_image_bit(wrist["color"])
        wrist_hashes[name] = hashlib.sha256(view.tobytes()).hexdigest()
        for tile, mask, center in crops(view, wrist, plane):
            if (tile == 0).all(2).mean() > 0.03:
                continue

            tiles.append((tile, mask, center))
    tiles.extend(head_tiles)
    out.mkdir(parents=True, exist_ok=True)
    record = {
        "model": model_name(),
        "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
        "wrist_rgb_sha256": wrist_hashes,
        "candidates": len(tiles),
    }
    masks = {}
    observations = []
    try:
        if not tiles:
            raise ValueError("no visible candidates")
        sheet = np.full((136 * ((len(tiles) + 4) // 5), 120 * 5, 3), 235, np.uint8)
        for i, (tile, _, _) in enumerate(tiles):
            x, y = i % 5 * 120, i // 5 * 136
            sheet[y : y + 104, x : x + 104] = tile
            cv2.putText(sheet, str(i), (x + 45, y + 124), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        ok, png = cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("invalid contact sheet")
        (out / "number_crops.png").write_bytes(png.tobytes())
        rows = landmarks(
            png,
            "Use no tools. These are top-down RGB crops of a robot table. "
            "Identify the physical single numeral centered in each tile, ignoring printed tile indices below. "
            "Distinguish 1 (short leading flag) from 7 (long top stroke with a descending diagonal). "
            "A physical numeral may appear from multiple cameras. Include each clear view. Skip pads, wood, arms and unreadable fragments. For each numeral give its "
            "rotation from upright in degrees, positive counterclockwise (top leaning left). "
            "Return ONLY JSON array of [tile index, digit 0..9, rotation degrees].",
        )
        record["readings"] = rows
        for i, d, angle in reconcile_views(rows, tiles, out, record):
            if type(i) != int or type(d) != int or not (0 <= i < len(tiles) and 0 <= d <= 9):
                raise ValueError("invalid tile or numeral")
            if not np.isfinite(angle) or abs(angle) > 180:
                raise ValueError("invalid rotation")

            selected, selected_angle = i, angle
            alternatives = [(i, d, angle)] + [
                (j, v, a)
                for j, v, a in rows
                if j != i and 0 <= j < len(tiles) and np.linalg.norm(np.subtract(tiles[i][2], tiles[j][2])) < 0.03
            ]
            for j, other_digit, other_angle in alternatives:
                heading = other_angle if other_digit == d else angle
                mask = tiles[j][1]
                M = cv2.getRotationMatrix2D((51.5, 51.5), -float(heading), 0.001 / PIXEL_M)
                M[:, 2] += 12
                glyph = cv2.warpAffine(mask, M, (128, 128), flags=cv2.INTER_NEAREST)
                if glyph.sum() >= 0.92 * mask.sum() * 4 and mask.any():
                    masks[d] = np.packbits(glyph).tobytes().hex()
                    selected, selected_angle = j, heading
                    break
            observations.append((d, *tiles[selected][2], float(selected_angle)))
        record["status"] = "returned"
    except Exception as exc:
        record["status"] = type(exc).__name__
    if measured_strokes is not None:
        measured_strokes.extend(record.get("one_seven", {}).get("at_xy", []))
    elif "one_seven" in record:
        record["one_seven"].pop("at_xy", None)
    record["used_digits"] = sorted(masks)
    record["mask_sha256"] = {digit: hashlib.sha256(bytes.fromhex(bits)).hexdigest() for digit, bits in masks.items()}
    record["plane_m"] = plane
    record["pixel_m"] = PIXEL_M
    (out / "astra_digits.json").write_text(json.dumps(record, indent=2))
    return masks, observations


def focused_glyph(camera, plane, x, y, angle):
    from XPolicyLab.utils.process_data import decode_image_bit

    calibration = json.loads((Path(__file__).resolve().parents[1] / "camera_calib.json").read_text())["cameras"]["cam_head"]
    K = np.asarray(camera.get("intrinsic_matrix", calibration["K"]))
    E = np.asarray(camera.get("extrinsic_matrix", camera.get("extrinsics_matrix", calibration["T"])))
    rr, cc = np.mgrid[:104, :104]
    world = np.stack((x + (cc - 51.5) * 0.001, y - (rr - 51.5) * 0.001, np.full(rr.shape, plane)), axis=-1)
    uv = ((world - E[:3, 3]) @ E[:3, :3] * [1, -1, -1]) @ K.T
    tile = cv2.remap(
        decode_image_bit(camera["color"]), (uv[:, :, :2] / uv[:, :, 2:]).astype("float32"), None, cv2.INTER_LINEAR
    )
    labels = np.zeros(tile.shape[:2], np.uint8)
    bg, fg = np.zeros((1, 65), float), np.zeros((1, 65), float)
    cv2.grabCut(tile, labels, (16, 16, 72, 72), bg, fg, 4, cv2.GC_INIT_WITH_RECT)
    count, lbl, stats, centers = cv2.connectedComponentsWithStats(np.uint8((labels & 1) != 0))
    candidates = [
        i
        for i in range(1, count)
        if 220 < stats[i, cv2.CC_STAT_AREA] < 3500 and np.linalg.norm(centers[i] - [51.5, 51.5]) < 15.0
    ]
    if not candidates:
        return None
    i = max(candidates, key=lambda j: stats[j, cv2.CC_STAT_AREA])
    left, top, width, height, _ = stats[i]
    cx, cy = left + (width - 1) / 2, top + (height - 1) / 2
    mask = np.uint8(lbl == i)
    M = cv2.getRotationMatrix2D((cx, cy), -angle, 0.001 / PIXEL_M)
    M[:, 2] += [63.5 - cx, 63.5 - cy]
    glyph = cv2.warpAffine(mask, M, (128, 128), flags=cv2.INTER_NEAREST)
    if glyph.sum() < 0.92 * mask.sum() * 4:
        return None
    return np.packbits(glyph).tobytes().hex(), x + (cx - 51.5) * 0.001, y - (cy - 51.5) * 0.001


def fit_strokes(tiles, digit, angle):

    gradients = []
    for tile in tiles:
        lab = cv2.cvtColor(tile, cv2.COLOR_RGB2LAB).astype(np.float32)
        gx, gy = [cv2.Sobel(lab, cv2.CV_32F, dx, dy, ksize=3) for dx, dy in ((1, 0), (0, 1))]
        edge = np.sqrt((gx * gx + gy * gy).sum(2))
        edge = np.minimum(edge / max(8.0, np.percentile(edge, 91)), 1.0)
        gradients.append(cv2.GaussianBlur(edge, (5, 5), 1.0))
    image = np.ascontiguousarray(np.median(gradients, axis=0), np.float32)
    best = None
    for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
        for thick in (7, 12, 17):
            base = np.zeros((90, 90), np.uint8)
            cv2.putText(base, str(digit), (7, 70), font, 2.4, 1, thick)
            xx, yy, w, h = cv2.boundingRect(base)
            shape = base[yy : yy + h, xx : xx + w]
            for height in (40, 46, 52):
                for wide in (0.85, 1.03, 1.21):
                    width = int(round(height * w / h * wide))
                    if width > 65:
                        continue
                    part = cv2.resize(shape, (width, height), interpolation=cv2.INTER_NEAREST)
                    card = np.zeros((78, 78), np.uint8)
                    r, c = (78 - height) // 2, (78 - width) // 2
                    card[r : r + height, c : c + width] = part
                    for a in (angle - 10, angle, angle + 10):
                        M = cv2.getRotationMatrix2D((38.5, 38.5), a, 1)
                        mask = cv2.warpAffine(card, M, (78, 78), flags=cv2.INTER_NEAREST)
                        rim = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
                        similarity = cv2.matchTemplate(image[6:98, 6:98], rim, cv2.TM_CCORR) / max(1, rim.sum())
                        _, score, _, (left, top) = cv2.minMaxLoc(similarity)
                        if best is None or score > best[0]:
                            full = np.zeros((104, 104), np.uint8)
                            full[6 + top : 84 + top, 6 + left : 84 + left] = mask
                            best = score, full
    return best


def refine_rgb_strokes(tile, prior):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    labels = np.zeros(prior.shape, np.uint8)
    labels[cv2.dilate(prior, kernel) > 0] = cv2.GC_PR_BGD
    labels[prior > 0] = cv2.GC_PR_FGD
    labels[cv2.erode(prior, kernel) > 0] = cv2.GC_FGD
    bg, fg = np.zeros((1, 65), float), np.zeros((1, 65), float)
    cv2.grabCut(tile, labels, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
    return np.uint8(labels & 1)


def visible_holes(tile, mask, digit):

    limit = {0: 1, 4: 1, 6: 1, 8: 2, 9: 1}.get(digit, 0)
    if not limit:
        return mask
    luma = cv2.cvtColor(tile, cv2.COLOR_RGB2LAB)[:, :, 0]
    luma = cv2.GaussianBlur(luma, (3, 3), 0.7)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    darkness = cv2.morphologyEx(luma, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    outer, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = cv2.drawContours(np.zeros_like(mask), outer, -1, 1, -1)
    distance = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    interior = distance > 3
    if not interior.any():
        return mask
    threshold = max(8.0, np.percentile(darkness[interior], 84) * 0.70)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8((darkness > threshold) & (filled > 0)))
    holes = []
    for index in range(1, count):
        x, y, w, h, area = stats[index]
        if not (4 <= area <= 163 and min(w, h) > 0.38 * max(w, h) and area > 0.35 * w * h):
            continue
        region = labels == index
        strength = np.max(darkness[region])
        if np.percentile(distance[region], 8) >= 2 and strength > threshold * 1.45:
            holes.append((strength, index))
    refined = mask.copy()
    for _, index in sorted(holes, reverse=True)[:limit]:
        refined[labels == index] = 0
    return refined


_SEGMENTER = None


def metric_tile(camera, calibration, x, y, plane):
    from XPolicyLab.utils.process_data import decode_image_bit

    K = np.asarray(camera.get("intrinsic_matrix", calibration["K"]))
    E = np.asarray(camera.get("extrinsic_matrix", camera.get("extrinsics_matrix", calibration["T"])))
    rr, cc = np.mgrid[:104, :104]
    world = np.stack((x + (cc - 51.5) * 0.001, y - (rr - 51.5) * 0.001, np.full(rr.shape, plane)), axis=-1)
    uv = ((world - E[:3, 3]) @ E[:3, :3] * [1, -1, -1]) @ K.T
    uv = (uv[:, :, :2] / uv[:, :, 2:]).astype("float32")
    return cv2.remap(decode_image_bit(camera["color"]), uv, None, cv2.INTER_LINEAR)


def rgb_instance_masks(camera, wrists, profile, observations, out):
    from ..real_rsi_assets import model_path
    from PIL import Image
    import torch
    from transformers import Sam2Model, Sam2Processor

    global _SEGMENTER
    if _SEGMENTER is None:
        path = model_path("facebook__sam2.1-hiera-small")
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        _SEGMENTER = (
            Sam2Processor.from_pretrained(path, local_files_only=True),
            Sam2Model.from_pretrained(path, local_files_only=True).eval(),
        )
    processor, model = _SEGMENTER
    cal = json.loads((Path(__file__).resolve().parents[1] / "camera_calib.json").read_text())["cameras"]["cam_head"]
    tiles, refs = [], []
    for j, (d, x, y, a) in enumerate(observations):
        for name, cam in [("cam_head", camera), *wrists]:
            tile = metric_tile(cam, cal, x, y, profile["digit_m"])
            if (tile == 0).all(2).mean() < 0.02:
                tiles.append(tile)
                refs.append((j, name))
    if not tiles:
        return {}
    cols = int(np.ceil(np.sqrt(len(tiles))))
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * 104, cols * 104, 3), 128, np.uint8)
    boxes = []
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet[104 * r : 104 * r + 104, 104 * c : 104 * c + 104] = tile
        boxes.append([104 * c + 21, 104 * r + 20, 104 * c + 83, 104 * r + 84])
    inputs = processor(images=Image.fromarray(sheet), input_boxes=[boxes], return_tensors="pt")
    with torch.inference_mode():
        pred = model(**inputs, multimask_output=True)
    masks = processor.post_process_masks(pred.pred_masks.cpu(), inputs["original_sizes"])[0].numpy()
    candidates = {}
    priors = {
        j: fit_strokes([t for t, (k, n) in zip(tiles, refs) if k == j], observations[j][0], observations[j][3])
        for j, _ in refs
        if _ == "cam_head"
    }
    for i, (j, name) in enumerate(refs):
        d, x, y, a = observations[j]
        r, c = divmod(i, cols)
        options = candidates.setdefault(j, [])
        choices = [
            (sc, np.uint8(masks[i, idx, 104 * r : 104 * r + 104, 104 * c : 104 * c + 104]))
            for idx, sc in enumerate(pred.iou_scores[0, i].tolist())
            if sc >= 0.62
        ]
        prior = priors.get(j)
        if prior:
            choices = [
                (sc * 0.57 + 0.43 * np.count_nonzero(mask & prior[1]) / max(1, np.count_nonzero(mask | prior[1])), mask)
                for sc, mask in choices
            ]
            fitted = refine_rgb_strokes(tiles[i], prior[1])
            choices.append((0.73 + 0.16 * prior[0], fitted))
        for sc, mask in choices:
            mask = visible_holes(tiles[i], mask, d)
            yy, xx = np.nonzero(mask)
            if not (240 < len(xx) < 3500):
                continue
            cx, cy = (xx.min() + xx.max()) / 2, (yy.min() + yy.max()) / 2
            if np.hypot(cx - 51.5, cy - 51.5) > 18:
                continue
            M = cv2.getRotationMatrix2D((cx, cy), -float(a), 2.0)
            M[:, 2] += [63.5 - cx, 63.5 - cy]
            glyph = cv2.warpAffine(mask, M, (128, 128), flags=cv2.INTER_NEAREST)
            if glyph.sum() < 0.92 * len(xx) * 4:
                continue
            lab = cv2.cvtColor(tiles[i], cv2.COLOR_RGB2LAB)
            inner = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
            face = np.median(lab[inner if inner.any() else mask.astype(bool)], axis=0).tolist()
            options.append((sc, name, glyph, x + (cx - 51.5) * 0.001, y - (cy - 51.5) * 0.001, face))
    result, info = {}, {}
    for j, options in candidates.items():
        if not options:
            continue

        def support(candidate):
            sc, name, g, *_ = candidate
            agreement = max(
                (
                    np.count_nonzero(g & q) / max(1, np.count_nonzero(g | q))
                    for _, other, q, *_ in options
                    if other != name
                ),
                default=0.0,
            )
            return sc + 0.30 * agreement

        sc, name, g, x, y, face = max(options, key=support)
        result[j] = np.packbits(g).tobytes().hex(), x, y, face
        info[j] = dict(camera=name, score=sc, area_mm2=float(g.sum()) * 0.25)
    (out / "number_mask_sources.json").write_text(json.dumps(info, indent=2))
    return result


def scene_landmarks(camera, profile, out, loose_only=False):
    from XPolicyLab.utils.process_data import decode_image_bit

    rgb = decode_image_bit(camera["color"])
    h, w = rgb.shape[:2]
    _, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    request = (
        f"Use no tools. In this {w} by {h} image, locate each physical digit to be arranged on "
        "the round pads. Ignore printed numbers on props. Report [column,row,digit,rotation "
        "degrees from upright, positive counterclockwise] for each readable digit, and "
        "[column,row] for each empty circular target pad. Use original image pixels. Return "
        'only JSON {"digits":[...],"pads":[...]}.'
    )
    if loose_only:
        request = (
            f"Use no tools. In this {w} by {h} RGB photo find physical numeral toys lying "
            "outside the row of round pads. Inspect the floor of the workspace including the regions immediately "
            "beside and below the pads. Ignore printed numerals and other props. Return JSON "
            '{"digits":[[center_column,center_row,digit,rotation_degrees_counterclockwise_from_upright]],'
            '"pads":[]}. Omit toys you cannot see. Use pixels of the original image.'
        )
    cal = json.loads((Path(__file__).resolve().parents[1] / "camera_calib.json").read_text())["cameras"]["cam_head"]
    K = np.asarray(camera.get("intrinsic_matrix", cal["K"]))
    E = np.asarray(camera.get("extrinsic_matrix", camera.get("extrinsics_matrix", cal["T"])))

    def project(u, v, plane):
        if not (0 <= u < w and 0 <= v < h):
            raise ValueError("outside head view")
        ray = E[:3, :3] @ ((np.linalg.solve(K, [u, v, 1])) * [1, -1, -1])
        point = E[:3, 3] + ray * (plane - E[2, 3]) / ray[2]
        return list(map(float, point[:2]))

    digits, pads, record = [], [], {}
    try:
        raw = landmarks(png, request)
        record["readings"] = raw
        for u, v, d, a in raw["digits"]:
            if loose_only and isinstance(a, (int, float)) and np.isfinite(a):
                a = (float(a) + 180.0) % 360.0 - 180.0
            if type(d) == int and 0 <= d <= 9 and isinstance(a, (int, float)) and abs(a) <= 180:
                digits.append((d, *project(u, v, profile["digit_m"]), float(a)))
        pads = sorted(project(u, v, profile["pad_m"]) for u, v in raw["pads"])
    except Exception as exc:
        record["error"] = type(exc).__name__
    (out / "number_scene.json").write_text(json.dumps(record, indent=2))
    return digits, pads


def read_loose_digits(camera, row, out):
    if len(row["pads"]) < 2:
        return []
    target = out / "recovery_view"
    target.mkdir(exist_ok=True)
    profile = {"digit_m": row["digit_plane"], "pad_m": row["plane"]}
    found, _ = scene_landmarks(camera, profile, target, loose_only=True)
    try:
        segmented = rgb_instance_masks(camera, (), profile, found, target) if found else {}
    except (ValueError, RuntimeError, OSError, ImportError, cv2.error):
        segmented = {}
    results = []
    for j, (d, x, y, a) in enumerate(found):
        if d not in row["glyphs"]:
            continue
        near_pad = min((np.hypot(x - px, y - py) for px, py in row["pads"]), default=0.0)
        if near_pad <= row["pad_radius"]:
            continue
        if j in segmented:
            refined = segmented[j][:3]
        else:
            try:
                refined = focused_glyph(camera, row["digit_plane"], x, y, a)
            except (cv2.error, ValueError):
                refined = None
        score = 0.0
        if refined is not None:
            bits, cx, cy = refined

            def mask(data):
                return np.unpackbits(np.frombuffer(bytes.fromhex(data), np.uint8)).reshape(128, 128)

            reference = mask(row["glyphs"][d])
            observed = mask(bits)
            fits = []
            for angle in range(-180, 180, 5):
                M = cv2.getRotationMatrix2D((63.5, 63.5), angle, 1.0)
                rotated = cv2.warpAffine(observed, M, (128, 128), flags=cv2.INTER_NEAREST)
                overlap = np.count_nonzero(rotated & reference) / max(1, np.count_nonzero(rotated | reference))
                fits.append((overlap, angle))
            score = max(s for s, _ in fits)
            if score > 0.5:
                x, y = cx, cy
                delta = min((r for s, r in fits if s >= score - 0.015), key=abs)
                a = (a - delta + 180) % 360 - 180
        confirmed = False
        if score < 0.68:
            cal = json.loads((Path(__file__).resolve().parents[1] / "camera_calib.json").read_text())["cameras"]["cam_head"]
            tile = metric_tile(camera, cal, x, y, row["digit_plane"])
            enlarged = cv2.resize(tile, (312, 312), interpolation=cv2.INTER_CUBIC)
            _, png = cv2.imencode(".png", cv2.cvtColor(enlarged, cv2.COLOR_RGB2BGR))
            (target / f"crop_{j}.png").write_bytes(png.tobytes())
            try:
                read = landmarks(
                    png,
                    "Use no tools. Read the loose physical numeral toy near the center of "
                    "this close-up. Estimate the center of the toy's bounding box as x,y percentages of the "
                    "picture, excluding its shadow. Give rotation in degrees counterclockwise from upright. "
                    "Return JSON [digit, center_x_percent, center_y_percent, rotation], or [] if unclear.",
                )
                (target / f"crop_{j}.json").write_text(json.dumps(read))
                if isinstance(read, list) and len(read) == 4:
                    label, pcx, pcy, angle = read
                    if (
                        label == d
                        and all(isinstance(t, (float, int)) for t in (pcx, pcy, angle))
                        and np.hypot(pcx - 50, pcy - 50) * 0.00104 <= 0.01254
                        and np.isfinite(angle)
                    ):
                        x, y, a = (
                            x + (pcx - 50) * 0.00104,
                            y - (pcy - 50) * 0.00104,
                            (float(angle) + 180.0) % 360.0 - 180.0,
                        )
                        confirmed = True
            except (ValueError, TypeError, RuntimeError, OSError, subprocess.SubprocessError):
                pass
        results.append((d, float(x), float(y), float(a), float(score), confirmed))
    (target / "loose_digits.json").write_text(json.dumps(results, indent=2))
    return results


def measured_labels(profile, observations, scene, full, measured_strokes=()):
    if "stroke_spread" not in profile:
        return {}
    means = {int(k): value for k, value in profile["stroke_spread"].items()}
    locked = {}
    for j, (old, x, y, _) in enumerate(observations):
        whole = {d for d, cx, cy, _ in scene if np.hypot(cx - x, cy - y) <= 0.035}
        if not (whole | {old}).issubset({1, 7}):
            continue
        nearby = [r for cx, cy, r in measured_strokes if np.hypot(cx - x, cy - y) < 0.030]
        mid = (means[1] + means[7]) / 2
        early = float(np.median(nearby)) if nearby else None
        if early is not None and abs(early - mid) > abs(means[7] - means[1]) * 0.25:
            contour_label = min(means, key=lambda d: abs(early - means[d]))
            if whole == {contour_label}:
                locked[j] = contour_label
                continue
        if j not in full:
            continue
        bits = full[j][0]
        mask = np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8)).reshape(128, 128)
        ratio = axis_ratio(mask)
        if ratio is None:
            continue
        best = min(means, key=lambda d: abs(ratio - means[d]))
        if abs(ratio - means[best]) >= abs(means[7] - means[1]) * 0.25:
            continue
        if early is not None and (early - mid) * (means[best] - mid) <= 0:
            continue
        locked[j] = best
    return locked


def verify_scene_readings(camera, wrists, profile, observations, scene, out, locked=None):
    if not observations:
        return observations
    head = json.loads((Path(__file__).resolve().parents[1] / "camera_calib.json").read_text())["cameras"]["cam_head"]
    locked = locked or {}
    angles = (-30, -15, 0, 15, 30)
    size = 90
    sheet = np.full((len(observations) * 2 * size + 26, 5 * size + 40, 3), 230, np.uint8)
    for col in range(len(angles)):
        cv2.putText(sheet, str(col), (col * size + 80, 20), 0, 0.6, (0, 0, 0), 1)
    for row, (_, x, y, a) in enumerate(observations):
        views = [metric_tile(cam, head, x, y, profile["digit_m"]) for _, cam in wrists]
        views = [im for im in views if (im == 0).all(2).mean() < 0.02]
        main = metric_tile(camera, head, x, y, profile["digit_m"])
        other = max(views, key=lambda im: cv2.Laplacian(im[22:82, 22:82], cv2.CV_32F).var(), default=main)
        cv2.putText(sheet, str(row), (7, row * 2 * size + size + 26), 0, 0.7, (0, 0, 0), 2)
        for col, offset in enumerate(angles):
            matrix = cv2.getRotationMatrix2D((51.5, 51.5), -(a + offset), 1.28)
            matrix[:, 2] -= 7
            for sub, tile in enumerate((main, other)):
                r = (row * 2 + sub) * size + 26
                c = col * size + 40
                sheet[r : r + size, c : c + size] = cv2.warpAffine(tile, matrix, (size, size))
    _, png = cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    (out / "upright_choices.png").write_bytes(png.tobytes())
    result = list(observations)
    log = {"rgb_sha256": hashlib.sha256(png.tobytes()).hexdigest(), "stroke_labels": locked}
    try:
        raw = landmarks(
            png,
            "Use no tools. Each numbered row is one physical single-digit toy. "
            "In each column the same toy is digitally rotated. The two pictures per row "
            "are different cameras. Identify each physical toy ignoring row/column labels, "
            "and select the column where its digit looks most upright for reading normally, "
            "not leaning to either side. Distinguish 1 from 7 by its top bar. "
            "Return only a JSON array of [row index, digit, column index].",
        )
        log["readings"] = raw
        for row, digit, col in raw:
            if not all(type(n) == int for n in (row, digit, col)) or not (
                0 <= row < len(result) and 0 <= col < len(angles)
            ):
                continue
            old, x, y, a = observations[row]
            labels = {s for s, sx, sy, _ in scene if np.hypot(x - sx, y - sy) < 0.035} | {old}
            if len(labels) > 1 and row in locked:
                selected = locked[row]
            elif digit in labels or digit == locked.get(row):
                selected = digit
            else:
                selected = old
            heading = a + angles[col]
            if digit != selected and selected == locked.get(row):
                matching = [angle for d, sx, sy, angle in scene if d == selected and np.hypot(x - sx, y - sy) < 0.035]
                if len(matching) == 1:
                    heading = matching[0]
            result[row] = selected, x, y, heading
    except (ValueError, TypeError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        log["error"] = type(exc).__name__
    (out / "upright_choices.json").write_text(json.dumps(log, indent=2))
    return result


def fuse_scene_digits(crops, scene, pads):

    pairs = sorted(
        (np.hypot(cx - x, cy - y), i, j)
        for i, (_, cx, cy, _) in enumerate(crops)
        for j, (_, x, y, _) in enumerate(scene)
    )
    matches, used = {}, set()
    for distance, i, j in pairs:
        if distance <= 0.050 and i not in used and j not in matches:
            matches[j] = i
            used.add(i)
    result = []
    for j, (digit, x, y, angle) in enumerate(scene):
        if j in matches:
            old, _, _, angle = crops[matches[j]]
            result.append((old, x, y, angle))
        else:
            result.append((digit, x, y, angle))
    if len(scene) != len(pads) or len(pads) < 2:
        result.extend(item for i, item in enumerate(crops) if i not in used)
    return result


def scene_obstacles(camera, wrists, calibration, table, height_tolerance):
    from XPolicyLab.utils.process_data import decode_image_bit

    sift = cv2.SIFT_create(contrastThreshold=0.012)

    def features(name, view):
        cal = calibration[name]
        K = np.asarray(view.get("intrinsic_matrix", cal["K"]))
        E = np.asarray(view["extrinsic_matrix"] if "extrinsic_matrix" in view else cal["T"])
        projection = K @ np.diag([1.0, -1.0, -1.0]) @ np.linalg.inv(E)[:3]
        gray = cv2.cvtColor(decode_image_bit(view["color"]), cv2.COLOR_RGB2GRAY)
        points, descriptors = sift.detectAndCompute(gray, None)
        return np.array([point.pt for point in points]), descriptors, projection

    head, desc, P = features("cam_head", camera)
    raised = []
    if desc is None or len(desc) < 2:
        return raised
    for name, wrist in wrists:
        points, other, Q = features(name, wrist)
        if other is None or len(other) < 2:
            continue
        matcher = cv2.BFMatcher()
        reverse = {
            m.queryIdx: m.trainIdx for m, n in matcher.knnMatch(other, desc, k=2) if m.distance < 0.8 * n.distance
        }
        pairs = [
            (m.queryIdx, m.trainIdx)
            for m, n in matcher.knnMatch(desc, other, k=2)
            if m.distance < 0.8 * n.distance and reverse.get(m.trainIdx) == m.queryIdx
        ]
        if not pairs:
            continue
        i, j = np.asarray(pairs).T
        u, v = head[i], points[j]
        homogeneous = cv2.triangulatePoints(P, Q, u.T, v.T).T
        finite = abs(homogeneous[:, 3]) > 1.0e-6
        world = homogeneous[finite] / homogeneous[finite, 3:]
        hp, wp = world @ P.T, world @ Q.T
        err = np.maximum(
            np.linalg.norm(hp[:, :2] / hp[:, 2:] - u[finite], axis=1),
            np.linalg.norm(wp[:, :2] / wp[:, 2:] - v[finite], axis=1),
        )
        valid = (err < 1.0) & (world[:, 2] > table + height_tolerance) & (hp[:, 2] > 0) & (wp[:, 2] > 0)
        raised.extend(world[valid, :3].tolist())
    return raised


def observation_sites(camera, calibration, state, profile, readings, pads, out):
    """Place each idle gripper outside the current head-camera sight lines."""
    objects = [r[1:3] for r in readings]
    if not pads and not objects:
        return {}
    from pyrualean.hosts import robodojo_kinematics as kin

    xy = np.asarray(list(pads) + objects)
    table = profile["table_m"]
    surface = max(profile["digit_m"], profile["pad_m"])
    baseline = np.linalg.norm(kin._BASE_T["left"][:2, 3] - kin._BASE_T["right"][:2, 3])
    spacing = (
        float(np.median(np.linalg.norm(np.diff(sorted(pads), axis=0), axis=1))) if len(pads) > 1 else 0.15 * baseline
    )
    origin = np.asarray(camera.get("extrinsic_matrix", calibration["cam_head"]["T"]))[:3, 3]
    rays = np.c_[xy, np.full(len(xy), surface)] - origin
    sites, details = {}, {}
    for arm in kin.ARMS:
        base = kin._BASE_T[arm][:2, 3]
        seed = np.asarray(state[arm + "_arm_joint_state"]).reshape(6)
        survey = kin.tcp(kin.fk(arm, seed))
        options = []
        for blend in (0.30, 0.50, 0.70):
            dest = base + blend * (survey[:2] - base)
            for lift in (1.7, 2.3, 3.0):
                pose = np.eye(4)
                pose[:3, :3] = kin.orientation(60.0, 0.0, 0.0)
                pose[:3, 3] = [*dest, surface + lift * spacing]
                ik = kin.solve(arm, pose, seed, iterations=60)
                if not ik.ok or ik.collides:
                    continue
                chain = np.vstack(([m[:3, 3] for m in kin.frames(arm, ik.q)], pose[:3, 3]))
                samples = (
                    chain[:-1, None, :] + np.linspace(0.0, 1.0, 7)[None, :, None] * np.diff(chain, axis=0)[:, None, :]
                ).reshape(-1, 3)
                disp = samples[:, None, :] - origin
                t = np.clip((disp * rays).sum(2) / (rays * rays).sum(1), 0.0, 1.0)
                gap = np.linalg.norm(disp - t[:, :, None] * rays, axis=2).min()
                if gap <= 0.55 * spacing:
                    continue
                options.append((float(gap), pose[:3, 3].tolist()))
        options.sort(reverse=True)

        sites[arm] = [xyz for _, xyz in options[:2]] + [survey.tolist()]
        details[arm] = {"public_survey_tcp": survey.tolist(), "measured_base": base.tolist(), "accepted": options}
    (out / "observation_sites.json").write_text(
        json.dumps(dict(table_m=table, pad_spacing_m=spacing, sites=sites, geometry=details), indent=2)
    )
    return sites


def shared_sites(camera, wrists, calibration, state, profile, readings, pads, glyphs, out):
    if not readings or not pads or not glyphs:
        return []
    from pyrualean.hosts import robodojo_kinematics as kin

    objects = np.asarray([[x, y] for _, x, y, _ in readings])
    supports = np.asarray(pads)
    table = profile["table_m"]
    radii = []
    for bits in glyphs.values():
        rows, cols = np.nonzero(np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8)).reshape(128, 128))
        if len(rows):
            radii.append(float(np.max(np.hypot(rows - 63.5, cols - 63.5))) * PIXEL_M)
    if not radii:
        return []
    radius = max(radii)
    height = max(0.005, profile["digit_m"] - table)
    raised = np.asarray(scene_obstacles(camera, wrists, calibration, table, height), float).reshape(-1, 3)
    bases = np.asarray([kin._BASE_T[arm][:2, 3] for arm in kin.ARMS])
    xy = np.vstack((objects, supports))
    sites = []
    for x in np.arange(xy[:, 0].min() - radius, xy[:, 0].max() + radius, radius):
        for y in np.arange(xy[:, 1].min() - radius, xy[:, 1].max() + radius, radius):
            pt = np.array([x, y])
            gaps = [
                np.linalg.norm(objects - pt, axis=1).min() - radius,
                np.linalg.norm(supports - pt, axis=1).min() - radius,
            ]
            if len(raised):
                gaps.append(np.linalg.norm(raised[:, :2] - pt, axis=1).min())
            clearance = min(gaps)
            if clearance < radius + 0.005:
                continue
            reach = np.linalg.norm(bases - pt, axis=1)
            priority = min(clearance, 2.0 * radius) - abs(reach[0] - reach[1]) - 0.25 * np.linalg.norm(pt - xy.mean(0))
            sites.append((float(priority), float(clearance), float(x), float(y)))
    seeds = {arm: np.asarray(state[arm + "_arm_joint_state"]).reshape(6) for arm in kin.ARMS}
    low = max(profile["digit_m"] + 0.005, table + kin.TIP_OFFSET - kin.TCP_OFFSET + 0.0025)
    high = low + 2 * radius
    verified = []
    for _, clearance, x, y in sorted(sites, reverse=True)[:32]:
        if any(np.hypot(x - row[0], y - row[1]) < radius for row in verified):
            continue
        directions = []
        warm = dict(seeds)
        for yaw in range(-90, 91, 10):
            pose = np.eye(4)
            pose[:3, :3] = kin.orientation(90.0, float(yaw), 0.0)
            ok = True
            for arm in kin.ARMS:
                seed = warm[arm]
                for z in (high, (high + low) / 2, low):
                    pose[:3, 3] = [x, y, z]
                    ik = kin.solve(arm, pose, seed, iterations=42)
                    if not ik.ok or ik.collides:
                        ok = False
                        break
                    if len(raised):
                        frames = kin.frames(arm, ik.q)
                        ends = np.vstack(([frame[:3, 3] for frame in frames], pose[:3, 3]))
                        segments = np.diff(ends, axis=0)
                        rel = raised[:, None, :] - ends[None, :-1, :]
                        along = np.clip((rel * segments).sum(2) / np.maximum((segments**2).sum(1), 1.0e-12), 0, 1)
                        distances = np.linalg.norm(rel - along[:, :, None] * segments, axis=2)
                        if distances.min() < radius:
                            ok = False
                            break
                    seed = ik.q
                if ok:
                    warm[arm] = seed
                if not ok:
                    break
            if ok:
                directions.append(yaw)
        if directions:
            verified.append([x, y, clearance, directions])
        if len(verified) >= 8:
            break
    record = dict(
        table_m=table,
        bases_xy=bases.tolist(),
        silhouette_radius_m=radius,
        sampled_heights_m=[high, (high + low) / 2, low],
        triangulated_obstacles=len(raised),
        candidates=len(sites),
        verified=verified,
    )
    (out / "number_shared_reach.json").write_text(json.dumps(record, indent=2))
    return verified


def read_pad_row(camera, pads, plane, out, references=()):
    """Measure the pad contents from a fresh head image with both arms parked."""
    if not pads:
        return []
    cal = json.loads((Path(__file__).resolve().parents[1] / "camera_calib.json").read_text())["cameras"]["cam_head"]
    angles = (-60, -40, -20, 0, 20, 40, 60)
    side, left, top = 104, 265, 25
    sheet = np.full((top + len(pads) * side, left + side * len(angles), 3), 235, np.uint8)
    cv2.putText(sheet, "reference", (29, 18), 0, 0.52, (0, 0, 0), 1)
    cv2.putText(sheet, "current", (154, 18), 0, 0.52, (0, 0, 0), 1)
    for j in range(len(angles)):
        cv2.putText(sheet, str(j), (left + side * j + 48, 18), 0, 0.6, (0, 0, 0), 1)
    for i, (x, y) in enumerate(pads):
        tile = metric_tile(camera, cal, x, y, plane)
        y0 = top + i * side
        if i < len(references):
            sheet[y0 : y0 + side, 25 : 25 + side] = references[i]
        sheet[y0 : y0 + side, 143 : 143 + side] = tile
        cv2.putText(sheet, str(i), (4, y0 + 54), 0, 0.55, (0, 0, 0), 1)
        for j, angle in enumerate(angles):
            rot = cv2.getRotationMatrix2D((51.5, 51.5), -angle, 1.0)
            c = left + j * side
            sheet[y0 : y0 + side, c : c + side] = cv2.warpAffine(tile, rot, (side, side))
    _, png = cv2.imencode(".png", cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    (out / "pad_row_rgb.png").write_bytes(png.tobytes())
    report = {"input_sha256": hashlib.sha256(png.tobytes()).hexdigest(), "angles": angles}
    poses = []
    try:
        raw = landmarks(
            png,
            "Use no tools. Each numbered row shows one circular pad on a robot table. "
            "The reference picture shows the intended toy digit at its initially observed upright orientation. The current picture shows the actual pad now. Columns 0 through 6 show this current picture rotated. "
            "Read the physical toy digit in each row, or -1 for an empty pad, or -2 for an ambiguous/stacked/mirrored object. "
            "Select the rotated column in which the digit is most naturally upright. Use column 3 if upright in the original picture. "
            "For a 0 or 8 a half turn is equivalent. In the unrotated current picture estimate the center of the toy's bounding box as percentages "
            "of that picture's width and height, 50,50 is the picture center. Ignore the toy shadow and the pad in measuring this center. "
            "If a numeral is recognizably the back face (mirror of the reference even after rotation), mark -2. Return JSON only, a list of [row, digit, upright_column, center_x_percent, center_y_percent].",
        )
        report["response"] = raw
        seen = set()
        for i, d, c, px, py in raw:
            if not all(type(n) is int for n in (i, d, c)) or not 0 <= i < len(pads) or i in seen:
                continue
            if not -2 <= d <= 9 or not 0 <= c < len(angles) or not 10 <= px <= 90 or not 10 <= py <= 90:
                continue
            x, y = pads[i]
            poses.append((i, d, angles[c], x + (float(px) - 50) * 0.00104, y - (float(py) - 50) * 0.00104))
            seen.add(i)
    except (ValueError, TypeError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        report["error"] = type(exc).__name__
    report["poses"] = poses
    (out / "pad_row_readings.json").write_text(json.dumps(report, indent=2))
    return sorted(poses)


def survey_code(bridge, initial, out, task, row_state=None):
    RANDOM_VARIANT = task.endswith("_random")
    from ..model import pose_matrix

    profile = json.loads(Path(__file__).with_name("number_rgb_planes.json").read_text())[task]
    planes = (profile["table_m"], profile["pad_m"], profile["digit_m"])
    obs = bridge.get_obs()
    calibration = json.loads((Path(__file__).resolve().parents[1] / "camera_calib.json").read_text())["cameras"]
    wrists = []
    for name in ("cam_right_wrist", "cam_left_wrist"):
        cal = calibration[name]
        if name in obs["vision"] and cal["ee_key"] in obs["state"]:
            E = pose_matrix(obs["state"][cal["ee_key"]]) @ np.asarray(cal["mount"])
            wrists.append((name, {**obs["vision"][name], "intrinsic_matrix": cal["K"], "extrinsic_matrix": E}))
    camera = obs["vision"].get("cam_head", initial)
    if RANDOM_VARIANT:
        measured_strokes = []
        glyphs, observations = read_digits(
            camera, out, wrists, plane=profile["digit_m"], measured_strokes=measured_strokes
        )
    else:
        glyphs, observations = read_digits(camera, out, wrists, plane=profile["digit_m"])
    pads = []
    if not RANDOM_VARIANT:
        extra, handoff_pads = scene_landmarks(camera, profile, out) if observations else ([], [])
    if task.endswith("_random") or any((d not in glyphs for (d, *_) in observations)):
        if RANDOM_VARIANT:
            extra, pads = scene_landmarks(camera, profile, out)
            observations = fuse_scene_digits(observations, extra, pads)
            for j, (d, x, y, a) in enumerate(observations):
                if d in glyphs:
                    continue
                focus = focused_glyph(camera, profile["digit_m"], x, y, a)
                if focus is not None:
                    bits, x, y = focus
                    glyphs[d] = bits
                    observations[j] = d, x, y, a
        else:
            pads = handoff_pads
            for d, x, y, a in extra:
                if all(np.hypot(x - px, y - py) > 0.035 for _, px, py, _ in observations):
                    observations.append((d, x, y, a))
    if RANDOM_VARIANT:
        faces = {}
        if task.endswith("_random"):
            try:
                full = rgb_instance_masks(camera, wrists, profile, observations, out)
                locked = measured_labels(profile, observations, extra, full, measured_strokes)
                revised = verify_scene_readings(camera, wrists, profile, observations, extra, out, locked)
                for j, (bits, x, y, face) in full.items():
                    d, _, _, a = revised[j]
                    old_angle = observations[j][3]
                    if a != old_angle:
                        mask = np.unpackbits(np.frombuffer(bytes.fromhex(bits), np.uint8)).reshape(128, 128)
                        matrix = cv2.getRotationMatrix2D((63.5, 63.5), old_angle - a, 1.0)
                        upright = cv2.warpAffine(mask, matrix, (128, 128), flags=cv2.INTER_NEAREST)
                        if upright.sum() >= 0.94 * mask.sum():
                            bits = np.packbits(upright).tobytes().hex()
                        else:
                            a = old_angle
                    observations[j] = d, x, y, a
                    glyphs[d] = bits
                    faces[d] = face
            except Exception as exc:
                (out / "number_mask_error.txt").write_text(type(exc).__name__)
        sites = shared_sites(camera, wrists, calibration, obs["state"], profile, observations, pads, glyphs, out)
        if row_state is not None:
            cal = calibration["cam_head"]
            references = []
            for d, x, y, a in sorted(observations, key=lambda r: -r[0]):
                tile = metric_tile(camera, cal, x, y, profile["digit_m"])
                rot = cv2.getRotationMatrix2D((51.5, 51.5), -a, 1.0)
                references.append(cv2.warpAffine(tile, rot, (104, 104)))
            row_state.update(
                pads=pads,
                plane=profile["pad_m"] + profile["digit_m"] - profile["table_m"],
                references=references,
                digit_plane=profile["digit_m"],
                glyphs=glyphs,
                pad_radius=0.5 * min((np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pads, pads[1:])), default=0.0),
            )
        views = observation_sites(camera, calibration, obs["state"], profile, observations, pads, out)
        return f"RANDOM_VARIANT = {RANDOM_VARIANT!r}\nOBSERVATION_SITES = {views!r}\nSHARED_SITES = {sites!r}\nLIVE_FACE = {faces!r}\nSCENE_PADS = {pads!r}\nRGB_PLANES = {planes!r}\nLIVE_GLYPHS = {glyphs!r}\nLIVE_READINGS = {observations!r}\n"
    else:
        sites = shared_sites(
            camera, wrists, calibration, obs["state"], profile, observations, handoff_pads, glyphs, out
        )
        views = observation_sites(camera, calibration, obs["state"], profile, observations, handoff_pads, out)
        contacts = {int(d): value for d, value in profile.get("training_contact", {}).items()}
        return f"RANDOM_VARIANT = {RANDOM_VARIANT!r}\nTRAINING_CONTACT = {contacts!r}\nOBSERVATION_SITES = {views!r}\nSHARED_SITES = {sites!r}\nSCENE_PADS = {pads!r}\nRGB_PLANES = {planes!r}\nLIVE_GLYPHS = {glyphs!r}\nLIVE_READINGS = {observations!r}\n"
