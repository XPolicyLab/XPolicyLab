import os
import time

import cv2
import numpy as np

from robo import calib, geometry, segment, self_mask, shape_fit

MIN_SHARE = 0.5
SECOND_SHARE = 0.6
SWEEP_LEVELS = 24
SWEEP_MARGIN = 0.02
MIN_SWEEP = 0.05
PATH_TOL = 0.4
CUT_IOU = 0.75
SIBLING_SIZE = 0.1
MAX_SIBLINGS = 2
APPROX_H = (0.02, 0.06)
ROBOT_SHARE = 0.5
HIDDEN_PX = 30
HINT_PX = 40
HINT_TIE_PX = 4
ORDER = ("head", "left", "right")

_default = None


def default_segmenter():
    global _default
    if _default is None:
        _default = segment.Segmenter(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                  "checkpoints", "sam3"))
    return _default


def _clean(x, nd=4):
    if isinstance(x, dict):
        return {str(k): _clean(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist(), nd)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return round(float(x), nd) if np.isfinite(x) else None
    return x


def _centroid(mask):
    rows, cols = np.nonzero(mask)
    return float(cols.mean()), float(rows.mean())


def _rough_xy(cam, mask):
    p, ok = geometry.ray_plane(*cam.rays([_centroid(mask)]), geometry.TABLE_Z)
    return p[0, :2] if ok[0] else None


def _shadow(cam, mask):
    ys, xs = np.nonzero(mask)
    idx = np.linspace(0, len(xs) - 1, min(len(xs), 4000)).astype(int)
    p, ok = geometry.ray_plane(*cam.rays(np.c_[xs[idx], ys[idx]]), geometry.TABLE_Z)
    if not ok.all():
        return None
    foot = cam.center[:2]
    d = p[:, :2].mean(0) - foot
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    return foot, d, n, (p[:, :2] - foot) @ d, (p[:, :2] - foot) @ n


def _height_bound(cam, mask):
    s = _shadow(cam, mask)
    hc = cam.center[2] - geometry.TABLE_Z
    if s is None or hc <= 0:
        return shape_fit.MAX_H
    r = np.linalg.norm(np.c_[s[3], s[4]], axis=1)
    return float(np.clip(hc * (1 - r.min() / r.max()) + SWEEP_MARGIN, MIN_SWEEP, shape_fit.MAX_H))


def _approx(cam, mask, h_max):
    s = _shadow(cam, mask)
    hc = cam.center[2] - geometry.TABLE_Z
    if s is None or hc <= 0:
        return None
    foot, d, n, along, across = s
    q = foot + d * (along.max() - np.ptp(across) / 2) + n * (across.max() + across.min()) / 2
    at = lambda h: foot + (q - foot) * (1 - h / hc)  # noqa: E731
    lo, hi = APPROX_H[0], max(h_max, APPROX_H[0])
    return at(np.clip(APPROX_H[1], lo, hi)), [at(lo), at(hi)]


def _pick(found, hint):
    d = [segment.distance(f["mask"], hint) for f in found]
    order = np.argsort(d)
    if d[order[0]] > HINT_PX:
        return None, {"code": "not_found", "message": f"nothing matching the text within {HINT_PX} px of hint "
                      f"{[round(float(h)) for h in hint]}; see candidates"}
    if d[order[0]] > 0 and len(d) > 1 and d[order[1]] - d[order[0]] < HINT_TIE_PX:
        return None, {"code": "ambiguous", "message": f"hint is between candidates {order[0] + 1} and "
                      f"{order[1] + 1}; put it inside one"}
    return int(order[0]), None


def _sweep(cam_a, mask, cam_b, z_max=None):
    z_max = shape_fit.MAX_H if z_max is None else z_max
    ys, xs = np.nonzero(mask)
    quad = np.array([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]], float)
    m8 = mask.astype(np.uint8)
    out = np.zeros((cam_b.height, cam_b.width), np.uint8)
    for z in np.linspace(geometry.TABLE_Z - 0.01, geometry.TABLE_Z + z_max, SWEEP_LEVELS):
        p, ok = geometry.ray_plane(*cam_a.rays(quad), z)
        if not ok.all():
            continue
        uv, depth = cam_b.project(p)
        if (depth < 0.01).any():
            continue
        H = cv2.getPerspectiveTransform(quad.astype(np.float32), uv.astype(np.float32))
        out |= cv2.warpPerspective(m8, H, (cam_b.width, cam_b.height), flags=cv2.INTER_NEAREST)
    return out.astype(bool)


def _centre_path(cam_a, mask, z_max):
    o, d = cam_a.rays([_centroid(mask)])
    pts = [geometry.ray_plane(o, d, geometry.TABLE_Z + z)[0][0] for z in np.linspace(0.0, z_max / 2, 16)]
    s = _shadow(cam_a, mask)
    extent = max(z_max / 2, 0.0 if s is None else np.ptp(s[4]) / 2)
    return np.array([p for p in pts if np.isfinite(p).all()]).reshape(-1, 3), extent


def _path_gap(path, cam_b, mask):
    uv, depth = cam_b.project(path)
    keep = depth > 0.01
    uv, depth = uv[keep], depth[keep]
    if not len(uv):
        return np.inf
    iu, iv = np.round(uv).astype(int).T
    inside = (iu >= 0) & (iu < mask.shape[1]) & (iv >= 0) & (iv < mask.shape[0])
    if mask[iv[inside], iu[inside]].any():
        return 0.0
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = np.concatenate([x[:, 0] for x in cs]).astype(float)
    px = np.sqrt(((uv[:, None] - c[None]) ** 2).sum(-1)).min(1)
    return float((px * depth / cam_b.K[0, 0]).min())


def _match(region, found, path=None, cam_b=None):
    share = np.array([(region & f["mask"]).sum() / f["mask"].sum() for f in found])
    if not len(share):
        return None
    if path is not None:
        for i, f in enumerate(found):
            if share[i] >= MIN_SHARE and _path_gap(path[0], cam_b, f["mask"]) > PATH_TOL * path[1]:
                share[i] = 0.0
    order = np.argsort(share)[::-1]
    best = share[order[0]]
    if best < MIN_SHARE or (len(share) > 1 and share[order[1]] >= SECOND_SHARE * best):
        return None
    return int(order[0])


def _cut(cam, mask, occluder=None):
    v = shape_fit.View(cam, mask, occluder)
    return v.truncated or v.occluded


def _save_masks(overlay_path, found):
    labels = np.zeros(found[0]["mask"].shape, np.uint8)
    for i in range(min(len(found), 255) - 1, -1, -1):
        labels[found[i]["mask"]] = i + 1
    root, _ = os.path.splitext(str(overlay_path))
    path = root + "_mask.png"
    cv2.imwrite(path, labels)
    return path


def _draw(path, image, found, chosen, fit_result, cam, hint):
    segment.overlay(image, found, path, hint=hint)
    if fit_result is None:
        return
    img = cv2.imread(str(path))
    sil = shape_fit.silhouette(fit_result, cam, cam.height, cam.width)
    contours, _ = cv2.findContours(sil.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(img, contours, -1, (255, 255, 255), 1, cv2.LINE_AA)
    uv, _ = cam.project(np.array([fit_result["center_xyz"]]))
    cv2.drawMarker(img, tuple(int(round(c)) for c in uv[0]), (255, 255, 255), cv2.MARKER_TILTED_CROSS, 10, 2)
    x0, y0, x1, y1 = found[chosen]["box"]
    cv2.putText(img, "chosen", (x0, min(y1 + 14, img.shape[0] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255),
                1, cv2.LINE_AA)
    cv2.imwrite(str(path), img)


def locate(images, state, text, hint=None, segmenter=None, height=None, overlay_path=None):
    t0 = time.time()
    seg = segmenter or default_segmenter()
    names = [n for n in ORDER if images.get(n) is not None]
    cams = calib.cameras(state)
    cams = {n: cams[n] for n in names}
    robot = self_mask.robot_masks(state, cams)
    body = self_mask.robot_masks(state, cams, sweep=False)
    found = {}
    for n in names:
        fs = seg.segment(images[n], text, hint=hint if n == "head" else None)
        found[n] = [f for f in fs if (f["mask"] & body[n]).sum() < ROBOT_SHARE * f["mask"].sum()]
    start = "head" if found.get("head") else max(
        (n for n in names if found[n]), key=lambda n: found[n][0]["score"], default=None)
    out = {"ok": False, "text": text, "camera": start, "candidates": [], "chosen": None, "overlay": None}

    def finish(error=None, result=None, chosen=None):
        out["time_s"] = round(time.time() - t0, 2)
        if error:
            out["error"] = error
        if overlay_path is not None and start is not None:
            _draw(overlay_path, images[start], found[start], chosen, result, cams[start],
                  hint if start == "head" else None)
            out["overlay"] = str(overlay_path)
            if found[start]:
                out["mask"] = _save_masks(overlay_path, found[start])
        return _clean(out)

    if start is None:
        return finish({"code": "not_found", "message": f"no {text!r} in {', '.join(names)}; try other words"})
    for i, f in enumerate(found[start]):
        xy = _rough_xy(cams[start], f["mask"])
        out["candidates"].append({"index": i + 1, "score": f["score"], "box": list(f["box"]),
                                  "uv": [round(c) for c in _centroid(f["mask"])],
                                  "table_xy": None if xy is None else xy})
    chosen = 0
    if hint is not None and start == "head":
        chosen, error = _pick(found["head"], hint)
        if error:
            return finish(error)
    out["chosen"] = chosen + 1
    others = lambda n, keep: robot[n] | np.any([f["mask"] for j, f in enumerate(found[n]) if j != keep]  # noqa: E731
                                               + [np.zeros_like(robot[n])], axis=0)

    def views_of(i):
        masks, occ = {start: found[start][i]["mask"]}, {start: others(start, i)}
        near = cv2.dilate(masks[start].astype(np.uint8), np.ones((2 * HIDDEN_PX + 1,) * 2, np.uint8)).astype(bool)
        reach = masks[start] | (robot[start] & near)
        z_max = shape_fit.MAX_H if _cut(cams[start], masks[start]) else _height_bound(cams[start], reach)
        path = _centre_path(cams[start], masks[start], z_max)
        for n in names:
            if n != start and found[n]:
                j = _match(_sweep(cams[start], reach, cams[n], z_max), found[n], path, cams[n])
                if j is not None:
                    masks[n], occ[n] = found[n][j]["mask"], others(n, j)
        return masks, occ

    def joint(masks, occ):
        keep = list(masks)
        while len(keep) > 1:
            try:
                r = shape_fit.fit({n: cams[n] for n in keep}, {n: masks[n] for n in keep},
                                  occluders={n: occ[n] for n in keep})
            except ValueError:
                return None
            if r["views"] < 2:
                return None
            iou = dict(zip(keep, r["iou"]))
            bad = [n for n in keep if n != start and iou[n] is not None and iou[n] < CUT_IOU
                   and _cut(cams[n], masks[n], occ[n])]
            if not bad:
                if len(keep) < len(masks):
                    r["note"] = "; ".join(x for x in (r["note"], "cut view(s) " + ", ".join(
                        n for n in masks if n not in keep) + f" off the fit (IoU < {CUT_IOU}), dropped") if x)
                return r, keep
            keep.remove(min(bad, key=iou.get))
        return None

    masks, occ = views_of(chosen)
    try:
        result, source = None, "measured"
        if len(masks) > 1:
            j = joint(masks, occ)
            if j:
                result, used = j
        if result is None and height:
            result = shape_fit.fit({start: cams[start]}, {start: masks[start]}, occluders={start: occ[start]},
                                   height=height)
            used, source = [start], "given"
        if result is None:
            sibs = sorted((k for k in range(len(found[start])) if k != chosen), key=lambda k: -found[start][k]["score"])
            tried = 0
            for k in sibs:
                if tried == MAX_SIBLINGS:
                    break
                m2, o2 = views_of(k)
                if len(m2) < 2:
                    continue
                tried += 1
                j = joint(m2, o2)
                if not j:
                    continue
                sib = j[0]
                r = shape_fit.fit({start: cams[start]}, {start: masks[start]}, occluders={start: occ[start]},
                                  height=sib["height_m"])
                if (r["shape"] == sib["shape"]
                        and abs(r["length_m"] - sib["length_m"]) <= SIBLING_SIZE * sib["length_m"]
                        and abs(r["width_m"] - sib["width_m"]) <= SIBLING_SIZE * sib["width_m"]):
                    result, used, source = r, [start], f"sibling {k + 1}"
                    result["note"] = "; ".join(x for x in (result["note"], (
                        f"height {sib['height_m']:.3f} m from candidate {k + 1} ({'+'.join(j[1])}), "
                        "taken as an identical object")) if x)
                    break
    except ValueError as exc:
        return finish({"code": "fit_failed", "message": f"could not measure the {text!r} masks: {exc}"}, chosen=chosen)
    if result is None:
        mask = masks[start]
        h_max = _height_bound(cams[start], mask)
        ap = _approx(cams[start], mask, h_max)
        if ap is not None:
            out["approx_xy"], out["approx_xy_range"] = ap[0], ap[1]
        return finish({"code": "needs_second_view", "message": (
            f"only the {start} camera sees this {text!r} and no identical object was measured in two views, "
            "so its height and distance are unknown"
            + ("" if ap is None else
               f": its centre is near approx_xy if it is {APPROX_H[1] * 100:.0f} cm tall, anywhere between "
               f"the two approx_xy_range points for heights {APPROX_H[0] * 100:.0f}-{h_max * 100:.0f} cm")
            + ". Move a wrist camera so it sees the object (e.g. above approx_xy) and call locate again, "
            "or pass height= from an earlier measurement of the same or an identical object")}, chosen=chosen)
    iou = {n: q for n, q in zip(used, result["iou"]) if q is not None}
    out.update({k: result[k] for k in ("center_xyz", "bottom_z", "top_z", "height_m", "length_m", "width_m",
                                       "yaw_deg", "grasp_yaw", "shape", "params")})
    out["quality"] = {"views": list(iou), "residual_px": result["residual_px"], "iou": iou,
                      "height_uncertain": result["height_uncertain"], "height_source": source,
                      "on_table": result["on_table"], "note": result["note"]}
    out["ok"] = True
    return finish(result=result, chosen=chosen)


def point_at(images, state, camera, uv, mask=None, z=None):
    t0 = time.time()
    names = [n for n in ORDER if images.get(n) is not None]
    cams = calib.cameras(state)
    r = geometry.point_at({n: cams[n] for n in names}, images, camera, uv, mask=mask, z=z)
    return _clean({**r, "time_s": time.time() - t0})


def table_plane(images, state):
    t0 = time.time()
    names = [n for n in ORDER if images.get(n) is not None]
    cams = calib.cameras(state)
    r = geometry.table_height({n: cams[n] for n in names}, images)
    return _clean({k: r[k] for k in ("z", "spread_mm", "n", "tilt_deg", "ok")} | {"time_s": time.time() - t0})
