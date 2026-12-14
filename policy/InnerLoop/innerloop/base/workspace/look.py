"""Measuring in the camera images: the outline of the thing at a pixel, and where a patch seen earlier is now.

Reading a pixel coordinate off a picture is good to a few pixels; these two helpers measure it instead, and they
run inside ``run_python`` without a planning round, so a loop can move, measure and move again.

``region(camera, seed_uv)`` returns the thing that contains the pixel ``seed_uv``: the pixels around it of similar
colour, stopped at image edges, without the thin bridges that join it to neighbours of the same colour (a thing
lying on a support of its colour, two things of one colour that touch). The result is a dict::

    {'ok': True, 'centroid_uv': [u, v], 'bbox_xyxy': [x0, y0, x1, y1], 'area_px': n,
     'axis_deg': a,            # direction of its long axis in the image, degrees from +u toward +v, 0..180
     'length_px': l, 'width_px': w,   # extents along and across that axis
     'extremes_uv': {'top': [u, v], 'bottom': ..., 'left': ..., 'right': ...,
                     'major_ends': [[u0, v0], [u1, v1]], 'minor_ends': [[u2, v2], [u3, v3]]},
     'touches_border': bool,   # cut by the image border (or by box): centroid and size are then of the visible part
     'mean_rgb': [r, g, b], 'camera': ..., 'source_observation_id': ..., 'mask': HxW bool array}

or ``{'ok': False, 'reason': ...}``. Printing it leaves the mask out. Pixels are original image pixels.

``segment(camera, box, seed_uv=None)`` segments a multi-coloured, patterned or shaded foreground object inside
``box = [x0, y0, x1, y1]`` against a textured or plain background using colour-distribution graph cut (GrabCut),
returning the same ``Region`` dict as ``region`` (including ``extremes_uv`` and ``mask``).

``find(camera, reference)`` returns where a patch of an earlier image appears in the current one:
``{'ok', 'center_uv', 'shift_px', 'score', 'scale'}``. ``reference`` is what ``obs.save_crop`` or ``region``
returned (camera, observation and box), or a dict with ``camera``, ``source_observation_id`` and ``bbox_xyxy``.

Neither knows what a thing is: the seed pixel or the patch says which thing is meant. Pure image operations
(OpenCV); no simulator state.
"""
import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - the workspace reports its runtime in python_environment.json
    cv2 = None

#: Lightness counts less than colour when two pixels are compared: shading and highlights change it most.
LIGHTNESS_WEIGHT = 0.45
#: Colour gradient (CIELAB units per pixel) at which a pixel counts as an image edge.
EDGE_GRADIENT = 25.0
#: A connection thinner than this share of the thing's own thickness at the seed is not part of it (in pixels,
#: between NECK_MIN_PX and NECK_MAX_PX).
NECK_SHARE, NECK_MIN_PX, NECK_MAX_PX = 0.35, 1.0, 12.0
#: The seed's surroundings searched for the thing's thickest part, and for a usable pixel when the seed itself
#: sits on an edge.
SEED_REACH_PX = 20
SEED_SNAP_PX = 4


class Region(dict):
    """A measured region; printing it leaves the mask out."""

    def __repr__(self):
        return repr({k: v for k, v in self.items() if k != 'mask'})

    __str__ = __repr__


def _need_cv2():
    if cv2 is None:
        raise RuntimeError('look needs OpenCV, which this workspace does not have (see python_environment.json)')


def _pixel(value, name, width, height):
    try:
        u, v = (float(x) for x in value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a pixel [u, v] in original image pixels') from None
    if not (np.isfinite([u, v]).all() and 0 <= u < width and 0 <= v < height):
        raise ValueError(f'{name} must lie inside the {width}x{height} image')
    return int(round(u)), int(round(v))


def _box(box, width, height):
    bounds = np.asarray(box)
    if bounds.shape != (4,) or bounds.dtype.kind not in 'iuf':
        raise ValueError('box must be four pixels (x0,y0,x1,y1); x1/y1 are exclusive')
    x0, y0, x1, y1 = [int(round(float(v))) for v in bounds]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f'box must be nonempty and inside the {width}x{height} image')
    return x0, y0, x1, y1


def _region_from_mask(pixels, mask, bounds_xyxy, **extra):
    ys, xs = np.nonzero(mask)
    cu, cv_ = float(xs.mean()), float(ys.mean())
    points = np.c_[xs - cu, ys - cv_].astype(np.float64)
    if len(points) >= 2:
        _, vectors = np.linalg.eigh(points.T @ points / len(points))
        major, minor = vectors[:, 1], vectors[:, 0]
        if major[0] < 0 or (major[0] == 0 and major[1] < 0):
            major = -major
        if major[0] * minor[1] - major[1] * minor[0] < 0:
            minor = -minor
    else:
        major, minor = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    along, across = points @ major, points @ minor
    x0, y0, x1, y1 = bounds_xyxy

    def _end_uv(proj, high):
        k = max(1, min(15, int(np.ceil(0.02 * len(proj)))))
        idx = np.argpartition(proj, len(proj) - k)[-k:] if high else np.argpartition(proj, k - 1)[:k]
        return [round(float(np.median(xs[idx])), 1), round(float(np.median(ys[idx])), 1)]

    top_i, bot_i = int(np.argmin(ys)), int(np.argmax(ys))
    left_i, right_i = int(np.argmin(xs)), int(np.argmax(xs))
    extremes = {
        'top': [int(xs[top_i]), int(ys[top_i])],
        'bottom': [int(xs[bot_i]), int(ys[bot_i])],
        'left': [int(xs[left_i]), int(ys[left_i])],
        'right': [int(xs[right_i]), int(ys[right_i])],
        'major_ends': [_end_uv(along, False), _end_uv(along, True)],
        'minor_ends': [_end_uv(across, False), _end_uv(across, True)],
    }
    return Region(ok=True, centroid_uv=[round(cu, 1), round(cv_, 1)],
                  bbox_xyxy=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                  area_px=int(mask.sum()),
                  axis_deg=round(float(np.degrees(np.arctan2(major[1], major[0])) % 180.0), 1),
                  length_px=round(float(np.ptp(along)) + 1.0, 1), width_px=round(float(np.ptp(across)) + 1.0, 1),
                  extremes_uv=extremes,
                  touches_border=bool(xs.min() <= x0 or ys.min() <= y0 or xs.max() >= x1 - 1 or ys.max() >= y1 - 1),
                  mean_rgb=[int(round(c)) for c in pixels[mask].mean(axis=0)],
                  mask=mask, **extra)


def region_of(image, seed_uv, tol=20.0, box=None):
    """``region`` on an RGB array (H, W, 3) uint8; see the module text."""
    _need_cv2()
    pixels = np.ascontiguousarray(np.asarray(image)[..., :3], dtype=np.uint8)
    if pixels.ndim != 3:
        raise ValueError('image must be an RGB array of shape (H, W, 3)')
    height, width = pixels.shape[:2]
    u0, v0 = _pixel(seed_uv, 'seed_uv', width, height)
    tol = float(tol)
    if not 2.0 <= tol <= 80.0:
        raise ValueError('tol is a colour distance in CIELAB units, 2..80 (20 suits one evenly coloured thing)')
    lab = cv2.cvtColor(cv2.bilateralFilter(pixels, 7, 30, 5), cv2.COLOR_RGB2LAB).astype(np.float32)
    gx, gy = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt((gx ** 2 + gy ** 2).sum(axis=2)) / 4.0
    inside = np.ones((height, width), bool)
    if box is not None:
        x0, y0, x1, y1 = _box(box, width, height)
        inside[:] = False
        inside[y0:y1, x0:x1] = True
        if not inside[v0, u0]:
            raise ValueError('seed_uv must lie inside box')
    yy, xx = np.ogrid[:height, :width]
    around = (xx - u0) ** 2 + (yy - v0) ** 2
    result = None
    # A thin thing is all edge: when the seed finds no room below the edge threshold, the threshold is relaxed.
    for edge in (EDGE_GRADIENT, 2 * EDGE_GRADIENT, np.inf):
        calm = gradient < edge
        seeds = np.argwhere(calm & inside & (around <= SEED_SNAP_PX ** 2))
        if not len(seeds):
            continue
        sv, su = seeds[np.argmin((seeds[:, 0] - v0) ** 2 + (seeds[:, 1] - u0) ** 2)]
        reference = np.median(lab[max(0, sv - 2):sv + 3, max(0, su - 2):su + 3].reshape(-1, 3), axis=0)
        difference = lab - reference
        alike = np.sqrt((LIGHTNESS_WEIGHT * difference[..., 0]) ** 2 + difference[..., 1] ** 2
                        + difference[..., 2] ** 2) <= tol
        free = (alike & calm & inside).astype(np.uint8)
        if not free[sv, su]:
            continue
        _, labels = cv2.connectedComponents(free, connectivity=4)
        component = labels == labels[sv, su]
        depth = cv2.distanceTransform(free, cv2.DIST_L2, 5)
        near = component & (around <= SEED_REACH_PX ** 2)
        thickness = float(depth[near].max())
        neck = float(np.clip(NECK_SHARE * thickness, NECK_MIN_PX, NECK_MAX_PX))
        core = ((depth >= neck) & component).astype(np.uint8)
        candidates = np.argwhere((core > 0) & near)
        if not len(candidates):
            continue
        cv_, cu = candidates[np.argmin((candidates[:, 0] - sv) ** 2 + (candidates[:, 1] - su) ** 2)]
        _, core_labels = cv2.connectedComponents(core, connectivity=8)
        size = int(2 * np.ceil(neck + 1) + 1)
        grown = cv2.dilate((core_labels == core_labels[cv_, cu]).astype(np.uint8),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))).astype(bool) & component
        # The outline itself was held back as an edge: give the thing its rim of like-coloured pixels back.
        mask = grown | (cv2.dilate(grown.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & alike & inside)
        padded = cv2.copyMakeBorder(mask.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        cv2.floodFill(padded, None, (0, 0), 2)
        mask |= (padded[1:-1, 1:-1] == 0) & inside  # holes: highlights, marks, small things lying on it
        result = (mask, thickness, neck)
        break
    if result is None:
        return Region(ok=False, reason='no evenly coloured area at the seed: it sits on an edge or on texture; give a '
                                       'pixel well inside the thing, raise tol, or use look.segment(camera, box)')
    mask, thickness, _neck = result
    bounds = (0, 0, width, height) if box is None else _box(box, width, height)
    return _region_from_mask(pixels, mask, bounds, thickness_at_seed_px=round(2 * thickness, 1))


def segment_of(image, box, seed_uv=None, iters=5):
    """Foreground object inside ``box = [x0, y0, x1, y1]`` via GMM colour-distribution graph cut (GrabCut).

    Handles multi-coloured, patterned or shaded objects and textured backgrounds where single-colour ``region_of``
    splits or spills. Uses pixels outside ``box`` (plus a thin inner rim when ``box`` touches the image border) as
    background context, and optional ``seed_uv`` inside ``box`` as a definite foreground anchor.
    """
    _need_cv2()
    pixels = np.ascontiguousarray(np.asarray(image)[..., :3], dtype=np.uint8)
    if pixels.ndim != 3:
        raise ValueError('image must be an RGB array of shape (H, W, 3)')
    height, width = pixels.shape[:2]
    x0, y0, x1, y1 = _box(box, width, height)
    bw, bh = x1 - x0, y1 - y0
    if bw < 6 or bh < 6:
        raise ValueError('box must be at least 6x6 pixels for segment')
    iters = int(iters)
    if not 1 <= iters <= 15:
        raise ValueError('iters must be between 1 and 15')
    su = sv = None
    if seed_uv is not None:
        su, sv = _pixel(seed_uv, 'seed_uv', width, height)
        if not (x0 <= su < x1 and y0 <= sv < y1):
            raise ValueError('seed_uv must lie inside box')

    margin = max(12, int(round(0.22 * max(bw, bh))))
    wx0, wy0 = max(0, x0 - margin), max(0, y0 - margin)
    wx1, wy1 = min(width, x1 + margin), min(height, y1 + margin)
    crop = cv2.bilateralFilter(pixels[wy0:wy1, wx0:wx1], 5, 25, 5)
    gc_mask = np.full(crop.shape[:2], cv2.GC_BGD, dtype=np.uint8)
    bx0, by0, bx1, by1 = x0 - wx0, y0 - wy0, x1 - wx0, y1 - wy0
    gc_mask[by0:by1, bx0:bx1] = cv2.GC_PR_FGD
    # If box hits an image border with no outer background there, mark a 2-px rim as probable background.
    if wx0 == x0:
        gc_mask[by0:by1, bx0:min(bx1, bx0 + 2)] = cv2.GC_PR_BGD
    if wy0 == y0:
        gc_mask[by0:min(by1, by0 + 2), bx0:bx1] = cv2.GC_PR_BGD
    if wx1 == x1:
        gc_mask[by0:by1, max(bx0, bx1 - 2):bx1] = cv2.GC_PR_BGD
    if wy1 == y1:
        gc_mask[max(by0, by1 - 2):by1, bx0:bx1] = cv2.GC_PR_BGD
    if not np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)):
        return Region(ok=False, reason='box covers the entire image leaving no background reference; tighten box')

    if su is not None:
        r = max(1, min(3, min(bw, bh) // 8))
        lsx, lsy = su - wx0, sv - wy0
        gc_mask[max(by0, lsy - r):min(by1, lsy + r + 1), max(bx0, lsx - r):min(bx1, lsx + r + 1)] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(crop, gc_mask, None, bgd_model, fgd_model, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        return Region(ok=False, reason=f'graph-cut segmentation failed ({exc}); adjust box to surround the object')

    fg_local = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
    fg_local[:by0, :] = fg_local[by1:, :] = False
    fg_local[:, :bx0] = fg_local[:, bx1:] = False
    if not fg_local.any():
        return Region(ok=False, reason='nothing inside box separated from the surrounding background')

    num_labels, labels = cv2.connectedComponents(fg_local.astype(np.uint8), connectivity=8)
    if su is not None and labels[sv - wy0, su - wx0] > 0:
        chosen = labels == labels[sv - wy0, su - wx0]
    else:
        cx, cy = 0.5 * (bx0 + bx1 - 1), 0.5 * (by0 + by1 - 1)
        best_label, best_score = 1, -1.0
        for lb in range(1, num_labels):
            comp = labels == lb
            area = int(comp.sum())
            ys_l, xs_l = np.nonzero(comp)
            dist = np.hypot(xs_l.mean() - cx, ys_l.mean() - cy)
            score = area / (1.0 + dist / max(8.0, 0.25 * max(bw, bh)))
            if score > best_score:
                best_label, best_score = lb, score
        chosen = labels == best_label

    padded = cv2.copyMakeBorder(chosen.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(padded, None, (0, 0), 2)
    chosen |= (padded[1:-1, 1:-1] == 0)

    full_mask = np.zeros((height, width), dtype=bool)
    full_mask[wy0:wy1, wx0:wx1] = chosen
    return _region_from_mask(pixels, full_mask, (x0, y0, x1, y1))


def find_in(image, template, near_uv, radius=120, scales=(1.0,), min_score=0.6):
    """``find`` on arrays: the centre of ``template`` (h, w, 3) in ``image`` within ``radius`` px of ``near_uv``."""
    _need_cv2()
    pixels = np.ascontiguousarray(np.asarray(image)[..., :3], dtype=np.uint8)
    patch = np.ascontiguousarray(np.asarray(template)[..., :3], dtype=np.uint8)
    height, width = pixels.shape[:2]
    if patch.ndim != 3 or min(patch.shape[:2]) < 8:
        raise ValueError('the reference patch must be at least 8 pixels on each side')
    u0, v0 = float(near_uv[0]), float(near_uv[1])
    radius = float(radius)
    if not 4 <= radius <= max(width, height):
        raise ValueError('radius is how far, in pixels, the patch may have moved in the image (4 or more)')
    best = None
    for scale in scales:
        scale = float(scale)
        if not 0.5 <= scale <= 2.0:
            raise ValueError('scales must lie in 0.5..2')
        scaled = patch if scale == 1.0 else cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
                                                        if scale < 1 else cv2.INTER_LINEAR)
        th, tw = scaled.shape[:2]
        x0, y0 = int(max(0, np.floor(u0 - radius - tw / 2))), int(max(0, np.floor(v0 - radius - th / 2)))
        x1, y1 = int(min(width, np.ceil(u0 + radius + tw / 2))), int(min(height, np.ceil(v0 + radius + th / 2)))
        if x1 - x0 < tw or y1 - y0 < th:
            continue
        scores = cv2.matchTemplate(pixels[y0:y1, x0:x1], scaled, cv2.TM_CCOEFF_NORMED)
        scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, peak, _, (px, py) = cv2.minMaxLoc(scores)
        # Sub-pixel: a parabola through the peak and its neighbours, along each image axis.
        du = dv = 0.0
        if 0 < px < scores.shape[1] - 1:
            a, b, c = scores[py, px - 1], scores[py, px], scores[py, px + 1]
            du = float(0.5 * (a - c) / (a - 2 * b + c)) if (a - 2 * b + c) < -1e-9 else 0.0
        if 0 < py < scores.shape[0] - 1:
            a, b, c = scores[py - 1, px], scores[py, px], scores[py + 1, px]
            dv = float(0.5 * (a - c) / (a - 2 * b + c)) if (a - 2 * b + c) < -1e-9 else 0.0
        # The next best place away from the peak: a patch that fits two places is not located.
        rest = scores.copy()
        rest[max(0, py - th // 2):py + th // 2 + 1, max(0, px - tw // 2):px + tw // 2 + 1] = -1.0
        runner_up = float(rest.max()) if rest.size else -1.0
        found = {'score': float(peak), 'runner_up': runner_up, 'scale': scale,
                 'center_uv': [round(x0 + px + du + (tw - 1) / 2.0, 2), round(y0 + py + dv + (th - 1) / 2.0, 2)]}
        if best is None or found['score'] > best['score']:
            best = found
    if best is None:
        return {'ok': False, 'reason': 'the search window does not hold the patch: lower radius or move near_uv'}
    best['score'], best['runner_up'] = round(best['score'], 3), round(best['runner_up'], 3)
    if best['score'] < min_score:
        return {'ok': False, 'reason': f"no place matches the patch well (best score {best['score']}, needed "
                                       f"{min_score}): it left the view, is hidden, or changed in size or direction",
                **best}
    if best['runner_up'] > best['score'] - 0.05:
        return {'ok': False, 'reason': f"two places match the patch about equally (scores {best['score']} and "
                                       f"{best['runner_up']}): use a larger or more distinctive patch, or a smaller "
                                       'radius', **best}
    return {'ok': True, **best}


def region(camera, seed_uv, tol=20.0, *, box=None, observation_id=None, save=None):
    """The thing at pixel ``seed_uv`` of a camera image (see the module text). ``save='marks/region.png'`` also writes
    the image with the region tinted and its centroid marked, for ``return_images``."""
    import observation_io as obs
    pixels = obs.image(camera, observation_id)
    result = region_of(pixels, seed_uv, tol, box)
    _, manifest = obs.manifest(observation_id)
    result.update(camera=camera, source_observation_id=manifest['observation_id'])
    if save is not None and result['ok']:
        result['path'] = _save_overlay(pixels, result, save)
    return result


def segment(camera, box, *, seed_uv=None, iters=5, observation_id=None, save=None):
    """Foreground object inside ``box = [x0, y0, x1, y1]`` of a camera image via GMM graph cut (for patterned,
    multi-coloured or shaded objects and textured surfaces). Returns a ``Region`` dict like ``region``."""
    import observation_io as obs
    pixels = obs.image(camera, observation_id)
    result = segment_of(pixels, box, seed_uv=seed_uv, iters=iters)
    _, manifest = obs.manifest(observation_id)
    result.update(camera=camera, source_observation_id=manifest['observation_id'])
    if save is not None and result['ok']:
        result['path'] = _save_overlay(pixels, result, save)
    return result


def find(camera, reference, *, near_uv=None, radius=120, scales=(1.0,), min_score=0.6, observation_id=None):
    """Where the patch ``reference`` (camera, observation and box of an earlier image) is in the current image of
    ``camera``, searched within ``radius`` px of ``near_uv`` (default: where it was). ``shift_px`` is its motion in
    the image. ``scales`` lets the patch be tried larger or smaller, e.g. (0.8, 1.0, 1.25) after the camera moved
    toward or away from the thing."""
    import observation_io as obs
    if not isinstance(reference, dict) or not {'camera', 'source_observation_id', 'bbox_xyxy'} <= reference.keys():
        raise ValueError("reference must carry 'camera', 'source_observation_id' and 'bbox_xyxy' (what obs.save_crop "
                         'or look.region returned)')
    source = obs.image(reference['camera'], reference['source_observation_id'])
    x0, y0, x1, y1 = _box(reference['bbox_xyxy'], source.shape[1], source.shape[0])
    was = [(x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0]
    result = find_in(obs.image(camera, observation_id), source[y0:y1, x0:x1], was if near_uv is None else near_uv,
                     radius, scales, min_score)
    _, manifest = obs.manifest(observation_id)
    result.update(camera=camera, source_observation_id=manifest['observation_id'], was_uv=[round(v, 2) for v in was])
    if 'center_uv' in result:
        result['shift_px'] = [round(result['center_uv'][0] - was[0], 2), round(result['center_uv'][1] - was[1], 2)]
    return result


def _save_overlay(pixels, result, path):
    from pathlib import Path
    from PIL import Image
    work = Path.cwd().resolve()
    if not isinstance(path, str) or not path.strip():
        raise ValueError('save must be a PNG/JPEG path inside the work directory, e.g. marks/a.png')
    destination = (work / path.removeprefix('/work/')).resolve()
    if (not destination.is_relative_to(work) or destination.is_relative_to(work / 'observations')
            or destination.suffix.lower() not in ('.png', '.jpg', '.jpeg')):
        raise ValueError('save must stay inside the work directory, outside observations, with a PNG/JPEG extension')
    tinted = pixels.copy()
    mask = result['mask']
    tinted[mask] = (0.5 * tinted[mask] + 0.5 * np.array([255, 0, 255])).astype(np.uint8)
    u, v = (int(round(x)) for x in result['centroid_uv'])
    cv2.drawMarker(tinted, (u, v), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(tinted).save(destination, **({'quality': 95} if destination.suffix.lower() != '.png' else {}))
    return str(destination.relative_to(work))
