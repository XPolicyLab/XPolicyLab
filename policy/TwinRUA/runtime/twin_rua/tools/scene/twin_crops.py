"""Bounded crops from a named, immutable public RGB exposure."""

from contextlib import nullcontext
from functools import lru_cache
from io import BytesIO
from itertools import product
import math

import cv2
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.services.twin.validation import decode, unverified_pose
from twin_rua.tools.toolkit import ImageAttachment, ToolOutput, schema

CROP_PIXEL_LIMIT = 4_000_000
RESAMPLING = {"lanczos": Image.Resampling.LANCZOS, "nearest": Image.Resampling.NEAREST}

def crop_schema(names, calibrated=None):
    from .press_aliases import expand_press_camera_names
    allowed_names = expand_press_camera_names(names)
    allowed_cal = expand_press_camera_names(calibrated) if calibrated is not None else None
    def array(item, limit, minimum=1):
        return dict(type='array', items=item, minItems=minimum, maxItems=limit)
    def vectors(n, limit):
        return array(array(dict(type='number'), n, n), limit)
    vec3 = array(dict(type='number'), 3, 3)
    rotation = schema(dict(point_world=vec3, axis_world=vec3, angle_rad={'type': 'number', 'not': {'const': 0}},
                           reference_point_world=vec3), ('point_world', 'axis_world', 'angle_rad'))
    translation = schema(dict(start_world=vec3, end_world=vec3), ('start_world', 'end_world'))
    kinds = dict(enum=['dark', 'bright', 'enclosed_holes', 'changed'])
    stats = schema(dict(compare_snapshot_id=dict(type='string', minLength=1),
        change_threshold=dict(type='number', exclusiveMinimum=0, maximum=255), min_area_px=dict(type='integer', minimum=1),
        components=dict(oneOf=[kinds, dict(array(kinds, 4), uniqueItems=True)])))
    stats['if'] = dict(required=['components'], properties=dict(components=dict(anyOf=[
        dict(const='changed'), dict(type='array', contains=dict(const='changed'))])))
    stats['then'] = dict(required=['compare_snapshot_id'])
    crop = schema(dict(stats=stats, isolate_uids=dict(array(dict(type='string', minLength=1), 4), uniqueItems=True),
        camera=dict(enum=allowed_names), box_xyxy=array(dict(type='integer', minimum=0), 4, 4),
        size_wh=array(dict(type='integer', minimum=1, maximum=2048), 2, 2), grid_px=dict(type='integer', minimum=2),
        resample=dict(enum=list(RESAMPLING), default='lanczos'),
        upright_to_head=dict(type='boolean', default=False),
        overlay_uids=array(dict(type='string', minLength=1), 4),
        overlay_xyz_m=vectors(3, 16), connect_xyz=dict(type='boolean'), close_xyz=dict(type='boolean'),
        overlay_poses=vectors(6, 4), overlay_direction=dict(oneOf=[rotation, translation])), ('camera', 'box_xyxy'))
    crop['if'] = dict(required=['upright_to_head'], properties=dict(upright_to_head=dict(const=True)))
    crop['then'] = dict(properties={key: False for key in crop['properties']
                                    if key.startswith('overlay_') or key in ('grid_px', 'isolate_uids')})
    if calibrated is not None and calibrated != names:
        require = dict(properties=dict(camera=dict(enum=allowed_cal))) if calibrated else False
        crop['dependentSchemas'] = {key: require for key in crop['properties'] if key.startswith('overlay_')}
    return array(crop, 4)

def finite_number(value):
    try:
        value = float(value)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None

def _root_z(arm):
    metadata = arm.get("metadata") if isinstance(arm, dict) else getattr(arm, "metadata", None)
    root = arm.get("T_world_from_root") if isinstance(arm, dict) else getattr(arm, "T_world_from_root", None)
    try:
        return finite_number((root if root is not None else metadata["T_world_from_root"])[2][3])
    except (TypeError, IndexError, KeyError):
        return None

def verified_mask_row(row):
    """Historical tracking can still verify a silhouette at its own exposure."""
    return not (row.get('pose_valid') is False or row.get('tracking') in ('lost', 'occluded', 'uncertain')
                or row.get('identity_state') == 'unresolved' or row.get('released_unseen')
                or row.get('unsupported_midair') or (not row.get('held_by') and row.get('visible_cameras') == []))

def published_heights(episode, manifest):
    """Capture published rows and mask references without waiting for a new fit."""
    twin = getattr(episode, "twin", None)
    sid = manifest["snapshot_id"]
    with getattr(twin, "cv", nullcontext()):
        historical = getattr(twin, "snapshot_id", sid) != sid
        if historical:
            best_ev = dict(getattr(twin, "best_evidence", {}) or {})
        version = getattr(twin, "version", None)
        rows = getattr(twin, "rows", {}) or {}
        table = finite_number(getattr(twin, "table_support_z_m", None))
        evidence = getattr(twin, "mask_evidence", {}) or {}
        same_sid_ev = {u: ev for u, ev in evidence.items() if ev.get('sid') == sid}
        contacts = set(getattr(twin, "contact_since_fit", ()))
    if historical:
        # Live contact flags and table estimates can postdate this exposure.
        contacts, table = set(), None
        try:
            rows, _, version, _ = twin.rows_at(sid)
        except RequestRejected:  # RGB may be available before the first Twin publication.
            rows, version = {}, None
    live = {}
    for uid, row in rows.items():
        if row.get("merged_into"):
            continue
        ev = same_sid_ev.get(uid, {})
        verified = verified_mask_row(row)
        allowed = set(row['visible_cameras']) if isinstance(row.get('visible_cameras'), list) else None
        masks = dict(ev.get("masks") or {}) if not historical or verified else {}
        if allowed is not None:
            masks = {n: mask for n, mask in masks.items() if n in allowed}
        reliable = bool(not unverified_pose(row) and row.get("quality") in ("fit", "conditional")
                        and uid not in contacts and not row.get("held_by"))
        live[uid] = (row.copy(), masks, reliable)
        if verified:
            views = {}
            if row.get('measurement_snapshot') == sid:
                views = row.get('views', {})
            elif historical and not masks:
                be = best_ev.get((uid, sid))
                if (isinstance(be, dict) and be.get('measurement_snapshot') == sid
                        and be.get('pose_valid') is not False):
                    views = be.get('views') or {}
            masks.update({n: decode(v) for n, v in views.items() if n not in masks and v.get('png')
                          and (allowed is None or n in allowed)})
        for n, fraction in ev.get('visible', {}).items():
            if fraction <= 0:
                masks.pop(n, None)
    if table is None:
        levels = [z for row, _, _ in live.values() if not unverified_pose(row) and not row.get("held_by")
                  and (z := finite_number(row.get("support_z_m"))) is not None]
        for arms in (manifest.get("arms"), (manifest.get("state") or {}).get("arms"),
                     {} if historical else getattr(getattr(episode, "state", None), "arms", {})):
            if levels:
                break
            levels = [z for arm in (arms or {}).values() if (z := _root_z(arm)) is not None]
        table = float(np.median(levels)) if levels else None
    return version, table, live

def height_planes(row, table):
    planes = {}
    try:
        xyz = np.asarray(row.get("xyz_m"), dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            return planes
        z = float(xyz[2])
        planes = dict(center=z, support=(s if (s := finite_number(row.get("support_z_m"))) is not None else table), top=None)
        if np.shape(row.get('quaternion_wxyz')) != (4,):
            return planes
        rotation = Rotation.from_quat(row['quaternion_wxyz'], scalar_first=True).as_matrix()
        planes["top"] = finite_number(z + np.abs(rotation[2]) @ np.asarray(row.get("size_m"), float) / 2)
    except (TypeError, ValueError, IndexError, OverflowError):
        pass  # Missing orientation or size leaves the center and support available.
    return planes

def _rounded(z):
    return round(z, 4) if z is not None else None

def _height_reference(live, table, camera, box):
    x0, y0, x1, y1 = box
    owner, best = None, (False, 0)
    for uid, (_, masks, _) in live.items():
        mask = np.asarray(masks.get(camera))
        if mask.ndim != 2 or y1 >= mask.shape[0] or x1 >= mask.shape[1]:
            continue
        region = mask[y0:y1 + 1, x0:x1 + 1]
        center = bool(mask[(y0 + y1) // 2, (x0 + x1) // 2])
        fraction = np.count_nonzero(region) / region.size
        if (center or fraction >= 0.10) and (center, fraction) > best:
            owner, best = uid, (center, fraction)
    if owner is not None:
        row, _, reliable = live[owner]
        planes = height_planes(row, table)
        if planes:
            ref = dict(source="target_mask", source_uid=owner, label=row.get("label"), reliable=reliable,
                       pose_valid=bool(row.get("pose_valid", True)), quality=row.get("quality"),
                       table_support_z_m=_rounded(table), **{f"{k}_z_m": _rounded(v) for k, v in planes.items()})
            if not reliable:
                ref["note"] = "re-observe_or_triangulate_before_precision_contact"
            return ref
    if table is not None:
        return dict(source="table_support_prior", source_uid=None, plane_z_m=_rounded(table),
                    reliable=False, table_support_z_m=_rounded(table))

def _annotate(canvas, box, scale, request, manifest, live, meta):
    from .twin_coordinates import _projection, _read_calibration
    h, w = canvas.shape[:2]
    x0, y0, x1, y1 = box
    def label(x, y, text):
        for width, color in ((3, (0, 0, 0)), (1, (255, 255, 255))):
            cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .4, color, width, cv2.LINE_AA)
    if request.get('isolate_uids'):
        canvas = _isolate(canvas, box, request, live, meta)
    if grid := request.get('grid_px'):
        grid = max(2, int(round(grid)))
        labels = []
        def lines(start, end, factor, column):
            first, last = None, -50
            for n in range(start + (-start) % grid, end + 1, grid):
                p = min(int((n - start + .5) * factor), (w if column else h) - 1)
                first = first or [n, p]
                cv2.line(canvas, (p, 0) if column else (0, p), (p, h) if column else (w, p), (0, 255, 255))
                if min(w, h) >= 160 and (36 <= p < w - 35 if column else 16 <= p < h - 14) and p-last >= (42 if column else 22):
                    labels.append((p + 2 if column else 2, 12 if column else p + 12, str(n)))
                    last = p
            return first
        meta['source_grid'] = dict(first_col_u_at_x=lines(x0, x1, scale[0], True), first_row_v_at_y=lines(y0, y1, scale[1], False))
        for args in labels:
            label(*args)
    if not any(k.startswith('overlay_') for k in request):
        return canvas
    name = request['camera']
    camera = _read_calibration(manifest, name)
    if camera is None:
        raise RequestRejected(f'{name} requires calibration for world overlays.')
    def project(xyz):
        rc = _projection(np.asarray(xyz, float), camera)['pixel_rc']
        return [round(v, 3) for v in rc] if rc else None
    def pixel(rc):
        return tuple(int(max(-1e6, min(1e6, (v - start + .5) * k))) for v, start, k in zip(rc[::-1], (x0, y0), scale))
    def mark(rc, text):
        if rc is None or not (y0 <= rc[0] < y1 + 1 and x0 <= rc[1] < x1 + 1):
            return False
        x, y = pixel(rc)
        cv2.circle(canvas, (x, y), 3, (255, 230, 0), -1)
        label(x + 4, y - 3, text)
        return True
    def axes(center, rotation, text, size=None):
        rc = project(center)
        tips = [project(center + .04 * axis) for axis in rotation[:3 if size is not None else 2]]
        if size is not None:
            corners = [project(center + (np.array(sign) * size / 2) @ rotation) for sign in product((-1, 1), repeat=3)]
            for i, a in enumerate(corners):
                for bit in (1, 2, 4):
                    if not i & bit and a and (b := corners[i | bit]):
                        cv2.line(canvas, pixel(a), pixel(b), (255, 150, 0), 1, cv2.LINE_AA)
        for end, color in zip(tips, ((255, 0, 0), (0, 255, 0), (30, 144, 255))):
            if rc and end:
                cv2.arrowedLine(canvas, pixel(rc), pixel(end), color, 2, cv2.LINE_AA, tipLength=.23)
        return dict(center_rc=rc, axis_tips_rc=tips, in_crop=mark(rc, text))
    for uid in request.get('overlay_uids', ()):
        row, masks, reliable = live.get(uid, ({}, {}, False))
        item = dict(uid=uid, reliable=reliable, in_crop=False, center_rc=None, axis_tips_rc=[])
        meta.setdefault('overlay_uids', []).append(item)
        mask = masks.get(name)
        if np.shape(mask) == camera[2]:
            contours, _ = cv2.findContours(np.asarray(mask, 'uint8'), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            paths = [((p - (x0, y0) + .5) * scale).astype('int32') for p in contours]
            cv2.drawContours(canvas, paths, -1, (255, 0, 255), 1)
        planes = height_planes(row, None)
        if planes.get('top') is not None:
            rot = Rotation.from_quat(row['quaternion_wxyz'], scalar_first=True).as_matrix().T
            item.update(axes(np.asarray(row['xyz_m']), rot, uid[:12], row['size_m']))
        elif planes:
            item['center_rc'] = project(row['xyz_m'])
            item['in_crop'] = mark(item['center_rc'], uid[:12])
    for i, pose in enumerate(request.get('overlay_poses', ()), 1):
        rot = Rotation.from_euler('xyz', pose[3:]).as_matrix().T
        meta.setdefault('overlay_poses', []).append(axes(np.asarray(pose[:3]), rot, f'P{i}'))
    if points := request.get('overlay_xyz_m'):
        coords = list(map(project, points))
        if request.get('connect_xyz') or request.get('close_xyz'):
            for a, b in zip(coords, coords[1:] + (coords[:1] if request.get('close_xyz') else [])):
                if a and b:
                    cv2.line(canvas, pixel(a), pixel(b), (255, 230, 0), 1, cv2.LINE_AA)
        meta['overlay_xyz_m'] = [dict(pixel_rc=p, in_crop=mark(p, str(i))) for i, p in enumerate(coords, 1)]
    if 'overlay_direction' in request:
        from .direction_overlay import draw_direction_overlay_on_canvas
        canvas, meta['overlay_direction'] = draw_direction_overlay_on_canvas(
            canvas, box, scale, camera, **request['overlay_direction'])
    return canvas

@lru_cache(maxsize=4)
def _rgb(data):
    with Image.open(BytesIO(data)) as image:
        return image.convert('RGB')

def _source(episode, frame):
    mirror = episode.artifact_mirror
    ref = mirror.mirror_ref(frame['rgb'])
    image = _rgb(mirror.store.read_bytes(ref['artifact_id']))
    if image.size != tuple(frame['image_size'][::-1]):
        raise RequestRejected('RGB dimensions differ from the snapshot manifest.')
    return image


def _components(mask, x0, y0, kind, minimum):
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype('uint8'))
    height, width = mask.shape
    count = 0
    for i in np.argsort(-stats[1:, 4]) + 1:
        x, y, w, h, area = map(int, stats[i])
        if area < minimum or count >= 8:
            break
        border = x == 0 or y == 0 or x+w == width or y+h == height
        if kind == 'enclosed_holes' and border:
            continue
        count += 1
        yield dict(kind=kind, centroid_rc=(centers[i, ::-1] + [y0, x0]).round(3).tolist(), area_px=area,
                   box_xyxy=[x+x0, y+y0, x+x0+w-1, y+y0+h-1], touches_border=border)


def _stats(episode, manifest, name, box, rgb, options):
    from .twin_coordinates import _read_calibration
    x, y, right, bottom = box
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    result = dict(source_box_xyxy=list(box), rgb_mean=np.round(cv2.mean(rgb)[:3], 3).tolist(),
                  luma_percentiles=np.percentile(luma, [10, 50, 90]).tolist(), robot_occlusion='unknown', components=[])
    changed = None
    if sid := options.get('compare_snapshot_id'):
        before = episode.env.snapshot(sid)
        a, b = _read_calibration(manifest, name), _read_calibration(before, name)
        diff = result['diff'] = dict(compare_snapshot_id=sid, comparable=False)
        if sid == manifest['snapshot_id'] or before['snapshot_id'] != sid:
            diff['reason'] = 'require_distinct_exposures'
        elif not a or not b or not all(np.array_equal(u, v) for u, v in zip(a, b)):
            diff['reason'] = 'camera_or_calibration_changed_or_unavailable'
        else:
            prior = _source(episode, before['cameras'][name]).crop((x, y, right+1, bottom+1))
            delta = np.abs(rgb.astype('int16') - np.asarray(prior)).mean(axis=2)
            changed = delta >= options.get('change_threshold', 12)
            u, v, w, h = cv2.boundingRect(changed.astype('uint8'))
            diff.update(comparable=True, mean_abs=round(float(delta.mean()), 3), p90_abs=float(np.percentile(delta, 90)),
                        changed_fraction=round(float(changed.mean()), 6),
                        changed_box_xyxy=[x+u, y+v, x+u+w-1, y+v+h-1] if w else None)
    if kinds := options.get('components'):
        threshold, bright = cv2.threshold(luma, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        result['luma_threshold'] = threshold
        for kind in [kinds] if isinstance(kinds, str) else kinds:
            mask = changed if kind == 'changed' else bright if kind == 'bright' else bright == 0
            if mask is not None:
                result['components'].extend(_components(mask, x, y, kind, int(options.get('min_area_px', 8))))
    return result


def _isolate(canvas, box, request, live, meta):
    colors = ((0, 255, 240), (255, 60, 160), (255, 220, 0), (125, 255, 35))
    x, y, right, bottom = box
    height, width = canvas.shape[:2]
    output = canvas // 4
    meta['isolate_uids'] = []
    for uid, color in zip(request['isolate_uids'], colors):
        mask = live.get(uid, ({}, {}, False))[1].get(request['camera'])
        if np.shape(mask) != tuple(meta['source_size_wh'][::-1]):
            raise RequestRejected(f'{uid} needs a measured mask in this camera and snapshot.')
        roi = np.asarray(mask[y:bottom+1, x:right+1], 'uint8')
        m = cv2.moments(roi, binaryImage=True)
        if not m['m00']:
            raise RequestRejected(f'{uid} mask is outside the crop.')
        cx, cy = m['m10']/m['m00'], m['m01']/m['m00']
        scaled = cv2.resize(roi, (width, height), interpolation=cv2.INTER_NEAREST_EXACT)
        cv2.copyTo(cv2.addWeighted(canvas, .73, np.full_like(canvas, color), .27, 0), scaled, output)
        cv2.drawContours(output, cv2.findContours(scaled, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0], -1, color, 2)
        point = tuple(int(v) for v in (np.array([cx, cy])+.5)*meta['scale_xy'])
        for ink, thickness in (((0, 0, 0), 4), (color, 2)):
            cv2.drawMarker(output, point, ink, cv2.MARKER_CROSS, 11, thickness)
        meta['isolate_uids'].append(dict(uid=uid, color_rgb=list(color), centroid_rc=[y+cy, x+cx]))
    return output

def snapshot_contexts(episode, snapshot_id, sources):
    """Pin aliases once per request and collect only the exposures actually used."""
    from .press_aliases import resolve_press_camera
    manifests = {}
    def manifest(sid):
        if sid not in manifests:
            m = episode.env.snapshot(sid)
            manifests[sid] = manifests[m["snapshot_id"]] = m
        return manifests[sid]

    primary = manifest(snapshot_id)
    used = {primary["snapshot_id"]: primary}
    infos = []
    for sid, camera in sources:
        if camera is None:
            infos.append(None)
            continue
        info = resolve_press_camera(episode, manifest(sid)["snapshot_id"], camera)
        m = manifest(info["snapshot_id"])
        info["snapshot_id"] = m["snapshot_id"]
        used[m["snapshot_id"]] = m
        infos.append(info)
    contexts = {sid: (m, *published_heights(episode, m)) for sid, m in used.items()}
    return contexts[primary["snapshot_id"]], contexts, infos

def _fit_crop_sizes(requested_sizes, limit=CROP_PIXEL_LIMIT):
    """Proportionally scale crop output sizes down so combined area stays within limit."""
    total = sum(w * h for w, h in requested_sizes)
    if not requested_sizes or total <= limit:
        return list(requested_sizes), False
    if len(requested_sizes) > limit:
        raise RequestRejected(f"Combined output crops exceed {limit:,} pixels.")
    hi = math.sqrt(limit / total)
    fitted = [(max(1, int(math.floor(w * hi))), max(1, int(math.floor(h * hi)))) for w, h in requested_sizes]
    if sum(w * h for w, h in fitted) > limit:
        lo = 0.0
        best = [(1, 1)] * len(requested_sizes)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            cand = [(max(1, int(math.floor(w * mid))), max(1, int(math.floor(h * mid)))) for w, h in requested_sizes]
            if sum(w * h for w, h in cand) <= limit:
                best = cand
                lo = mid
            else:
                hi = mid
        fitted = best
    return fitted, True

def rgb_crops(episode, snapshot_id, requests):
    from .wrist_orientation import camera_orientation_vs_head, rotate_rgb_cw
    primary, snap_ctx, resolved_reqs = snapshot_contexts(
        episode, snapshot_id, [(snapshot_id, r["camera"]) for r in requests])
    primary_manifest, primary_version, _, _ = primary
    multi_snap = len(snap_ctx) > 1
    prepared, requested_sizes = [], []
    for index, (request, info) in enumerate(zip(requests, resolved_reqs)):
        resolved_sid = info["snapshot_id"]
        camera = info["camera"]
        manifest, _, table, live = snap_ctx[resolved_sid]
        frame = manifest["cameras"].get(camera)
        if frame is None:
            raise RequestRejected(f"{camera} is absent from this snapshot.")
        h, w = frame["image_size"]
        x0, y0, x1, y1 = map(int, request["box_xyxy"])
        x1, y1 = x1 - (x1 == w), y1 - (y1 == h)
        if not (0 <= x0 <= x1 < w and 0 <= y0 <= y1 < h):
            raise RequestRejected(f"Supply an inclusive xyxy box within 0..{w - 1} by 0..{h - 1}.")
        width, height = x1 - x0 + 1, y1 - y0 + 1
        if "size_wh" in request:
            raw_size = request["size_wh"]
            if (not isinstance(raw_size, (list, tuple)) or len(raw_size) != 2
                    or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in raw_size)):
                raise RequestRejected("size_wh must be two positive integers [width, height].")
            req_size = (raw_size[0], raw_size[1])
        else:
            req_size = (width, height)
        upright_req = bool(request.get("upright_to_head", False))
        if upright_req and (request.get("grid_px") is not None or request.get("isolate_uids")
                            or any(k.startswith("overlay_") for k in request)):
            raise RequestRejected(
                "upright_to_head rotates the image for canonical visual reading; omit grid_px, isolate_uids, "
                "and overlay_* or inspect native coordinates on an unrotated crop."
            )
        prepared.append((index, request, info, manifest, table, live, frame, (w, h), (x0, y0, x1, y1),
                         (width, height), req_size, upright_req))
        requested_sizes.append(req_size)
    fitted_sizes, auto_scaled = _fit_crop_sizes(requested_sizes, CROP_PIXEL_LIMIT)
    crops, images, sources = [], [], {}
    for item, size in zip(prepared, fitted_sizes):
        index, request, info, manifest, table, live, frame, (w, h), box, (width, height), req_size, upright_req = item
        resolved_sid = info["snapshot_id"]
        camera = info["camera"]
        req_cam = info["requested_camera"]
        aliased = bool(info["aliased"])
        x0, y0, x1, y1 = box
        method = request.get("resample", "lanczos")
        src_key = (resolved_sid, camera)
        if src_key not in sources:
            sources[src_key] = _source(episode, frame)
        crop = sources[src_key].crop((x0, y0, x1+1, y1+1))
        sx, sy = size[0] / width, size[1] / height
        orient = camera_orientation_vs_head(manifest, camera)
        name = f"crop_{index}_{req_cam}_upright" if upright_req else f"crop_{index}_{req_cam}"
        grid_val = request.get("grid_px")
        meta = dict(image_camera=name, camera=camera, box_xyxy=list(box), source_box_xyxy=list(box), source_size_wh=[w,h],
                    size_wh=list(size), scale_xy=[sx,sy], grid_px=int(round(grid_val)) if grid_val is not None else None, resample=method)
        if size != req_size:
            meta["requested_size_wh"] = list(req_size)
            meta["auto_scaled_for_pixel_limit"] = True
        if aliased or multi_snap:
            meta["source_snapshot_id"] = resolved_sid
            if info["phase"] is not None:
                meta["phase"] = info["phase"]
        if aliased:
            meta["requested_image_camera"] = req_cam
        if orient is not None and (upright_req or camera not in ("head", "press_bottom_head")):
            meta["view_orientation_vs_head"] = orient
        norm_req = dict(request, camera=camera) if aliased else request
        if 'stats' in norm_req:
            meta['stats'] = _stats(episode, manifest, camera, box, np.asarray(crop), norm_req['stats'])
        if size != crop.size:
            crop = crop.resize(size, RESAMPLING[method])
        canvas = _annotate(np.array(crop), box, (sx, sy), norm_req, manifest, live, meta)
        if upright_req:
            cw_deg = int(orient["upright_rotate_cw_deg"]) if orient is not None else 0
            canvas = rotate_rgb_cw(canvas, cw_deg)
            meta.update(
                upright_to_head=True,
                rotated_cw_deg_applied=cw_deg,
                size_wh=[int(canvas.shape[1]), int(canvas.shape[0])],
            )
        buf = BytesIO()
        Image.fromarray(canvas).save(buf, format="PNG")
        images.append(ImageAttachment(buf.getvalue(), name=name))
        if ref := _height_reference(live, table, camera, box):
            meta["height_reference"] = ref
        crops.append(meta)
    if hasattr(getattr(episode, 'twin', None), 'focus') and primary_manifest['snapshot_id'] == episode.twin.snapshot_id:
        episode.twin.focus(u for r in requests for k in ('overlay_uids', 'isolate_uids') for u in r.get(k, ()))
    extra = dict(snapshot_id=primary_manifest["snapshot_id"],
                 state_version=primary_manifest.get("state_version"), version=primary_version, objects=[], found=True,
                 geometry=dict(valid=False, reasons=["image_only"]), crops=crops,
                 image_cameras=[image.name for image in images])
    if auto_scaled:
        req_total = sum(w * h for w, h in requested_sizes)
        out_total = sum(w * h for w, h in fitted_sizes)
        extra["pixel_limit_auto_scaled"] = True
        extra["pixel_limit_note"] = (
            f"Requested combined crops totaled {req_total:,} pixels (limit {CROP_PIXEL_LIMIT:,}); "
            f"proportionally auto-scaled to {out_total:,} pixels while preserving exact box_xyxy "
            f"and updating size_wh and scale_xy."
        )
    if multi_snap:
        extra["snapshots_used"] = list(snap_ctx)
    return ToolOutput(images=images, extra=extra)
