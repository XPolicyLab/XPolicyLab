"""Calibrated world/pixel conversions, horizontal silhouette slices and planar alignment."""

import cv2
import numpy as np

from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.tools.toolkit import ToolOutput, schema
from .twin_crops import finite_number, height_planes, published_heights, snapshot_contexts, verified_mask_row

def coordinates_schema(names):
    from .press_aliases import expand_press_camera_names
    camera = {"enum": expand_press_camera_names(names)}
    def vector(n):
        return dict(type="array", items=dict(type="number"), minItems=n, maxItems=n)
    point = schema(dict(world_xyz_m=vector(3), camera=camera, pixel_xy=vector(2), pixel_rc=vector(2), plane_z_m=dict(type="number"),
                        uid=dict(type="string", minLength=1), plane=dict(enum=["center", "top", "support"], default="center"),
                        snapshot_id=dict(type="string", minLength=1)))
    point["oneOf"] = [
        dict(required=["world_xyz_m"], propertyNames=dict(enum=["world_xyz_m"])),
        dict(required=["camera", "pixel_xy"], propertyNames=dict(enum=["camera", "pixel_xy", "snapshot_id"])),
        dict(required=["camera", "pixel_rc", "plane_z_m"],
             propertyNames=dict(enum=["camera", "pixel_rc", "plane_z_m", "snapshot_id"])),
        dict(required=["camera", "pixel_rc", "uid"],
             propertyNames=dict(enum=["camera", "pixel_rc", "uid", "plane", "snapshot_id"])),
    ]
    index = dict(type="integer", minimum=0)
    axis = schema(dict(from_index=index, to_index=index), ("from_index", "to_index"))
    return schema({"cameras": {"type": "array", "items": camera, "minItems": 1, "uniqueItems": True},
                   "directed_axes": dict(type="array", items=axis, minItems=1, maxItems=4),
                   "points": {"type": "array", "items": point, "minItems": 1, "maxItems": 32}}, ("cameras", "points"))

def _calibration(manifest, name):
    camera = manifest["cameras"].get(name)
    if camera is None or (camera.get("calibration") or {}).get("status") not in (None, "valid"):
        raise RequestRejected(f"{name} has no valid calibration in this snapshot.")
    k = np.asarray(camera.get("intrinsic_K"), dtype=float)
    t = np.asarray(camera.get("T_world_from_optical"), dtype=float)
    if (k.shape != (3, 3) or t.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(t).all()
            or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])
            or abs(np.linalg.det(k)) < 1e-12 or not np.allclose(t[3], [0, 0, 0, 1])
            or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(t[:3, :3]), 1, atol=1e-5)):
        raise RequestRejected(f"{name} requires pinhole intrinsics and a rigid optical transform.")
    h, w = camera["image_size"]
    if not (h > 0 and w > 0):
        raise RequestRejected(f"{name} requires a positive image size.")
    return k, t, (h, w)

def _in_frame(rc, size):
    return all(0 <= p < n for p, n in zip(rc, size))

def _mask_distance(mask, pixel):
    mask = np.asarray(mask)
    r, c = map(finite_number, pixel)
    if mask.ndim != 2 or r is None or c is None or not _in_frame((r, c), mask.shape):
        return np.inf
    y, x = max(0, int(r) - 3), max(0, int(c) - 3)
    rows, cols = np.nonzero(mask[y:int(r) + 4, x:int(c) + 4])
    return np.hypot(rows + y - r, cols + x - c).min(initial=np.inf)

def _height_provenance(point, live, table):
    z = finite_number(point.get("plane_z_m"))
    camera, pixel = point["camera"], point["pixel_rc"]
    if uid := point.get("uid"):
        row, masks, reliable = live.get(uid, ({}, {}, False))
        plane = point.get("plane", "center")
        level = height_planes(row, table).get(plane)
        if level is None:
            return dict(plane_z_m=None, source_uid=None, reliable=False, basis="uid_plane_unavailable")
        verified = reliable and _mask_distance(masks.get(camera), pixel) <= 3
        return dict(plane_z_m=level, source_uid=uid, reliable=bool(verified), basis=f"uid_{plane}")
    result = dict(plane_z_m=z, source_uid=None, reliable=False, basis="caller_supplied_plane")
    best = (np.inf, np.inf)
    for uid, (row, masks, reliable) in live.items():
        distance = _mask_distance(masks.get(camera), pixel)
        if distance > 3 or z is None:
            continue
        for plane, level in height_planes(row, table).items():
            if level is None:
                continue
            delta = abs(z - level)
            if delta <= 0.008 + 1e-12 and (distance, delta) < best:
                best = (distance, delta)
                result.update(source_uid=uid, reliable=reliable, basis=f"mask_{plane}")
    return result

def _world_point(item, cameras):
    if "world_xyz_m" in item:
        xyz = np.asarray(item["world_xyz_m"], dtype=float)
        return (xyz, None) if np.isfinite(xyz).all() else (None, "nonfinite_point")
    if item["plane_z_m"] is None:
        return None, "support_plane_unavailable" if "pixel_xy" in item else "uid_plane_unavailable"
    if not np.isfinite(float(item["plane_z_m"])):
        return None, "nonfinite_plane"
    camera = cameras[item["camera"]]
    if camera is None:
        return None, "source_calibration_unavailable"
    k, t, size = camera
    row, col = item["pixel_rc"]
    if not _in_frame((row, col), size):
        return None, "source_out_of_frame"
    ray = t[:3, :3] @ np.linalg.solve(k, [col, row, 1.0])
    norm = np.linalg.norm(ray)
    if not np.isfinite(norm) or norm == 0:
        return None, "invalid_source_ray"
    ray /= norm
    if abs(ray[2]) < np.sin(np.deg2rad(1.0)):
        return None, "ray_within_one_degree_of_plane"
    origin = t[:3, 3]
    distance = (item["plane_z_m"] - origin[2]) / ray[2]
    if distance <= 0:
        return None, "intersection_not_in_front"
    xyz = origin + distance * ray
    return (xyz, None) if np.isfinite(xyz).all() else (None, "nonfinite_intersection")

def _projection(xyz, camera):
    k, t, size = camera
    optical = t[:3, :3].T @ (xyz - t[:3, 3])
    if not np.isfinite(optical).all():
        return _invalid("nonfinite_projection")
    if optical[2] <= 1e-9:
        return dict(valid=False, in_front=False, in_frame=False, pixel_rc=None, reason="not_in_front")
    homogeneous = k @ optical
    rc = homogeneous[1::-1] / homogeneous[2]
    if not np.isfinite(rc).all():
        return _invalid("nonfinite_projection", in_front=True)
    # Snap numerical noise at the lower image boundary to the pixel centre.
    rc[np.abs(rc) < 1e-10] = 0
    if not _in_frame(rc, size):
        return dict(valid=False, in_front=True, in_frame=False, pixel_rc=rc.tolist(), reason="out_of_frame")
    return dict(valid=True, in_front=True, in_frame=True, pixel_rc=rc.tolist(), reason=None)

def _invalid(reason, *, in_front=None):
    return dict(valid=False, in_front=in_front, in_frame=False, pixel_rc=None, reason=reason)

def _read_calibration(manifest, name):
    try:
        return _calibration(manifest, name)
    except (RequestRejected, TypeError, ValueError, OverflowError, KeyError):
        return None

def measure_pair(episode, snapshot_id, request):
    from twin_rua.services.twin.answers import feature_delta
    from .press_aliases import resolve_press_camera
    raw_picks, height = request['observations'], request.get('plane_z_m')
    if not snapshot_id or any(set(p) != {'camera','fixed_rc','moving_rc'} for p in raw_picks):
        raise RequestRejected('Use native paired pixels from one named exposure.')
    resolved_picks = [resolve_press_camera(episode, snapshot_id, p['camera']) for p in raw_picks]
    pick_sids = {r['snapshot_id'] for r in resolved_picks}
    if len(pick_sids) > 1:
        raise RequestRejected('feature_delta requires observations from the same snapshot moment; use crops with stats.compare_snapshot_id to compare press_bottom vs post_lift.')
    snapshot_id = next(iter(pick_sids)) if pick_sids else snapshot_id
    picks = [dict(p, camera=r['camera']) for p, r in zip(raw_picks, resolved_picks)]
    manifest, twin = episode.env.snapshot(snapshot_id), episode.twin
    if manifest['snapshot_id'] != snapshot_id:
        raise RequestRejected('Use native paired pixels from one named exposure.')
    for pick in picks:
        _calibration(manifest, pick['camera'])
    def current():
        latest = getattr(episode, 'latest_snapshot', None) or {}
        return (latest.get('snapshot_id', snapshot_id) == twin.snapshot_id == snapshot_id
                and twin.state_version == manifest['state_version'] == episode.state.state_version)
    with twin.cv:
        version = twin.version
        if not current():
            raise RequestRejected('Use the current published exposure for feature_delta.')
    if uid := request.get('uid'):
        _, table, live = published_heights(episode, manifest)
        row, masks, reliable = live.get(uid, ({}, {}, False))
        height = height_planes(row, table).get(request['plane'])
        if (not reliable or height is None or row.get('identity_state') == 'unresolved' or picks[0]['camera'] not in masks):
            raise RequestRejected('Use a visible resolved UID with a supported plane in this exposure.')
    result = feature_delta(manifest['cameras'], picks, height)
    with twin.cv:
        if twin.version != version or not current():
            raise RequestRejected('Exposure changed during measurement. Recheck both features.')
    valid = 'delta_m' in result
    return ToolOutput(extra=dict(snapshot_id=snapshot_id, version=version, objects=[], found=valid, feature_delta=result,
                      geometry=dict(valid=valid, contact_ready=False, reasons=[result['reason']])))

def convert_coordinates(episode, snapshot_id, request):
    targets, raw_points = request["cameras"], request["points"]
    axes = request.get("directed_axes")
    if "directed_axes" in request:
        if not isinstance(axes, list) or not 1 <= len(axes) <= 4:
            raise RequestRejected("Supply 1 to 4 directed_axes.")
        for axis in axes:
            if (not isinstance(axis, dict) or set(axis) != {"from_index", "to_index"}
                    or any(type(i) is not int or not 0 <= i < len(raw_points) for i in axis.values())
                    or axis["from_index"] == axis["to_index"]):
                raise RequestRejected("Each directed axis needs distinct zero-based from_index and to_index into points.")
    if any("snapshot_id" in p and "world_xyz_m" in p for p in raw_points):
        raise RequestRejected("Only pixel points accept snapshot_id.")
    if any("snapshot_id" in p and (not isinstance(p["snapshot_id"], str) or not p["snapshot_id"].strip())
           for p in raw_points):
        raise RequestRejected("Each point snapshot_id must be a nonempty string.")
    sources = [(snapshot_id, t) for t in targets]
    sources.extend((p.get("snapshot_id", snapshot_id), p.get("camera")) for p in raw_points)
    primary, snap_ctx, infos = snapshot_contexts(episode, snapshot_id, sources)
    primary_manifest, primary_version, _, _ = primary
    target_infos = dict(zip(targets, infos[:len(targets)]))
    point_infos = infos[len(targets):]
    multi_snap = len(snap_ctx) > 1
    cal_cache = {}
    def _get_cal(sid, native_cam):
        key = (sid, native_cam)
        if key not in cal_cache:
            cal_cache[key] = _read_calibration(snap_ctx[sid][0], native_cam)
        return cal_cache[key]
    target_cals = {t: _get_cal(info["snapshot_id"], info["camera"]) for t, info in target_infos.items()}
    results = []
    for raw_point, pinfo in zip(raw_points, point_infos):
        if pinfo is not None:
            pt_sid, native_cam = pinfo["snapshot_id"], pinfo["camera"]
            _, _, table, live = snap_ctx[pt_sid]
            point = dict(raw_point, camera=native_cam)
            pt_cals = {native_cam: _get_cal(pt_sid, native_cam)}
        else:
            pt_sid, native_cam = snapshot_id, None
            point = raw_point
            pt_cals = {}
        if "pixel_xy" in point:
            point = dict(point, pixel_rc=point["pixel_xy"][::-1], plane_z_m=table)
            provenance = dict(plane_z_m=table, source_uid=None, reliable=False, basis="table_support_prior")
        elif "pixel_rc" in point:
            provenance = _height_provenance(point, live, table)
            if "uid" in point:
                point = dict(point, plane_z_m=provenance["plane_z_m"])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            try:
                xyz, reason = _world_point(point, pt_cals)
            except (OverflowError, np.linalg.LinAlgError):
                xyz, reason = None, "invalid_point"
            views = {name: _invalid(reason) if xyz is None else _projection(xyz, target_cals[name]) if target_cals[name]
                     else _invalid("target_calibration_unavailable") for name in targets}
        valid = any(view["valid"] for view in views.values())
        row = dict(valid=valid, world_xyz_m=xyz.tolist() if xyz is not None else None, views=views,
                   reason=None if valid else reason or "no_in_frame_projection")
        if "plane_z_m" in point:
            row["basis"] = "conditional_plane_intersection"
            row["height_provenance"] = provenance
            if point["plane_z_m"] is not None and reason not in {"nonfinite_plane", "invalid_point"}:
                row["assumed_plane_z_m"] = point["plane_z_m"]
        else:
            row["basis"] = "supplied_world_point"
        if pinfo is not None and (pinfo["aliased"] or multi_snap):
            row["source_snapshot_id"] = pt_sid
            if pinfo["phase"] is not None:
                row["phase"] = pinfo["phase"]
        results.append(row)
    extra = dict(snapshot_id=primary_manifest["snapshot_id"], version=primary_version,
                 objects=[], found=any(row["valid"] for row in results), coordinates=results,
                 geometry=dict(valid=all(row["valid"] for row in results),
                               reasons=["coordinate_conversion_only"]))
    if multi_snap:
        extra["snapshots_used"] = list(snap_ctx)
    if axes:
        axis_rows, radians = [], []
        for axis in axes:
            p0 = results[axis["from_index"]]["world_xyz_m"]
            p1 = results[axis["to_index"]]["world_xyz_m"]
            if p0 is None or p1 is None:
                axis_rows.append(dict(axis, valid=False, reason="invalid_endpoint"))
                continue
            dx, dy = float(p1[0] - p0[0]), float(p1[1] - p0[1])
            length = float(np.hypot(dx, dy))
            if not np.isfinite(length) or length < 0.003 - 1e-12:
                axis_rows.append(dict(axis, valid=False, length_xy_m=round(length, 5) if np.isfinite(length) else None,
                                      reason="points_too_close_xy"))
                continue
            rad = float(np.arctan2(dy, dx))
            if rad == -np.pi:
                rad = np.pi
            radians.append(rad)
            axis_rows.append(dict(axis, valid=True, vector_xy_m=[round(dx, 5), round(dy, 5)],
                                  length_xy_m=round(length, 5), heading_deg=round(float(np.degrees(rad)), 2),
                                  heading_rad=round(rad, 5), reason=None))
        extra["directed_axes"] = axis_rows
        if len(axis_rows) == 2:
            if len(radians) == 2:
                diff = radians[1] - radians[0]
                delta_rad = float(np.arctan2(np.sin(diff), np.cos(diff)))
                delta_deg = float(np.degrees(delta_rad))
                extra["directed_turn"] = dict(valid=True, from_axis=0, to_axis=1, delta_yaw_deg=round(delta_deg, 2),
                                              delta_yaw_rad=round(delta_rad, 5),
                                              is_near_180_flip=bool(abs(delta_deg) >= 150.0 - 1e-9),
                                              reason=None)
            else:
                extra["directed_turn"] = dict(valid=False, from_axis=0, to_axis=1, reason="invalid_directed_axis")
    return ToolOutput(extra=extra)

def _slice(masks, cameras, z):
    """Intersect calibrated silhouettes on a bounded, square-cell world XY raster."""
    views, view_clipped = {}, {}
    for name, mask in masks.items():
        cam = cameras.get(name)
        if not cam or np.shape(mask) != cam[2]:
            continue
        k, t, _ = cam
        mask = np.asarray(mask, 'uint8')
        x, y, w, h = cv2.boundingRect(mask)
        if min(w, h) < 2 or cv2.countNonZero(mask) < 3 or abs(z - t[2, 3]) < 1e-6:
            continue
        # Plane homography maps world [X,Y,1] to [u*d,v*d,d] with optical depth d.
        H = k @ t[:3, :3].T
        H[:, 2] = H @ ([0, 0, z] - t[:3, 3])
        corners = np.array([[x, y, 1], [x+w, y, 1], [x+w, y+h, 1], [x, y+h, 1]], float)
        try:
            world = np.linalg.solve(H, (corners - [.5, .5, 0]).T).T
        except np.linalg.LinAlgError:
            continue
        if np.all(world[:, 2] > 0) and np.isfinite(world).all():
            xy = world[:, :2] / world[:, 2:]
            views[name] = mask, H, xy.min(0), xy.max(0)
            view_clipped[name] = bool(x == 0 or y == 0 or x+w == mask.shape[1] or y+h == mask.shape[0])
    if views:
        # Prefer unclipped calibrated views so a border-clipped wrist frame cannot truncate a complete head view.
        unclipped = {n: v for n, v in views.items() if not view_clipped[n]}
        if unclipped:
            views, clipped = unclipped, False
        else:
            clipped = True
        low = np.max([v[2] for v in views.values()], axis=0)
        span = np.min([v[3] for v in views.values()], axis=0) - low
        if np.all(span > 0):
            step = span.max() / 112
            origin = low + step / 2
            grid = [[step, 0, origin[0]], [0, step, origin[1]], [0, 0, 1]]
            shape = tuple(np.maximum(1, np.ceil(span / step).astype(int)))
            raster = np.bitwise_and.reduce([cv2.warpPerspective(mask, H @ grid, shape, flags=cv2.WARP_INVERSE_MAP)
                                            for mask, H, *_ in views.values()])
            if cv2.countNonZero(raster) >= 6:
                return raster, origin, step, list(views), clipped

def _footprint(uid, live, cameras, table, plane, z):
    row, masks, reliable = live.get(uid, ({}, {}, False))
    planes = height_planes(row, table) or dict(support=table)
    top, support = planes.get('top'), planes.get('support')
    auto = plane == 'auto' and z is None
    if auto:
        thickness = .020 if row.get('quality') == 'coarse' else .015
        plane = 'top' if top is not None and (support is None or top > support + thickness) else 'support'
    plane, z = (plane, planes.get(plane)) if z is None else ('explicit', finite_number(z))
    data = _slice(masks, cameras, z) if z is not None else None
    if auto and plane == 'top' and support is not None and len(masks) > 1 and not row.get('held_by'):
        # An overestimated box top can cut through only a sliver of the visual hull.
        base = _slice(masks, cameras, support)
        def area(sample):
            return cv2.countNonZero(sample[0]) * sample[2]**2 if sample else 0
        if base and len(base[3]) > 1 and area(data) < .6 * area(base):
            plane, z, data = 'support', support, base
    if not data:
        return dict(uid=uid, valid=False, reason='no_calibrated_mask_slice' if z is not None else 'plane_unavailable'), None
    mask, origin, step, names, clipped = data
    points = cv2.findNonZero(mask)[:, 0].astype(float)
    center = points.mean(0)
    offsets = points - center
    values, axes = np.linalg.eigh(offsets.T @ offsets / len(points))
    if values[0] < 1e-6:
        return dict(uid=uid, valid=False, reason='degenerate_slice'), None
    major, cross = axes.T[::-1]
    normalized = offsets @ axes / np.sqrt(values)
    skew = (normalized * normalized * normalized).mean(0)
    def yaw(v):
        return round(float(np.degrees(np.arctan2(v[1], v[0]))), 2)
    def directed(axis, s):
        return yaw(axis * np.sign(s)) if abs(s) > .02 else None
    # Combine standardized skew along both axes so a minor-axis stem remains directed.
    heading = axes @ skew
    rot180 = cv2.warpAffine(mask, cv2.getRotationMatrix2D(tuple(center), 180.0, 1.0),
                            mask.shape[::-1], flags=cv2.INTER_NEAREST)
    kernel3 = np.ones((3, 3), np.uint8)
    area_px = max(cv2.countNonZero(mask), 1)
    asym_1px = min(max(cv2.countNonZero(rot & (cv2.dilate(mask, kernel3) == 0)),
                       cv2.countNonZero(mask & (cv2.dilate(rot, kernel3) == 0)))
                   for rot in (rot180, cv2.flip(mask, -1))) / area_px
    contour = max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    epsilon = 1.2
    while len(poly := cv2.approxPolyDP(contour, epsilon, True)) > 12:
        epsilon *= 1.3
    xy = origin + center * step
    info = dict(uid=uid, valid=True, plane=plane, plane_z_m=z, support_z_m=support, top_z_m=top,
                cameras_used=names, pose_reliable=reliable, clipped=clipped,
                basis='single_view_plane' if len(names) == 1 else 'visual_hull_slice', centroid_xy_m=xy.round(5).tolist(),
                area_cm2=round(float(len(points)*step**2*1e4), 2), major_yaw_deg=round(yaw(major) % 180, 2),
                directed_yaw_deg=directed(major, skew[1]), cross_asymmetry_yaw_deg=directed(cross, skew[0]),
                shape_heading_deg=yaw(heading) if np.linalg.norm(heading) > .05 else None,
                footprint_180_symmetric=bool(np.linalg.norm(heading) <= .05 or asym_1px < .06),
                obb_extent_xy_m=((np.ptp(offsets @ axes, axis=0)[::-1]+1)*step).round(5).tolist(),
                polygon_xyz_m=[[round(float(x), 5), round(float(y), 5), z] for x,y in origin + poly[:,0]*step])
    return info, (mask, center, step, xy, verified_mask_row(row))

def _align(source, target):
    a, (mask, center, step, xy, a_verified) = source
    b, (other, dest, pitch, goal, b_verified) = target
    delta, scale = xy - goal, step / pitch
    areas = cv2.countNonZero(mask) * scale**2, cv2.countNonZero(other)
    def score(deg, shift=0):
        transform = cv2.getRotationMatrix2D(tuple(center), -deg, scale)  # raster rows increase with world Y
        transform[:, 2] += dest - center + shift
        moved = cv2.warpAffine(mask, transform, other.shape[::-1], flags=cv2.INTER_NEAREST)
        overlap = min(*areas, cv2.countNonZero(moved & other))
        return float(overlap / (sum(areas) - overlap))
    # Search rotations in metric XY, independent of PCA. Break exact symmetry ties by least motion.
    def wrap(d):
        return (d + 180) % 360 - 180
    def rank(peak):
        return peak[0], -abs(peak[1])
    def refine(d):
        angles = (wrap(d + k / 2) for k in range(-4, 5))
        return max(((score(a), a) for a in angles), key=rank)
    coarse = {d: score(d) for d in range(-180, 180, 2)}
    peaks = [d for d, v in coarse.items() if v >= coarse[wrap(d - 2)] and v >= coarse[wrap(d + 2)]]
    peaks = sorted(peaks, key=lambda d: (coarse[d], -abs(d)), reverse=True)[:8]
    opposite = wrap(peaks[0] + 180)
    if opposite not in peaks:
        peaks.append(opposite)
    refined_peaks = [refine(d) for d in peaks]
    iou, angle = max(refined_peaks, key=rank)
    # Each promotion strictly improves IoU on the finite half-degree grid.
    while True:
        iou_180, opposite = refine(wrap(angle + 180))
        if iou_180 <= iou:
            break
        iou, angle = iou_180, opposite
    margin_180 = iou - iou_180
    ambiguous = bool(a['clipped'] or b['clipped'] or iou_180 >= iou - .01
                     or any(v >= iou - .01 and abs(wrap(d - angle)) > 30 for d, v in coarse.items())
                     or any(v >= iou - .01 and abs(wrap(d - angle)) > 30 for v, d in refined_peaks))
    current = round(score(0, delta / pitch), 4)
    return dict(compare_uid=b['uid'], delta_xy_m=delta.round(5).tolist(), distance_mm=round(float(np.linalg.norm(delta)*1e3), 2),
                principal_yaw_diff_deg=round((b['major_yaw_deg']-a['major_yaw_deg']+90) % 180 - 90, 2),
                shape_heading_diff_deg=angle, best_align_rotation_deg=angle, max_aligned_shape_iou=round(iou, 4),
                rotation_ambiguous=ambiguous, iou_at_180_flip=round(iou_180, 4), iou_180_margin=round(margin_180, 4),
                heading_180_resolved=bool(not ambiguous and not a['footprint_180_symmetric']
                                          and not b['footprint_180_symmetric'] and iou >= .50
                                          and margin_180 >= .03 and a_verified and b_verified),
                planar_iou_at_current_pose=current, current_planar_iou=current)

def footprints(episode, result, plane, z, compare_uid, compare_snapshot_id=None, *, compare_manifest=None):
    from twin_rua.services.twin.grasp import grasp_stability_risk
    if compare_snapshot_id is not None and not compare_uid:
        raise RequestRejected("compare_snapshot_id requires compare_uid.")
    sid = result['snapshot_id']
    manifest = getattr(episode, "latest_snapshot", None)
    if not manifest or manifest['snapshot_id'] != sid:
        manifest = episode.env.snapshot(sid)
    version, table, live = published_heights(episode, manifest)
    if version != result.get('version'):
        for obj in result['objects']:
            obj['footprint'] = dict(uid=obj['uid'], valid=False, reason='publication_changed')
        return
    cameras = {name: _read_calibration(manifest, name) for name in manifest['cameras']}
    if compare_uid:
        if compare_snapshot_id is not None and compare_snapshot_id != sid and compare_manifest is None:
            compare_manifest = episode.env.snapshot(compare_snapshot_id)
        compare_sid = compare_manifest['snapshot_id'] if compare_manifest is not None else sid
        if compare_sid != sid:
            result['snapshots_used'] = [sid, compare_sid]
            _, target_table, target_live = published_heights(episode, compare_manifest)
            target_cameras = {name: _read_calibration(compare_manifest, name) for name in compare_manifest['cameras']}
            target = _footprint(compare_uid, target_live, target_cameras, target_table, plane, z)
        else:
            target = _footprint(compare_uid, live, cameras, table, plane, z)
        if compare_snapshot_id is not None:
            target[0]['snapshot_id'] = compare_sid
        result['compare_footprint'] = target[0]
    for obj in result['objects']:
        source = _footprint(obj['uid'], live, cameras, table, plane, z)
        obj['footprint'] = source[0]
        if source[1] and grasp_stability_risk(dict(live[obj['uid']][0], footprint=source[0])):
            obj['grasp_stability_risk'] = True
        if compare_uid and source[1] and target[1]:
            align = _align(source, target)
            if compare_snapshot_id is not None:
                align['compare_snapshot_id'] = target[0]['snapshot_id']
            result['alignment'] = align
