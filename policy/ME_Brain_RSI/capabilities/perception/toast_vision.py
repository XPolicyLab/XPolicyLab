"""RGB scene measurement for make_toast_random (head camera, public asset geometry).

Reuses the random-task toaster/bread detectors of ``toast_conveyor_vision``: the two
dark slot openings fitted with the public roof geometry give the toaster root, yaw
and variant; the upright slice silhouettes give the shelf row. Both are measured
once while the arms are still at home (nothing occludes the shelf), then the row is
updated as slices are taken.
"""
import math

import numpy as np

from ..executor import _log
from . import toast_conveyor_vision as tcv

ROW_PITCH = 0.025
BREAD_HALF = 0.0585
PUBLIC_ROOT_HEIGHT = 0.080


def rz(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


TOASTER_YAW_RANGE = (math.radians(-105.0), math.radians(-75.0))   # public task randomisation


def body_points(variant):
    """Corners of the public toaster body box in the toaster frame (root at the table + 0.08)."""
    asset = tcv.toast_body_asset(variant)
    x0, x1, y0, y1 = asset["footprint"]
    return np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (-PUBLIC_ROOT_HEIGHT, asset["roof"])])


def fit_toaster_body(ctx, image, camera):
    """Toaster root/yaw/variant from the learned 'toaster' mask and the public body box.

    The body silhouette is fitted by symmetric image-boundary distance (the same loss as
    the pack object fits); the yaw prior of the task randomisation resolves the half-turn
    symmetry of the box and the two variants are told apart by their footprints.
    """
    from scipy.optimize import least_squares
    from .containers_vision import boundary_samples, line_distance, project_points, contours
    import cv2
    try:
        proposals = tcv._learned_toast_mask(ctx, "toaster", camera)
    except Exception as error:
        _log(ctx, "toaster_mask_error", error=str(error)[:120])
        return None
    if proposals is None:
        return None
    pieces = contours(proposals, area=400, close=0)
    if not pieces:
        return None
    contour = max(pieces, key=len)
    polygon = cv2.convexHull(np.asarray(contour, np.float32)).reshape(-1, 2)
    observed = boundary_samples(polygon, 64)
    moments = cv2.moments(polygon)
    pixel = np.array([moments["m10"] / max(moments["m00"], 1e-9), moments["m01"] / max(moments["m00"], 1e-9)])
    guess = np.asarray(ctx.perception.project(pixel, ctx.table_z + 0.12, camera, ctx.state, image.shape), float)[:2]
    root_z = ctx.table_z + PUBLIC_ROOT_HEIGHT
    best = None
    per_variant = {}
    variants = (0, 1) if ctx.task_name == 'make_toast' else (2, 4)
    for variant in variants:
        points = body_points(variant)

        def silhouette(parameters):
            x, y, yaw = parameters
            world = points @ rz(yaw).T + [x, y, root_z]
            uv = project_points(ctx, world, camera)
            return cv2.convexHull(uv.astype(np.float32)).reshape(-1, 2)

        def residual(parameters):
            predicted = silhouette(parameters)
            return np.r_[line_distance(boundary_samples(predicted, 64), polygon), line_distance(observed, predicted)]

        for yaw0 in (-math.pi / 2, math.radians(-100.0), math.radians(-80.0)):
            lower = [guess[0] - 0.08, guess[1] - 0.08, TOASTER_YAW_RANGE[0] - 0.05]
            upper = [guess[0] + 0.08, guess[1] + 0.08, TOASTER_YAW_RANGE[1] + 0.05]
            fit = least_squares(residual, np.clip([guess[0], guess[1], yaw0], np.array(lower) + 1e-6, np.array(upper) - 1e-6),
                                bounds=(lower, upper), diff_step=1e-3, loss="soft_l1", f_scale=1.5, max_nfev=60)
            score = float(np.sqrt(np.mean(fit.fun ** 2)))
            if variant not in per_variant or score < per_variant[variant][0]:
                per_variant[variant] = (score, fit.x)
            if best is None or score < best[0]:
                best = (score, variant, fit.x)
    score, variant, (x, y, yaw) = best
    # At oblique angles, prefer the knob model when both body silhouettes fit similarly.
    if variant == 4 and 2 in per_variant and per_variant[2][0] < 1.15 * score:
        variant = 2
        score, (x, y, yaw) = per_variant[2]
    _log(ctx, "toaster_body_fit", variant=variant, root=[round(x, 4), round(y, 4)], yaw=round(float(yaw), 4), pixel_error=round(score, 2),
         scores={k: round(v[0], 2) for k, v in per_variant.items()})
    if score > 6.0:
        return None
    return np.array([x, y, root_z]), float(yaw), int(variant)


def refine_slots(ctx, image, camera, root, yaw, variant):
    """Snap the toaster pose to the two slot openings seen on the roof.

    Here the slots are whatever on the roof differs from the roof colour, so the search
    works for dark, bright or table-coloured openings alike.
    """
    import cv2
    from .containers_vision import project_points
    try:
        mask = tcv._learned_toast_mask(ctx, "toaster", camera)
    except Exception:
        mask = None
    if mask is None or mask.sum() < 400:
        return root, yaw, None
    asset = tcv.toast_body_asset(variant)
    roof_z = root[2] + asset["roof"]
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)

    def slot_polygons(x, y, angle):
        out = []
        for x0, x1, y0, y1 in asset["slots"]:
            local = np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
            world = local @ rz(angle).T + [x, y, roof_z]
            out.append(np.round(project_points(ctx, world, camera)).astype(np.int32))
        return out

    def roof_colour(polys):
        canvas = mask.astype(np.uint8).copy()
        for poly in polys:
            cv2.fillConvexPoly(canvas, poly, 0)
        pixels = lab[canvas > 0]
        return np.median(pixels, axis=0) if len(pixels) else None

    base = roof_colour(slot_polygons(root[0], root[1], yaw))
    if base is None:
        return root, yaw, None
    distance = np.linalg.norm(lab - base, axis=2)
    distance[~mask] = 0.0
    best = None
    for d_yaw in np.radians(np.arange(-12.0, 12.1, 1.5)):
        along = np.array([math.cos(yaw + d_yaw), math.sin(yaw + d_yaw)])
        for da in np.arange(-0.015, 0.0151, 0.005):
            dx, dy = along * da
            polys = slot_polygons(root[0] + dx, root[1] + dy, yaw + d_yaw)
            inside = np.zeros(mask.shape, np.uint8)
            for poly in polys:
                cv2.fillConvexPoly(inside, poly, 1)
            ring = cv2.dilate(inside, np.ones((9, 9), np.uint8)) - inside
            area_in, area_ring = int(inside.sum()), int(ring.sum())
            if area_in < 30 or area_ring < 30:
                continue
            score = float(distance[inside > 0].mean() - distance[ring > 0].mean())
            if best is None or score > best[0]:
                best = (score, dx, dy, d_yaw)
    if best is None:
        return root, yaw, None
    score, dx, dy, d_yaw = best
    for fine in np.radians(np.arange(-1.0, 1.01, 0.5)):
        if abs(fine) < 1e-6:
            continue
        polys = slot_polygons(root[0] + dx, root[1] + dy, yaw + d_yaw + fine)
        inside = np.zeros(mask.shape, np.uint8)
        for poly in polys:
            cv2.fillConvexPoly(inside, poly, 1)
        ring = cv2.dilate(inside, np.ones((9, 9), np.uint8)) - inside
        if int(inside.sum()) < 30 or int(ring.sum()) < 30:
            continue
        candidate = float(distance[inside > 0].mean() - distance[ring > 0].mean())
        if candidate > score:
            score, best = candidate, (candidate, dx, dy, d_yaw + fine)
    score, dx, dy, d_yaw = best
    refined_root = np.array([root[0] + dx, root[1] + dy, root[2]])
    _log(ctx, "toaster_slot_refine", dx=round(float(dx), 4), dy=round(float(dy), 4), dyaw=round(float(d_yaw), 4), score=round(score, 2))
    return refined_root, float(yaw + d_yaw), score


def roof_axis_view(ctx, camera, toaster):
    """Measure the long axis of the roof and slots in a metric rectified RGB patch."""
    import cv2

    if camera not in ctx.vision:
        return None
    image = tcv._toast_rgb(ctx, camera)
    h, w = image.shape[:2]
    origin, rotation, fx, fy = ctx.perception.camera_geometry(camera, ctx.state, image.shape)
    asset = tcv.toast_body_asset(toaster["variant"])
    root = np.asarray(toaster["root"]) + [0., 0., asset["roof"]]
    axis_rotation = rz(toaster["yaw"])[:2, :2]
    # The rectified image has one millimetre per pixel in both local roof axes.
    x0, x1, y0, y1 = asset["footprint"]
    margin = .015
    lower = np.array([x0 - margin, y0 - margin])
    size = np.ceil(1000 * (np.array([x1 + margin, y1 + margin]) - lower)).astype(int) + 1
    rect = np.array([[0, 0], [size[0]-1, 0], size-1, [0, size[1]-1]], np.float32)
    world = np.column_stack(((lower + rect / 1000.) @ axis_rotation.T, np.zeros(4))) + root
    local = (world - origin) @ rotation
    if np.any(local[:, 2] >= -.03):
        return None
    pixels = np.column_stack((w/2 - fx*local[:, 0]/local[:, 2], h/2 + fy*local[:, 1]/local[:, 2])).astype(np.float32)
    if abs(cv2.contourArea(pixels)) < 300:
        return None
    transform = cv2.getPerspectiveTransform(pixels, rect)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    roof = cv2.warpPerspective(gray, transform, tuple(size))
    valid = cv2.warpPerspective(np.full((h,w), 255, np.uint8), transform, tuple(size))
    valid = cv2.erode(valid, np.ones((7,7), np.uint8))
    segments = cv2.createLineSegmentDetector().detect(roof)[0]
    if segments is None:
        return None
    # Distinct slot lips or casing edges must independently support the same axis.
    reference = [(x0, x1, y0), (x0, x1, y1)]
    for left, right, near, far in asset["slots"]:
        reference.extend([(left, right, near), (left, right, far)])
    edges = {}
    for segment in segments.reshape(-1, 2, 2):
        ij = np.rint(segment).astype(int)
        if np.any(ij < 0) or np.any(ij >= size) or not np.all(valid[ij[:, 1], ij[:, 0]] > 250):
            continue
        ends = segment / 1000. + lower
        centre = ends.mean(axis=0)
        dx, dy = ends[1] - ends[0]
        length = math.hypot(dx, dy)
        angle = (math.atan2(dy, dx) + math.pi/2) % math.pi - math.pi/2
        if length < .035 or abs(angle) > math.radians(22):
            continue
        # Compare line intercepts at the model origin, independent of the seed yaw error.
        intercept = centre[1] - centre[0] * math.tan(angle)
        index = min(range(len(reference)), key=lambda i: abs(intercept - reference[i][2]))
        left, right, side = reference[index]
        if abs(intercept-side) > .012 or np.min(ends[:,0]) < left-.018 or np.max(ends[:,0]) > right+.018:
            continue
        if index not in edges or length > edges[index][1]:
            edges[index] = (angle, length)
    if len(edges) < 2:
        return None
    # Seed each consensus with an actual edge; a long reflection cannot count twice.
    consensus = max(([i for i, (angle, _) in edges.items() if abs(angle-seed) < math.radians(4)]
                     for seed, _ in edges.values()), key=lambda group: sum(edges[i][1] for i in group))
    if (not any(i >= 2 for i in consensus)
            or np.ptp([reference[i][2] for i in consensus]) < .020):
        return None
    angles, lengths = np.array([edges[i] for i in consensus]).T
    return float(np.average(angles, weights=lengths)), np.asarray(origin).copy()


def agree_roof_axes(head, wrist, target):
    """Accept two independently observed directions with a useful angular baseline."""
    if head is None or wrist is None:
        return None
    head_ray, wrist_ray = head[1] - target, wrist[1] - target
    baseline = np.linalg.norm(np.cross(head_ray, wrist_ray)) / max(np.linalg.norm(head_ray)*np.linalg.norm(wrist_ray), 1e-9)
    if baseline < .12 or abs(head[0] - wrist[0]) > math.radians(5):
        return None
    return (head[0] + wrist[0]) / 2


def add_rack_edge_heights(ctx, slices, image, camera):
    """Triangulate the observed upper crust peaks before the donor occludes the row."""
    measured = ctx.memory.get("bread_stereo", {})
    points, errors = measured.get("points", []), measured.get("ray_errors", [])
    if len(points) != len(slices) or len(errors) != len(slices):
        grid = ctx.memory.get("random_bread_grid", {}).get("points", [])
        if len(grid) != len(slices):
            return
        # These are the original head peak rays projected onto the rack plane.
        head_peaks = tcv.world_pixels(ctx, grid, image.shape, camera)
        for wrist in ("cam_left_wrist", "cam_right_wrist"):
            if wrist not in ctx.vision:
                continue
            peaks, shape = tcv._wrist_bread_peaks(ctx, wrist, len(slices))
            if len(peaks) != len(slices):
                continue
            predicted = tcv.world_pixels(ctx, grid, shape, wrist)
            # Image x may run in the opposite direction in the wrist view.
            order = np.argsort(predicted[:, 0])
            pairs = [None] * len(slices)
            for i, peak in zip(order, peaks):
                pairs[i] = tcv._triangulate(ctx, [head_peaks[i], peak], [camera, wrist], [image.shape, shape])
            if all(error < .006 and np.linalg.norm(np.asarray(seed) - point) < ROW_PITCH
                   for seed, (point, error) in zip(grid, pairs)):
                points, errors = zip(*pairs)
                break
    if len(points) == len(slices) and len(errors) == len(slices):
        normal = slices[0]["normal"]
        for bread, i in zip(slices, np.argsort(np.asarray(points) @ normal)):
            bread["carry_top_z"] = float(points[i][2])
            bread["carry_z_error"] = float(errors[i])


def measure_rgb(ctx, count):
    """Fresh measurement of the toaster and ``count`` shelf slices; None when either is missing."""
    image, camera = tcv.head_image(ctx)
    body = fit_toaster_body(ctx, image, camera) if ctx.task_name == 'make_toast' else None
    prefer_body = body is not None and body[2] == 1
    toaster = (body[0], body[1], body[2], None, None) if prefer_body else tcv._toast_slots(ctx, image, camera)
    if toaster is None:
        if ctx.task_name != 'make_toast':
            body = fit_toaster_body(ctx, image, camera)
        if body is not None:
            toaster = (body[0], body[1], body[2], None, None)
    breads = tcv.measure_breads(ctx, count=count)
    if toaster is None or breads is None:
        _log(ctx, "toast_rgb_missing", toaster=toaster is not None, breads=breads is not None,
             detail=ctx.memory.get("random_toaster_detection"), bread_detail=ctx.memory.get("bread_detection"))
        return None
    root, yaw, variant, _, _ = toaster
    centres, rack_yaw, confidence = breads
    root = np.asarray(root, float)
    root[2] = ctx.table_z + PUBLIC_ROOT_HEIGHT
    # Metallic-slot fitting must not overwrite the long-lever body pose.
    if ctx.task_name == 'make_toast' and prefer_body:
        _log(ctx, 'toaster_pose_source', source='public_cad_body')
    else:
        _log(ctx, 'toaster_pose_source', source='legacy_slots',
             body_variant=None if body is None else int(body[2]), variant=int(variant))
        try:
            root, yaw, _ = refine_slots(ctx, image, camera, root, float(yaw), int(variant))
        except Exception as error:
            _log(ctx, "toaster_slot_refine_error", error=str(error)[:120])
    normal = np.array([math.cos(rack_yaw), math.sin(rack_yaw), 0.0])
    slices = []
    for index, point in enumerate(sorted(centres, key=lambda p: float(np.asarray(p)[:2] @ normal[:2]))):
        top = np.asarray(point, float) + np.array([0.0, 0.0, 0.012])
        centre = top - np.array([0.0, 0.0, BREAD_HALF])
        slices.append(dict(name=f"bread_rgb_{index}", label=f"bread_{index}", centre=centre, normal=normal.copy(),
                           up=np.array([0.0, 0.0, 1.0])))
    add_rack_edge_heights(ctx, slices, image, camera)
    scene = dict(toaster=dict(root=root, rotation=rz(yaw), yaw=float(yaw), variant=int(variant), joints=[]),
                 breads=slices, rack_yaw=float(rack_yaw), confidence=float(confidence))
    _log(ctx, "toast_rgb", root=root.round(4).tolist(), yaw=round(float(yaw), 4), variant=int(variant),
         rack_yaw=round(float(rack_yaw), 4), confidence=float(confidence),
         breads=[b["centre"].round(4).tolist() for b in slices])
    return scene


def scene_from_rgb(ctx):
    """Cached scene: measured once at the start, slices removed as the program takes them."""
    cache = ctx.memory.get("toast_rgb_scene")
    if cache is None:
        expected = int(ctx.memory.get("toast_slices_expected", 4))
        scene = measure_rgb(ctx, expected)
        if scene is None:
            return dict(toaster=None, breads=[])
        ctx.memory["toast_rgb_scene"] = scene
        cache = scene
    taken = set(ctx.memory.get("toast_slices_taken", []))
    return dict(toaster=cache["toaster"], breads=[b for b in cache["breads"] if b["label"] not in taken])
