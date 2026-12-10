"""Pure RGB-D geometry, visible-surface detection and image annotation.

Visible surfaces approximate regions, not complete objects. No simulator
segmentation, object truth or cross-view matching is used.
"""
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from disproof_rua.types import CameraFrame, Pose, Object, Region


def point_cloud(frame: CameraFrame) -> np.ndarray:
    if frame.depth is None:
        raise ValueError("Region estimation requires calibrated depth")
    return project_depth(frame.depth, frame.intrinsics, frame.world_from_camera)


def project_depth(depth: np.ndarray, intrinsics: np.ndarray, world_from_camera: np.ndarray) -> np.ndarray:
    """Back-project camera-axis distances, including invalid entries, into world metres."""
    rows, columns = np.indices(depth.shape)
    rays = np.stack((columns, rows, np.ones_like(rows)), axis=-1) @ np.linalg.inv(intrinsics).T
    camera_points = rays * depth[..., None]
    return camera_points @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]


def visible_region(points: np.ndarray, sequence: int) -> Region:
    """Fit a world-aligned region to a measured visible patch, not its hidden extent."""
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 9 or not np.isfinite(points).all():
        raise ValueError('A visible region needs at least nine finite world points')
    lower, upper = np.quantile(points, [.1, .9], axis=0)
    return Region(sequence, Pose(tuple((lower + upper) / 2), (0., 0., 0., 1.)),
                  tuple(np.maximum(upper - lower, .001)))


def connected_surface(cloud: np.ndarray, valid: np.ndarray,
                      seed: tuple[int, int] | None = None) -> np.ndarray:
    """Return one coherent visible surface mask; do not average separate layers."""
    indices = np.arange(valid.size).reshape(valid.shape)
    rows, columns = [], []
    for first, second in ((np.s_[:-1, :], np.s_[1:, :]),
                          (np.s_[:, :-1], np.s_[:, 1:])):
        distance = np.linalg.norm(cloud[first] - cloud[second], axis=2)
        neighbors = valid[first] & valid[second]
        samples = distance[neighbors]
        spacing = float(np.median(samples)) if len(samples) else 0.
        connected = neighbors & (distance <= max(.01, 3. * spacing))
        rows.append(indices[first][connected])
        columns.append(indices[second][connected])
    graph = coo_matrix((np.ones(sum(len(row) for row in rows)),
                        (np.concatenate(rows), np.concatenate(columns))),
                       shape=(valid.size, valid.size)).tocsr()
    _, labels = connected_components(graph, directed=False)
    labels = labels.reshape(valid.shape)
    if seed is not None:
        x, y = seed
        if not valid[y, x]:
            raise ValueError('The foreground seed needs valid depth')
        selected = valid & (labels == labels[y, x])
        if np.count_nonzero(selected) < 9:
            raise ValueError('Too few connected foreground pixels; select a larger visible patch')
        return selected
    components, counts = np.unique(labels[valid], return_counts=True)
    largest = int(np.argmax(counts))
    # Match the estimator's 10% outlier tolerance, without combining surfaces.
    if counts[largest] < .9 * np.count_nonzero(valid):
        raise ValueError('Selected patch spans separate depth surfaces; choose a tighter visible patch or another view')
    return valid & (labels == components[largest])


def estimate_region(frame: CameraFrame, bbox: list[float],
                    seed: tuple[float, float] | None = None) -> Region:
    """A robust visible-patch box, not segmentation or a complete object model.

    bbox uses 0..1000 coordinates on the full image. Its orientation is aligned
    with the world axes; no unobserved object rotation is inferred. Ambiguous
    selections crossing separate depth surfaces require a narrower selection.
    """
    if len(bbox) != 4 or not np.isfinite(bbox).all():
        raise ValueError("bbox needs four finite coordinates")
    left, top, right, bottom = bbox
    if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 1000):
        raise ValueError("bbox must be inside 0..1000")
    cloud = point_cloud(frame)
    assert frame.depth is not None
    height, width = cloud.shape[:2]
    x0, x1 = int(left * width / 1000), int(np.ceil(right * width / 1000))
    y0, y1 = int(top * height / 1000), int(np.ceil(bottom * height / 1000))
    patch = cloud[y0:y1, x0:x1]
    depth = frame.depth[y0:y1, x0:x1]
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(patch).all(axis=2)
    if np.count_nonzero(valid) < 9:
        raise ValueError("Insufficient valid depth in selected patch")
    if seed is None:
        points = patch[connected_surface(patch, valid)]
    else:
        if (len(seed) != 2 or not np.isfinite(seed).all()
                or not left <= seed[0] < right or not top <= seed[1] < bottom):
            raise ValueError('Foreground seed must be an image point inside the selected box')
        pixel = (min(width - 1, int(seed[0] * width / 1000)),
                 min(height - 1, int(seed[1] * height / 1000)))
        foreground = segment_foreground(frame, (x0, y0, x1, y1), pixel)
        valid &= foreground[y0:y1, x0:x1]
        points = patch[connected_surface(patch, valid, (pixel[0] - x0, pixel[1] - y0))]
    return visible_region(points, frame.sequence)


def measure_mask(frame: CameraFrame, mask: np.ndarray,
                 seed: tuple[float, float] | None = None) -> Region:
    """Measure connected visible depth inside an image-aligned foreground mask."""
    if mask.dtype != np.bool_ or mask.shape != frame.rgb.shape[:2]:
        raise ValueError('Foreground mask must be boolean and match the observed image')
    cloud = point_cloud(frame)
    valid = mask & np.isfinite(cloud).all(axis=2)
    assert frame.depth is not None
    valid &= np.isfinite(frame.depth) & (frame.depth > 0)
    if np.count_nonzero(valid) < 9:
        raise ValueError('Foreground has too little measured depth')
    pixel = None
    if seed is not None:
        height, width = mask.shape
        if len(seed) != 2 or not np.isfinite(seed).all() or not all(0 <= v < 1000 for v in seed):
            raise ValueError('Foreground seed must be inside the image')
        pixel = (int(seed[0] * width / 1000), int(seed[1] * height / 1000))
    points = cloud[connected_surface(cloud, valid, pixel)]
    return visible_region(points, frame.sequence)


def segment_foreground(frame: CameraFrame, box: tuple[int, int, int, int],
                       seed: tuple[int, int]) -> np.ndarray:
    """Use image-local GrabCut and depth to isolate a selected visible foreground.

    No pretrained weights or semantic labels are used. The supplied seed must
    lie on the intended part. Background samples come from outside the box.
    """
    assert frame.depth is not None
    left, top, right, bottom = box
    x, y = seed
    if not np.isfinite(frame.depth[y, x]) or frame.depth[y, x] <= 0:
        raise ValueError('The foreground seed needs valid depth')
    height, width = frame.depth.shape
    margin = max(3, int(max(right - left, bottom - top) * .15))
    x0, y0 = max(0, left - margin), max(0, top - margin)
    x1, y1 = min(width, right + margin), min(height, bottom + margin)
    depth = frame.depth[y0:y1, x0:x1]
    mask = np.full(depth.shape, cv2.GC_BGD, dtype=np.uint8)
    mask[top-y0:bottom-y0, left-x0:right-x0] = cv2.GC_PR_FGD
    valid = np.isfinite(depth) & (depth > 0)
    mask[~valid] = cv2.GC_BGD
    # Very distant layers cannot belong to this local visible foreground.
    mask[np.abs(depth - frame.depth[y, x]) > max(.05, .15 * frame.depth[y, x])] = cv2.GC_BGD
    mask[y-y0, x-x0] = cv2.GC_FGD
    if np.count_nonzero(mask == cv2.GC_BGD) < 5:
        raise ValueError('Foreground extraction needs visible background outside the selection')
    background_model, foreground_model = np.zeros((1, 65)), np.zeros((1, 65))
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(np.ascontiguousarray(frame.rgb[y0:y1, x0:x1]), mask, (0, 0, 0, 0),
                    background_model, foreground_model, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error as exc:
        raise ValueError('Foreground could not be separated; choose another seed or view') from exc
    selected = np.zeros((height, width), dtype=bool)
    selected[y0:y1, x0:x1] = (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)
    return selected


def annotate_objects(frame: CameraFrame, objects: tuple[Object, ...]) -> Image.Image:
    image = Image.fromarray(frame.rgb)
    draw = ImageDraw.Draw(image)
    width, height = image.size
    for obj in objects:
        if obj.bbox is None:
            continue
        x0, y0, x1, y1 = obj.bbox
        pixels = (x0 * width / 1000, y0 * height / 1000,
                  x1 * width / 1000, y1 * height / 1000)
        draw.rectangle(pixels, outline=(255, 170, 0), width=1)
        draw.text((pixels[0] + 2, pixels[1] + 1), obj.id,
                  fill=(255, 255, 0), stroke_width=1, stroke_fill=(0, 0, 0))
    return image


def _support_planes(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Separate broad z-up supports from objects resting on them."""
    labels = np.zeros(valid.shape, dtype=np.int32)
    heights = points[..., 2][valid]
    if len(heights) < 40:
        return labels
    # Dominant height bands avoid a model download and nondeterministic RANSAC.
    bins = np.floor(heights / .008).astype(np.int64)
    values, counts = np.unique(bins, return_counts=True)
    minimum = max(30, int(len(heights) * .03))
    selected_heights: list[float] = []
    for bucket in values[np.argsort(-counts)[:6]]:
        height = float(np.median(heights[bins == bucket]))
        # Nearby histogram peaks are usually small items on a support, not a
        # second support plane. Slicing at every peak would split bowls/rims.
        if any(abs(height - previous) < .05 for previous in selected_heights):
            continue
        mask = valid & (labels == 0) & (np.abs(points[..., 2] - height) <= .006)
        if np.count_nonzero(mask) < minimum:
            continue
        surface = points[mask]
        span = np.quantile(surface[:, :2], .95, axis=0) - np.quantile(surface[:, :2], .05, axis=0)
        # Small object tops must stay attached to their visible object surface.
        if min(span) < .12 or float(np.prod(span)) < .025:
            continue
        labels[mask] = int(labels.max()) + 1
        selected_heights.append(height)
    return labels


def detect_objects(frame: CameraFrame) -> list[Object]:
    if frame.depth is None:
        return []
    # A bounded image grid keeps graph construction inexpensive on the CPU.
    step = max(1, int(np.ceil(max(frame.rgb.shape[:2]) / 192)))
    points = point_cloud(frame)[::step, ::step]
    depth = frame.depth[::step, ::step]
    color = frame.rgb[::step, ::step].astype(float) / 255.
    valid = np.isfinite(depth) & (depth > 0) & np.isfinite(points).all(axis=2)
    if np.count_nonzero(valid) < 12:
        return []
    planes = _support_planes(points, valid)
    indices = np.arange(valid.size).reshape(valid.shape)
    rows, cols = [], []
    for first, second in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])):
        distance = np.linalg.norm(points[first] - points[second], axis=2)
        neighbors = valid[first] & valid[second]
        samples = distance[neighbors]
        # Allow perspective pixel spacing, but keep depth discontinuities apart.
        spacing = float(np.median(samples)) if len(samples) else .003
        close = distance <= max(.012, 3. * spacing)
        same_plane = planes[first] == planes[second]
        similar = np.linalg.norm(color[first] - color[second], axis=2) < .45
        connected = neighbors & close & same_plane & (similar | (planes[first] > 0))
        rows.append(indices[first][connected])
        cols.append(indices[second][connected])
    graph = coo_matrix((np.ones(sum(len(row) for row in rows)),
                        (np.concatenate(rows), np.concatenate(cols))),
                       shape=(valid.size, valid.size)).tocsr()
    _, components = connected_components(graph, directed=False)
    components = components.reshape(valid.shape)
    labels, counts = np.unique(components[valid], return_counts=True)
    minimum = max(12, int(np.count_nonzero(valid) * .0008))
    detections = []
    height, width = frame.rgb.shape[:2]
    for label, count in zip(labels, counts):
        if count < minimum:
            continue
        mask = valid & (components == label)
        cloud = points[mask]
        lower, upper = np.quantile(cloud, [.02, .98], axis=0)
        extent = np.maximum(upper - lower, .003)
        if np.count_nonzero(extent >= .008) < 2:
            continue
        center = (lower + upper) / 2
        yy, xx = np.nonzero(mask)
        bbox = (float(xx.min() * step / width * 1000),
                float(yy.min() * step / height * 1000),
                float(min(width, (xx.max() + 1) * step) / width * 1000),
                float(min(height, (yy.max() + 1) * step) / height * 1000))
        region = Region(frame.sequence,
                        Pose(tuple(center), (0., 0., 0., 1.)), tuple(extent))
        detections.append(Object(measurement=region, bbox=bbox))
    return detections

def foreground_cloud(frame: CameraFrame, bbox: tuple[float, float, float, float],
                     seed: tuple[float, float] | None = None, *,
                     mask: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return connected observed target points and remaining visible scene points.

    Uses the same box/seed RGB-D selection as estimate_region. This preserves
    foreground geometry for proposal models without using simulator object IDs.
    """
    if (len(bbox) != 4 or not np.isfinite(bbox).all()
            or not 0 <= bbox[0] < bbox[2] <= 1000
            or not 0 <= bbox[1] < bbox[3] <= 1000):
        raise ValueError('Box must be ordered xyxy coordinates inside 0..1000')
    if seed is not None and (len(seed) != 2 or not np.isfinite(seed).all()
            or not bbox[0] <= seed[0] < bbox[2] or not bbox[1] <= seed[1] < bbox[3]):
        raise ValueError('Foreground seed must lie inside the box')
    if frame.depth is None:
        raise ValueError('Grasp proposals require calibrated depth')
    cloud = point_cloud(frame)
    height, width = cloud.shape[:2]
    left, top, right, bottom = bbox
    x0, x1 = int(left * width / 1000), int(np.ceil(right * width / 1000))
    y0, y1 = int(top * height / 1000), int(np.ceil(bottom * height / 1000))
    valid = np.isfinite(cloud).all(axis=2) & np.isfinite(frame.depth) & (frame.depth > 0)
    supplied_mask = mask
    if supplied_mask is not None and (supplied_mask.dtype != np.bool_ or supplied_mask.shape != valid.shape):
        raise ValueError('Foreground mask must be boolean and match this image')
    selected_mask = np.zeros(valid.shape, dtype=bool)
    selected_mask[y0:y1, x0:x1] = valid[y0:y1, x0:x1]
    if supplied_mask is not None:
        selected_mask &= supplied_mask
    pixel = None
    if seed is not None:
        pixel = (min(width - 1, int(seed[0] * width / 1000)),
                 min(height - 1, int(seed[1] * height / 1000)))
        if supplied_mask is None:
            selected_mask &= segment_foreground(frame, (x0, y0, x1, y1), pixel)
    if np.count_nonzero(selected_mask) < 9:
        raise ValueError("Insufficient valid foreground depth")
    selected = connected_surface(cloud, selected_mask, pixel)
    return cloud[selected], cloud[valid & ~selected]


def cloud_in_box(frame: CameraFrame, points: np.ndarray,
                 bbox: tuple[float, float, float, float]) -> np.ndarray:
    """Select contact points from the observed object cloud, without new inference."""
    if (len(bbox) != 4 or not np.isfinite(bbox).all()
            or not 0 <= bbox[0] < bbox[2] <= 1000 or not 0 <= bbox[1] < bbox[3] <= 1000):
        raise ValueError('Contact box must be xyxy inside 0..1000')
    local = (points - frame.world_from_camera[:3, 3]) @ frame.world_from_camera[:3, :3]
    projected = local @ frame.intrinsics.T
    pixels = projected[:, :2] / projected[:, 2:3]
    height, width = frame.rgb.shape[:2]
    xy = pixels * [1000 / width, 1000 / height]
    left, top, right, bottom = bbox
    selected = ((local[:, 2] > 0) & (xy[:, 0] >= left) & (xy[:, 0] < right)
                & (xy[:, 1] >= top) & (xy[:, 1] < bottom))
    return points[selected]
