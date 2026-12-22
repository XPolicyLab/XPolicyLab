"""Measured-mask checks and conservative geometry admission, independent of tasks."""
from __future__ import annotations

import base64
import colorsys
import hashlib
from io import BytesIO
import re
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

def decode(view):
    return np.asarray(Image.open(BytesIO(base64.b64decode(view['png']))).convert('1'), bool)

def overlap(a, b):
    return float(np.count_nonzero(a & b) / max(np.count_nonzero(a | b), 1))

def material_mask(mask, robot, *, outline=None, point=None):
    """Reject robot/background dominated proposals before assigning any UID."""
    mask = np.asarray(mask, bool)
    if (point is not None and robot[tuple(point)]) or np.count_nonzero(mask & robot) > .5 * mask.sum():
        return None
    clean = mask & ~robot
    if not clean.any():
        return None
    if outline is not None:
        outline = np.asarray(outline, bool) & ~robot
        # A large central opening can pass area and IoU checks without touching the outlined edge.
        border = outline & ~binary_erosion(outline, iterations=2)
        if np.count_nonzero(border & binary_dilation(clean, iterations=2)) < .15 * border.sum():
            return None
        if overlap(clean, outline) < .35 or clean.sum() > 3 * max(outline.sum(), 1):
            return None
    return clean

def aperture_leak(mask, material):
    """A measured hole is negative evidence for a replacement solid in that view."""
    from scipy.ndimage import find_objects
    # Normalize PIL mode-1 buffers before treating foreground as the integer label 1.
    boxes = find_objects(np.not_equal(material, 0), max_label=1)
    if not boxes or boxes[0] is None:
        return False
    region = boxes[0]
    patch = material[region]
    gap = binary_fill_holes(patch) & ~patch
    size, selected = gap.sum(), (gap & mask[region]).sum()
    return size >= 12 and selected >= .65*size and selected > .2*mask.sum()

def object_kind(label):
    if label.lstrip().casefold().startswith('[robot]'):
        return 'robot'
    # Positional prose often mentions another object or the gripper. Only use
    # the subject of the description, never nouns in those qualifiers.
    subject = re.split(r'\b(?:in|inside|into|from|on|at|near|under|above|below|behind|beside|between|with|covering|directly|held|grasped|gripped|carried|by|of)\b',
                       label.casefold(), maxsplit=1)[0]
    groups = (
        ('vessel', {'cup', 'mug', 'bowl', 'goblet', 'glass', 'vase'}),
        ('block', {'cube', 'block', 'cuboid'}),
        ('bottle', {'bottle', 'jar'}), ('ball', {'ball', 'sphere'}))
    for word in re.findall(r'[a-z]+', subject):
        for kind, aliases in groups:
            if word in aliases:
                return kind
    return None

def chroma(rgb):
    return rgb / np.maximum(rgb.sum(axis=-1, keepdims=True), 30)

def hollow(mask, frame, name):
    """Look for an enclosed gap, including background filled in by segmentation."""
    from .recovery import pixels
    y, x = np.nonzero(mask)
    crop = np.s_[max(0,y.min()-3):y.max()+4, max(0,x.min()-3):x.max()+4]
    mask = mask[crop]
    def gap(m):
        return (binary_fill_holes(m) & ~m).sum() >= max(12, .1 * mask.sum())
    if gap(mask):
        return True
    rgb = pixels(frame, name)
    rim = binary_dilation(mask, iterations=3) & ~mask
    if rgb is None or not rim.any():
        return False
    colors = chroma(rgb[crop])
    return gap(mask & (np.linalg.norm(colors - np.median(colors[rim], axis=0), axis=2) > .055))

def appearance(frame, views):
    from .recovery import pixels
    colors = []
    for name, view in views.items():
        if (rgb := pixels(frame, name)) is not None:
            sample = rgb[decode(view) if isinstance(view, dict) else view]
            if len(sample):
                colors.append(np.median(chroma(sample), axis=0))
    return np.median(colors, axis=0).round(4).tolist() if colors else None

def compatible(a, b):
    ak, bk = object_kind(a.get('label', '')), object_kind(b.get('label', ''))
    if ak and bk and ak != bk:
        return False
    x, y = a.get('appearance'), b.get('appearance')
    return x is None or y is None or np.linalg.norm(np.subtract(x, y)) <= .22

def _scene_illuminant_chroma(frame, exclude_masks=None) -> np.ndarray | None:
    """Estimate the scene white point from independent non-candidate RGB samples across views."""
    from .recovery import pixels
    rgb_map = (frame or {}).get('rgb') or {}
    exclude = exclude_masks if isinstance(exclude_masks, dict) else {}
    # When candidate masks are provided, only sample cameras where the candidate is masked out.
    cam_names = [n for n in rgb_map if exclude.get(n) is not None] if exclude else list(rgb_map)
    samples = []
    bg_total = 0
    for name in cam_names:
        try:
            rgb = pixels(frame, name)
        except OSError:
            continue
        if rgb is None:
            continue
        stride = min(8, max(1, min(rgb.shape[0], rgb.shape[1]) // 30))
        sub = rgb[::stride, ::stride]
        cand = exclude.get(name)
        if cand is not None:
            try:
                mask = decode(cand) if isinstance(cand, dict) else np.asarray(cand, bool)
                if mask.shape == rgb.shape[:2]:
                    sub_mask = mask[::stride, ::stride]
                    dilated = binary_dilation(sub_mask, iterations=1)
                    keep_bg = ~dilated if (~dilated).sum() >= 4 else ~sub_mask
                    sample = sub[keep_bg].reshape(-1, 3)
                else:
                    continue
            except Exception:
                continue
        else:
            sample = sub.reshape(-1, 3)
        if not len(sample):
            continue
        bg_total += len(sample)
        # Keep non-black pixels and neutral white, excluding single-channel saturated clips.
        not_black = sample.sum(axis=1) >= 30
        not_chroma_clipped = ~((sample.max(axis=1) >= 255) & (sample.min(axis=1) < 235))
        usable = not_black & not_chroma_clipped
        if usable.any():
            samples.append(chroma(sample[usable]))
    if not samples:
        return None
    merged = np.concatenate(samples)
    if len(merged) < max(4, int(0.40 * bg_total)):
        return None
    return np.clip(np.median(merged, axis=0), .08, .85)

def _color_conflicts(rgb_chroma, label: str) -> bool:
    hue, saturation, _ = colorsys.rgb_to_hsv(*rgb_chroma)
    if saturation < .3:
        return False
    label = label.casefold()
    words = re.findall(r'[a-z]+', label)[:3]
    hues = {'red': 0., 'orange': .083, 'yellow': .167, 'green': .333,
            'cyan': .5, 'blue': .667, 'purple': .8, 'pink': .90, 'magenta': .85}
    # Keep standalone pink/magenta descriptions permissive for legacy scenes
    # whose illumination does not support a reliable pink-vs-green decision.
    # They remain available to the compound-color check below.
    first = next((w for w in ('red', 'orange', 'yellow', 'green', 'cyan', 'blue', 'purple')
                  if w in words), None)
    dist = lambda w: min(abs(hue - hues[w]), 1 - abs(hue - hues[w]))
    if first is None or dist(first) <= .13 or (first == 'blue' and .52 <= hue < .667):
        return False
    hues.update(gold=.12, golden=.12)
    subject = re.split(r'\b(?:in|on|at|near|under|above|below|behind|beside|between|with|covering|directly)\b', label, 1)[0]
    for a, b in re.findall(r'\b([a-z]+)(?:[- ]+and[- ]+|[-/&])([a-z]+)\b', subject):
        if first in (a, b) and a != b and a in hues and b in hues:
            return bool(min(dist(a), dist(b)) > .08)
    return True

def label_color_conflict(row, frame=None, *, masks=None) -> bool:
    """Veto only mismatches that persist after correcting for the scene tint."""
    color = row.get('appearance')
    label = row.get('label', '')
    if color is None or not _color_conflicts(color, label):
        return False
    exclude = masks if masks is not None else row.get('views')
    cache = frame.get('_sam_color_cache') if isinstance(frame, dict) else None
    cache_key = None
    if isinstance(cache, dict) and isinstance(exclude, dict):
        sig = []
        cacheable = True
        for k in sorted(exclude.keys()):
            v = exclude[k]
            if isinstance(v, dict):
                png_val = v.get('png')
                if isinstance(png_val, str):
                    raw_png = png_val.encode('utf-8', 'replace')
                    sig.append((k, 'png', hashlib.blake2b(raw_png, digest_size=8).digest()))
                elif isinstance(png_val, (bytes, bytearray, memoryview)):
                    raw_png = bytes(png_val)
                    sig.append((k, 'png', hashlib.blake2b(raw_png, digest_size=8).digest()))
                else:
                    cacheable = False
                    break
            elif v is None:
                sig.append((k, 'none'))
            else:
                arr = np.ascontiguousarray(np.asarray(v, bool))
                sig.append((k, 'arr', arr.shape, hashlib.blake2b(arr.tobytes(), digest_size=8).digest()))
        if cacheable:
            cache_key = ('illuminant', tuple(sig))
    if cache_key is not None and cache_key in cache:
        illuminant = cache[cache_key]
    else:
        illuminant = _scene_illuminant_chroma(frame, exclude_masks=exclude)
        if cache_key is not None:
            cache[cache_key] = illuminant
    if illuminant is None or np.ptp(illuminant) == 0:
        return True
    wb = np.asarray(color, float) / illuminant
    total = wb.sum()
    if not np.isfinite(total) or total <= 0:
        return True
    return _color_conflicts(wb / total, label)

def half_extents(row):
    return abs(Rotation.from_quat(row['quaternion_wxyz'], scalar_first=True).as_matrix()) @ row['size_m'] / 2

def world_vertices(row):
    from .fit import vertices
    return Rotation.from_quat(row['quaternion_wxyz'], scalar_first=True).apply(
        vertices(row['family']) * row['size_m']) + row['xyz_m']

def silhouette(row, camera):
    from .projection import draw, parts
    rotation = Rotation.from_quat(row['quaternion_wxyz'], scalar_first=True)
    depth = np.full(camera['image_size'], np.inf, np.float32)
    for vertices, faces in parts(row['family']):
        draw(depth, (rotation.apply(vertices * row['size_m']) + row['xyz_m'], faces), camera)
    return np.isfinite(depth)

def independent(cameras, names):
    origins = [np.asarray(c['T_world_from_optical'])[:3,3] for n,c in cameras.items()
               if n in names and c.get('intrinsic_K') is not None and c.get('T_world_from_optical') is not None]
    return any(np.linalg.norm(a-b) > .02 for i,a in enumerate(origins) for b in origins[:i])

def plane(arms):
    roots = [a['T_world_from_root'][2][3] for a in arms.values() if a.get('T_world_from_root') is not None]
    return float(np.median(roots)) if roots else None

def table_plane(frame, host=None):
    z = frame.get('table_support_z_m')
    if z is None or not np.isfinite(z):
        z = getattr(host, 'table_support_z_m', None)
    return float(z) if z is not None and np.isfinite(z) else plane(frame.get('public', {}).get('arms', {}))

def floor_z(frame, row=None):
    z = table_plane(frame)
    return -np.inf if z is None else z

def center_floor(z):
    """Allow calibrated local origins below the workspace safety floor."""
    return max(z-.10, min(.30, z)) if np.isfinite(z) else .30

def below_floor(frame, row, world=None):
    z = floor_z(frame)
    return z > -np.inf and (row['xyz_m'][2] < center_floor(z) or (world_vertices(row) if world is None else world)[:,2].min() < z-.12)

def geometry_errors(row, frame, *, residual_limit=6., occluders=None):
    errors = ['incompatible_clipped_views'] if row.get('incompatible_clipped_views') else []
    values = np.r_[row['xyz_m'], row['size_m'], row['quaternion_wxyz']]
    if not np.isfinite(values).all() or min(row['size_m']) <= 0:
        return ['nonfinite_or_nonpositive_geometry']
    world = world_vertices(row)
    if below_floor(frame, row, world):
        errors.append('below_scene_floor')
    rms = row.get('pose_rms_px', row.get('rms_px'))
    overlaps = []
    for name, view in row.get('views', {}).items():
        cam = frame.get('public', {}).get('cameras', {}).get(name)
        if not cam or cam.get('T_world_from_optical') is None:
            continue
        t = np.asarray(cam['T_world_from_optical'])
        if np.min(((world - t[:3, 3]) @ t[:3, :3])[:, 2]) <= .001:
            errors.append('behind_camera:' + name)
            continue
        predicted = silhouette(row, cam)
        if occluders is not None and name in occluders:
            predicted = predicted & ~occluders[name]
        ov = overlap(predicted, decode(view))
        overlaps.append(ov)
        if ov < .35:
            errors.append('silhouette_mismatch:' + name)
    limit = max(residual_limit, 10.) if overlaps and min(overlaps) >= .45 and not errors else residual_limit
    if rms is None or not np.isfinite(rms) or rms > limit:
        errors.insert(0, 'silhouette_residual')
    support = row.get('support_z_m')
    if support is None:
        support = table_plane(frame)
    moving = row.get('attachment', {}).get('state') in ('candidate', 'confirmed', 'suspect', 'released')
    width, depth, height = row['size_m']
    tolerance = min(.02, .25*height) if row.get('thickness_uncertain') and height < .18*min(width, depth) else .02
    if support is not None and not row.get('held_by') and not moving and world[:, 2].min() < support - tolerance:
        errors.append('below_support_prior')
    return errors

def annotate(row, frame, *, color=None, held_by=None, color_verified=False):
    row = dict(row)
    row['appearance'] = color if color is not None else appearance(frame, row.get('views', {}))
    errors = geometry_errors(dict(row, held_by=held_by) if held_by else row, frame)
    if color_verified:
        row['color_verified_by_sam'] = True
    elif label_color_conflict(row, frame):
        errors.append('label_color_conflicts_with_pixels')
    if object_kind(row.get('label', '')) == 'robot':
        errors.append('robot_is_not_an_object_asset')
    row['admission'] = dict(state='rejected' if errors else 'candidate', reasons=errors)
    row['pose_valid'] = not errors
    return row

def height_collapse(previous, row):
    height, prior = row['size_m'][2], previous['size_m'][2]
    shrinking = max(row['size_m'][:2]) >= .12 and prior - height > .001
    unresolved = not row.get('thickness_observed') and (shrinking or previous.get('thickness_uncertain', False))
    return 2*height <= prior or height < .012 and (prior >= .012 or unresolved)

def uncertain_shape(row):
    return row.get('thickness_uncertain') or row.get('edge_censored')

def unverified_pose(row):
    """Exclude stale hypotheses from spatial planning even if geometry is retained."""
    return (row.get('pose_valid') is False or row.get('tracking') in ('lost', 'uncertain', 'occluded', 'historical')
            or row.get('quality') == 'release_unverified' or row.get('identity_state') == 'unresolved'
            or row.get('released_unseen') or row.get('unsupported_midair')
            or row.get('pose_source') in ('release_prediction', 'slip_loss', 'attachment_hypothesis')
            or not row.get('held_by') and 'visible_cameras' in row and not row['visible_cameras'])

def usable(row, *, advisory=False):
    """Model support is not a certificate of contact or cavity geometry."""
    advisory = (advisory and row.get('pose_valid') is True
                and (row.get('quality') in ('coarse', 'weak')
                     or (row.get('quality') == 'conditional' and not row.get('edge_censored')
                         and (row.get('asset') or {}).get('status') == 'provisional')))
    return (not row.get('merged_into') and row.get('admission', {}).get('state') != 'rejected'
            and row.get('pose_valid', True)
            and row.get('tracking') not in ('lost', 'uncertain', 'occluded', 'historical')
            and bool(row.get('visible_cameras'))
            and (advisory or (row.get('quality') in ('conditional', 'fit') and not uncertain_shape(row)))
            and (not row.get('asset') or row['asset'].get('status') == 'supported'
                 or (advisory and row['asset'].get('status') == 'provisional')))

def geometry_status(row):
    reasons = list(row.get('admission', {}).get('reasons', []))
    if row.get('depth_uncertain') and len(row.get('views', {})) == 1:
        reasons.append('single_view_depth_uncertain')
    if row.get('thickness_uncertain'): reasons.append('thickness_unconstrained')
    if row.get('edge_censored'): reasons.append('edge_censored')
    if row.get('merged_into'):reasons.append('merged_identity_alias')
    if row.get('asset', {}).get('status', 'supported') != 'supported':
        reasons.append('geometry_not_supported')
    if not row.get('pose_valid', True):
        reasons.extend(row.get('pose_rejection', ['pose_unverified']))
    if row.get('quality') not in ('conditional', 'fit'):
        reasons.append('pose_not_supported')
    if not row.get('visible_cameras') or row.get('tracking') in ('lost', 'uncertain', 'historical'):
        reasons.append('no_current_confirmed_pose')
    return dict(valid=usable(row), reasons=list(dict.fromkeys(reasons)),
                scope='estimated_exterior', contact_ready=False,
                unobserved_features=['cavity', 'wall_thickness', 'contact_material'])
