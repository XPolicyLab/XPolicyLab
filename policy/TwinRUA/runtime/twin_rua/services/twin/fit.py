"""Calibrated silhouette fitting, with uncertainty attached to every estimate."""
import json
import math
from pathlib import Path

# Frozen, unit-scale convex components from templates/v1.
TEMPLATES = json.loads(Path(__file__).with_name("library.json").read_text())

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .landmark import landmark
from .grasp import rounded
from .validation import center_floor, floor_z, overlap

def vertices(family):
    if family == 'tapered':
        base = vertices('axial')
        base = base[base[:, 2] < 0]
        return np.vstack((base, base * [1, 1, 0], base * [1/3, 1/3, -1]))
    if family == "frustum":
        rings = vertices("axial").copy()
        rings[rings[:, 2] < 0, :2] *= .66
        return rings
    return np.concatenate(TEMPLATES["axial" if family == "cylinder" else family]["parts"])

def mask_for(poly, camera, data, segment):
    h,w = camera['image_size']
    pts = np.asarray(poly,float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts)<3 or not np.isfinite(pts).all():
        raise ValueError('invalid RGB outline')
    pts = np.clip(pts, [0,0],[w-1,h-1])
    image = Image.new('L',(w,h))
    ImageDraw.Draw(image).polygon(list(map(tuple,pts)),fill=255)
    mask = np.array(image)>0
    source = 'maintainer'
    if segment:
        ys,xs = np.nonzero(mask)
        idx = ((ys-np.median(ys))**2+(xs-np.median(xs))**2).argmin()
        try:
            from .reconstruct import segment as probe
            other, _ = probe(segment,data,point=[int(ys[idx]),int(xs[idx])])
            if other is not None and overlap(mask, other) > .5:
                mask,source = other,'sam3_point'
        except Exception:
            source = 'maintainer_sam_unavailable'
    from .reconstruct import evidence
    return evidence(mask, source)

DIRECTIONS = np.array([(np.cos(a), np.sin(a)) for a in np.arange(16) * np.pi / 8])

def contour(points, shape, blocked=None):
    x, y = points.T
    h, w = shape
    edge = (x <= 2) | (y <= 2) | (x >= w-3) | (y >= h-3)
    dots = points @ DIRECTIONS.T
    bounds = dots.max(axis=0)
    hidden = edge if blocked is None else edge | blocked[y, x]
    return bounds, (dots[hidden] >= bounds-2).any(axis=0), bool(edge.any())

def residual_edges(world, k, t, bounds, censored):
    grid = ((world-t[:3,3]) @ t[:3,:3]) @ k.T
    difference = (grid[:,:2] / np.maximum(grid[:,2:], 1e-4) @ DIRECTIONS.T).max(axis=0) - bounds
    return np.where(censored, np.minimum(difference, 0), difference)

def triangulate(cameras, points, *, diagnostics=False):
    vision = {n:dict(intrinsic_matrix=c['intrinsic_K'], extrinsic_matrix=np.asarray(c['T_world_from_optical'])@np.diag([1,-1,-1,1]))
              for n,c in cameras.items() if n in points and c.get('T_world_from_optical') is not None}
    try:
        return landmark(dict(vision=vision,observation_id=None,step=0), points, diagnostics=diagnostics)
    except (KeyError,ValueError,TypeError,np.linalg.LinAlgError):
        return {}

def inconsistent(point, floor):
    return (point.get('status') != 'estimated' or max(point['per_view_error_px'].values()) > 3
            or point['xyz'][2] < floor-.10)

def upright_fit(size, rms, axial, error, single_box):
    """Allow modest ambiguity only when depth could have absorbed the entire vertical axis."""
    w, d, h = size
    aspect = axial[2]/axial[0]
    swapped = (single_box and aspect >= 3 and error <= 4 and max(w,d) >= 3*min(w,d)
               and max(w,d) >= 2*h and axial[2] >= 2*h)
    return aspect > 1.4 and error <= rms + (1.5 if swapped else .5)

def measure(spec, frame, sam, measured=None):
    cameras = frame['public']['cameras']
    family = spec.get('family','box')
    if family not in TEMPLATES and family not in ('frustum','cylinder','tapered'):
        family = 'box'
    clipped = 0
    views, observations, centers = {}, [], {}
    curved = False
    for name,poly in (spec.get('views') or {}).items():
        try:
            cam = cameras[name]
            view, pts = measured[name] if measured is not None else mask_for(poly,cam,frame['rgb'][name],sam)
        except (ValueError,TypeError,IndexError,KeyError):
            continue
        views[name] = view
        if cam['intrinsic_K'] is None or cam['T_world_from_optical'] is None:
            continue
        K,T = np.asarray(cam['intrinsic_K']), np.asarray(cam['T_world_from_optical'])
        # A retained box can still have a round measured outline. Keep this independent of mesh selection.
        if family == 'box' and not curved and len(pts) >= 100:
            # Normalize aspect ratio without changing pixel area. An oblique
            # circular section and a tall oval need not look circular in RGB.
            axes, basis = np.linalg.eigh(np.cov(pts.T))
            if axes[0] > 0:
                normalized = (pts @ basis) * (axes.prod() ** .25 / np.sqrt(axes))
                curved = rounded(pts, pixels=True) or rounded(normalized, pixels=True)
        bounds, censored, edge = contour(pts, cam["image_size"])
        clipped += edge
        centers[name] = pts.mean(axis=0)
        observations.append((K,T,bounds,censored))
    row = dict(label=str(spec.get('label',''))[:96], family=family, views=views, quality='coarse')
    if clipped and len(observations) - clipped < 2:
        row["edge_censored"] = True
    if spec.get('family') in ('sphere', 'capsule'):
        row['primitive'] = spec['family']
    if curved:
        row['rounded_silhouette'] = True
    if not observations:
        return row
    K,T = observations[0][:2]
    uv = next(iter(centers.values()))
    ray = T[:3,:3] @ np.linalg.solve(K,[*uv,1.])
    size = np.asarray(spec.get('size_guess_m'),float)
    valid_size = size.shape==(3,) and np.isfinite(size).all() and size.min()>0
    support = spec.get('support_z_m')
    has_plane = isinstance(support,(float,int)) and np.isfinite(support)
    floor = floor_z(frame)
    center_min = center_floor(floor)
    anchor = triangulate(cameras, {n:p for n,p in (spec.get('marks') or {}).items() if n in centers})
    stereo = anchor.get('status') == 'estimated'
    free = spec.get('free_depth', False)
    seed_point = anchor if stereo else triangulate(cameras, centers) if free or clipped >= 2 else {}
    if clipped == len(observations) >= 2 and inconsistent(seed_point, floor):
        return dict(row, incompatible_clipped_views=True)
    if free or stereo:
        # Mask centroids seed depth only. They are not corresponding landmarks.
        if seed_point.get('status') != 'estimated':
            return row
        dz = np.dot(np.subtract(seed_point['xyz'], T[:3,3]), T[:3,2])
    elif has_plane and abs(ray[2])>1e-6:
        dz = (support + (.5*size[2] if valid_size else 0) - T[2,3])/ray[2]
    elif valid_size:
        box = next(iter(views.values()))['box']
        dz = max(K[0,0],K[1,1])*max(size)/max(box[2]-box[0],box[3]-box[1],1)
    else:
        return row
    if not np.isfinite(dz) or dz<=0:
        return row
    center = T[:3,3]+ray*dz
    if not valid_size:
        box = next(iter(views.values()))['box']
        sizes = np.maximum(1,np.subtract(box[2:],box[:2]))*dz/np.diag(K)[:2]
        size = np.array([sizes[0],sizes[0],sizes[1]])
    mesh = vertices(family)
    min_z = mesh[:,2].min()
    yaw = np.radians(float(spec.get('yaw_deg') or 0))
    # A grazing view can hide the base while contributing a full set of silhouette edges.
    grazing = any(abs(t[2,2]) < .4 for _, t, _, _ in observations)
    def residual(p, weight=3, shape=mesh):
        rotation = Rotation.from_euler('z',p[6]).as_matrix()
        world = (shape*np.exp(p[3:6]))@rotation.T+p[:3]
        errors = [d for obs in observations for d in residual_edges(world, *obs)]
        if has_plane and not free:
            plane_weight = math.sqrt(len(errors)) if grazing else 2.
            errors.append((world[:,2].min()-support)*K[1,1]/dz * plane_weight)
        if stereo:
            errors.append((p[:3]-center)@T[:3,2]*K[0,0]/dz*.4)
        errors.extend((p[3:6]-np.log(size))*weight)
        return errors
    seed = np.r_[center,np.log(np.clip(size,.0005,3)),yaw]
    def solve(min_height=.0005, tied=False, weight=3, flat=False, shape=mesh):
        lower = [-np.inf, -np.inf, center_min] + [np.log(.0005)]*2 + [np.log(min_height), -np.inf]
        upper = [np.inf]*3 + [np.log(3.)]*3 + [np.inf]
        def expand(p):
            p = p[[0,1,2,3,3,4,5]] if tied else p.copy()
            if flat:
                p[5] = p[3] + np.log(.08)  # A shallow rim hides the entire tapered base.
            p[2] = max(p[2], floor-.12 - min_z*np.exp(p[5]))
            return p
        indices = [0,1,2,3,5,6] if tied else slice(None)
        bounds = np.array([lower, upper])[:, indices]
        p = least_squares(lambda x: residual(expand(x), weight, shape), np.maximum(seed[indices], bounds[0]),
                          bounds=bounds, loss='soft_l1', max_nfev=70).x
        p = expand(p)
        return p, float(np.sqrt(np.mean(np.square(residual(p, shape=shape)[:16*len(observations)]))))
    p, rms = solve(tied=family in ('axial', 'tapered'))
    # A tied footprint disambiguates an upright axis or a flat square seen obliquely.
    mono = len(observations) == 1
    if has_plane and not free and (family == 'cylinder' or mono and family in ('frustum', 'box', 'hole')):
        axial, error = solve(tied=True, weight=.3)
        aspect = np.exp(axial[5] - axial[3])
        single_box = mono and family == 'box' and not clipped
        upright = upright_fit(np.exp(p[3:6]), rms, np.exp(axial[3:6]), error, single_box)
        if upright or (mono and aspect < .18 and error <= rms + .1 and axial[5] < p[5]):
            best = min(rms, error)
            p, rms = axial, error
            # A narrower top biases a uniform prism. Require the taper to beat both alternatives.
            if single_box and aspect >= 3 and best > .5:
                taper, cost = solve(tied=True, weight=.3, shape=vertices('tapered'))
                if cost + .5 < best and np.exp(taper[5] - taper[3]) > 2:
                    p, rms, row['family'] = taper, cost, 'tapered'
        elif family == 'box' and not curved and not clipped and .1 < rms < 1:
            flat, error = solve(weight=.05)  # A rectangular footprint can be obscured by the apparent-width prior.
            if error < min(.25, rms - .1) and np.exp(flat[5] - min(flat[3:5])) < .18 and flat[5] < p[5]:
                p, rms = flat, error
    # A partial rim can fit a thick taper just as well as a thin supported disk.
    if has_plane and (family in ('frustum','hole') or not mono and family == 'cylinder') and p[5] < p[3]:
        flat, error = solve(tied=True, weight=.05, flat=True)
        if error <= rms+.5 and p[5]-flat[5] >= np.log(2):
            row['thickness_uncertain'] = True
        if not clipped and error <= min(1., rms+.25) and flat[5] < p[5]:
            p, rms = flat, error
    width, depth, height = np.exp(p[3:6])
    span = min(width, depth)
    if height < .4 * span or height < .015:
        thick, error = solve(max(.75 * span, 2*height))
        ambiguous = error <= rms + .5
        compact = max(width, depth) < 2 * span and span < .10
        side = any(abs(t[2,2]) < .4 and not hidden.any() for _,t,_,hidden in observations)
        small = max(width, depth) < .12 or span < .025
        wide = max(width, depth) >= .12 and (mono or max(width, depth) >= 2 * span)
        row['thickness_observed'] = bool(side and not ambiguous)
        row['thickness_uncertain'] = bool(row.get('thickness_uncertain') or ambiguous or
                                          not side and (height < .015 and small or height < .012 and wide))
        if ambiguous and compact and mono and (curved or family == 'ellipsoid'):
            p, rms = thick, error
    quality = ('fit' if stereo and len(observations)>=2 and rms<=3 and max(anchor['per_view_error_px'].values())<=3
               else 'weak' if stereo or rms>6 else 'conditional' if has_plane else 'coarse')
    row.update(xyz_m=p[:3].round(5).tolist(),size_m=np.exp(p[3:6]).round(5).tolist(),
               quaternion_wxyz=Rotation.from_euler('z',p[6]).as_quat(scalar_first=True).round(6).tolist(),
               quality=quality,rms_px=round(rms,2),support_z_m=support if has_plane and not free else None,
               anchor=anchor if stereo and anchor['xyz'][2] >= center_min else None)
    return row
