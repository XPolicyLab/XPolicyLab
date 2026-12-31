"""Clearance from X5 URDF geometry, joint observations and the fixed dual-arm rig."""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.transform import Rotation

SAMPLE_RAD = .025
SELF_SAMPLE_RAD = .008
SELF_FINE_SAMPLE_RAD = .002
SELF_REFINE_MARGIN_M = .012
CLEARANCE_M = .010
SELF_CLEARANCE_M = .002
FINGER_ARM_CLEARANCE_M = .004
FINGER_SAMPLE_M = .002
PASSIVE_OPENING_TOL = .01 + 1e-12


# The three coordinate axes and the face/body diagonals (opposite signs describe the same projection interval).
_DIRECTIONS = np.array([(1, y, z) for y in (-1, 0, 1) for z in (-1, 0, 1)]
                       + [(0, 1, z) for z in (-1, 0, 1)] + [(0, 0, 1)], dtype=float)
_DIRECTIONS /= np.linalg.norm(_DIRECTIONS, axis=1)[:, None]


def _enclosing_corners(vertices):
    """Enclose every mesh vertex in a local octant box; their hull encloses every triangle."""
    xyz = np.asarray(vertices, dtype=np.float64)
    octants = (xyz > (xyz.min(axis=0) + xyz.max(axis=0)) / 2) @ np.array([1, 2, 4])
    corners = np.indices((2, 2, 2)).reshape(3, 8).T.astype(bool)
    return np.concatenate([np.where(corners, (p := xyz[octants == o]).max(axis=0), p.min(axis=0)) for o in np.unique(octants)])


def _valid_tris(v, f_raw):
    try: fa = np.asarray(f_raw)
    except Exception: return None
    if v.ndim != 2 or v.shape[1] != 3 or fa.ndim != 2 or fa.shape[1] != 3 or not len(v) or not len(fa) or not np.isfinite(v).all() or not np.issubdtype(fa.dtype, np.integer): return None
    i, j, k = fa.T
    fa = fa[(i >= 0) & (j >= 0) & (k >= 0) & (i < len(v)) & (j < len(v)) & (k < len(v)) & (i != j) & (j != k) & (k != i)]
    if not len(fa): return None
    f = fa.astype(np.int32, copy=False)
    t = v[f]; f = f[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-12]
    return f if len(f) else None

def _visual_mesh(parts):
    from scipy.spatial import ConvexHull
    vp, raw_parts = [], []
    for p in parts:
        try:
            v = np.asarray(p.get("vertices"), float)
            if v.ndim == 2 and v.shape[1] == 3 and len(v) and np.isfinite(v).all(): vp.append(v); raw_parts.append((v, p.get("triangles")))
        except Exception: continue
    if not vp: return None
    pts = np.concatenate(vp)
    try:
        hull = ConvexHull(pts); uidx = np.unique(hull.simplices)
        remap = np.full(len(pts), -1, dtype=np.int32); remap[uidx] = np.arange(len(uidx), dtype=np.int32)
        hv, hf = pts[uidx], remap[hull.simplices].copy()
        t = hv[hf]; n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]); keep = np.linalg.norm(n, axis=1) > 1e-12
        if keep.any():
            hf, n, eq = hf[keep], n[keep], hull.equations[keep]
            flip = np.einsum("ij,ij->i", n, eq[:, :3]) < 0
            hf[flip] = hf[flip][:, [0, 2, 1]]
            return hv, hf
    except Exception: pass
    vs, fs, off = [], [], 0
    for pv, f_raw in raw_parts:
        pf = _valid_tris(pv, f_raw)
        if pf is not None: vs.append(pv); fs.append(pf + off); off += len(pv)
    return (np.concatenate(vs), np.concatenate(fs)) if vs else None


@dataclass
class _SolidComponent:
    hull: object
    center: np.ndarray
    sample: np.ndarray
    low: np.ndarray
    high: np.ndarray
    tris: np.ndarray | None
    _verts: np.ndarray | None = None
    _faces: np.ndarray | None = None
    _bvh: object | None = None

    @cached_property
    def bvh(self):
        if self._bvh is not None:
            return self._bvh
        import fcl
        mesh = fcl.BVHModel()
        mesh.beginModel(len(self._faces), len(self._verts))
        mesh.addSubModel(self._verts, self._faces)
        mesh.endModel()
        return mesh


def _winding_number(point, tris):
    """Exact Van Oosterom-Strackee solid-angle winding number for a triangle mesh."""
    a = tris[:, 0] - point
    b = tris[:, 1] - point
    c = tris[:, 2] - point
    la = np.linalg.norm(a, axis=1)
    lb = np.linalg.norm(b, axis=1)
    lc = np.linalg.norm(c, axis=1)
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (la * lb * lc
           + np.einsum("ij,ij->i", a, b) * lc
           + np.einsum("ij,ij->i", b, c) * la
           + np.einsum("ij,ij->i", c, a) * lb)
    return float(np.sum(np.arctan2(num, den)) / (2.0 * np.pi))


def _point_in_component(point_world, comp, R, t):
    if comp.tris is None:
        return False
    local = R.T @ (point_world - t)
    if np.any(local < comp.low) or np.any(local > comp.high):
        return False
    return abs(_winding_number(local, comp.tris)) > 0.5


def _pair_contained(tf_l, lc, tf_r, rc):
    Rl, tl = tf_l.getRotation(), tf_l.getTranslation()
    Rr, tr = tf_r.getRotation(), tf_r.getTranslation()
    return (_point_in_component(Rl @ lc.sample + tl, rc, Rr, tr)
            or _point_in_component(Rr @ rc.sample + tr, lc, Rl, tl))


def _any_contained(tf_l, left_comps, tf_r, right_comps):
    if not left_comps or not right_comps:
        return False
    Rl, tl = tf_l.getRotation(), tf_l.getTranslation()
    Rr, tr = tf_r.getRotation(), tf_r.getTranslation()
    l_pts = [Rl @ lc.sample + tl for lc in left_comps]
    r_pts = [Rr @ rc.sample + tr for rc in right_comps]
    for lc, lp in zip(left_comps, l_pts):
        for rc, rp in zip(right_comps, r_pts):
            if _point_in_component(lp, rc, Rr, tr) or _point_in_component(rp, lc, Rl, tl):
                return True
    return False


def _component_hulls(vertices, triangles, link_bvh=None):
    """Build one convex hull + containment metadata per connected solid component of a link mesh."""
    import fcl
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    v = np.asarray(vertices, dtype=np.float64)
    f = _valid_tris(v, triangles)
    if f is None or not len(f):
        hull = _visual_mesh([{"vertices": v}])
        if hull is None:
            return []
        pts, faces = hull
        indices = np.column_stack((np.full(len(faces), 3), faces)).ravel()
        return [_SolidComponent(
            hull=fcl.Convex(pts, len(faces), indices), center=pts.mean(axis=0), sample=pts[0].copy(),
            low=pts.min(axis=0), high=pts.max(axis=0), tris=pts[faces],
            _verts=pts, _faces=faces, _bvh=link_bvh,
        )]
    # Weld coincident vertices so non-indexed STL meshes keep each physical solid intact.
    _, inv = np.unique(np.round(v, 7), axis=0, return_inverse=True)
    fw = inv[f]
    n_unique = int(inv.max()) + 1
    edges_a = np.concatenate([fw[:, 0], fw[:, 1], fw[:, 2]])
    edges_b = np.concatenate([fw[:, 1], fw[:, 2], fw[:, 0]])
    graph = coo_matrix((np.ones(len(edges_a), dtype=bool), (edges_a, edges_b)), shape=(n_unique, n_unique))
    n_comp, comp_ids = connected_components(graph, directed=False)
    v_comp = comp_ids[inv]
    f_comp = comp_ids[fw[:, 0]]
    out = []
    for cid in range(n_comp):
        mask_v = v_comp == cid
        pts_c = v[mask_v]
        if len(pts_c) < 4:
            continue
        hull = _visual_mesh([{"vertices": pts_c}])
        if hull is None:
            continue
        pts, faces = hull
        indices = np.column_stack((np.full(len(faces), 3), faces)).ravel()
        f_c = f[f_comp == cid]
        fw_c = fw[f_comp == cid]
        tris = None
        if len(fw_c) >= 4:
            e = np.sort(np.vstack([fw_c[:, [0, 1]], fw_c[:, [1, 2]], fw_c[:, [2, 0]]]), axis=1)
            _, counts = np.unique(e, axis=0, return_counts=True)
            if float((counts == 2).mean()) >= 0.95:
                tris = v[f_c]
        if n_comp == 1 and link_bvh is not None:
            verts_sub, faces_sub, bvh = None, None, link_bvh
        else:
            uidx = np.unique(f_c)
            remap = np.full(len(v), -1, dtype=np.int32)
            remap[uidx] = np.arange(len(uidx), dtype=np.int32)
            verts_sub, faces_sub, bvh = v[uidx], remap[f_c], None
        out.append(_SolidComponent(
            hull=fcl.Convex(pts, len(faces), indices), center=pts.mean(axis=0), sample=pts_c[0].copy(),
            low=pts_c.min(axis=0), high=pts_c.max(axis=0), tris=tris,
            _verts=verts_sub, _faces=faces_sub, _bvh=bvh,
        ))
    return out


def _component_pair_signed(lc, tf_l, rc, tf_r, req, signed_req):
    import fcl
    d = fcl.distance(fcl.CollisionObject(lc.bvh, tf_l), fcl.CollisionObject(rc.bvh, tf_r), req, fcl.DistanceResult())
    if d > 0 and not _pair_contained(tf_l, lc, tf_r, rc):
        return d
    return min(0., fcl.distance(fcl.CollisionObject(lc.hull, tf_l), fcl.CollisionObject(rc.hull, tf_r),
                                signed_req, fcl.DistanceResult()))


def _signed_distance(left, right, request, left_comps, right_comps):
    import fcl
    distance = fcl.distance(left, right, request, fcl.DistanceResult())
    if distance > 0:
        if not (left_comps and right_comps and _any_contained(left.getTransform(), left_comps, right.getTransform(), right_comps)):
            return distance
    # Triangle contacts (or full solid containment) -> measure separation depth with GJK/EPA.
    if not left_comps or not right_comps:
        return 0.  # A planar surface has no solid penetration depth.
    tf_l, tf_r = left.getTransform(), right.getTransform()
    signed_req = fcl.DistanceRequest(enable_signed_distance=True)
    best = np.inf
    for lc in left_comps:
        a = fcl.CollisionObject(lc.hull, tf_l)
        for rc in right_comps:
            b = fcl.CollisionObject(rc.hull, tf_r)
            d = fcl.distance(a, b, signed_req, fcl.DistanceResult())
            if d < best:
                best = d
    return min(0., best) if np.isfinite(best) else 0.


def _interp_fcl_tf(fa, fb, alpha):
    import fcl
    t = (1. - alpha) * fa[:3, 3] + alpha * fb[:3, 3]
    Ra, Rb = fa[:3, :3], fb[:3, :3]
    if np.allclose(Ra, Rb, atol=1e-12, rtol=0.):
        R = Ra.copy()
    else:
        R = Ra @ Rotation.from_rotvec(alpha * Rotation.from_matrix(Ra.T @ Rb).as_rotvec()).as_matrix()
    return fcl.Transform(R, t)


def _component_seq_passes_through(lc, rc, fi, fj, gaps_c, req, signed_req):
    """Detect crossing a colliding solid component's center plane without strictly separating."""
    if len(gaps_c) < 2 or not np.any(gaps_c < 0):
        return False
    pi = np.einsum("mab,b->ma", fi[:, :3, :3], lc.center) + fi[:, :3, 3]
    pj = np.einsum("mab,b->ma", fj[:, :3, :3], rc.center) + fj[:, :3, 3]
    # Express relative center offset in link i's local frame (T_i^-1 T_j) so shared
    # rigid-body base motion (e.g. joint0 rotation) never creates spurious motion.
    offset = np.einsum("mba,mb->ma", fi[:, :3, :3], pi - pj)
    chord = offset[-1] - offset[0]
    chord_n2 = float(np.dot(chord, chord))
    for m in range(len(gaps_c) - 1):
        if min(gaps_c[m], gaps_c[m + 1]) >= 0:
            continue
        step = offset[m + 1] - offset[m]
        step_n2 = float(np.dot(step, step))
        if step_n2 <= 1e-24:
            continue
        # Require crossing the center plane perpendicular to local relative motion.
        ref = chord if chord_n2 > 1e-24 else step
        if float(np.dot(offset[0], ref)) >= -1e-12 or float(np.dot(offset[-1], ref)) <= 1e-12:
            continue
        sa = float(np.dot(offset[m], step))
        sb = float(np.dot(offset[m + 1], step))
        if not (sa <= 0. <= sb):
            continue
        alpha = float(np.clip(-sa / (sb - sa), 0., 1.))
        tf_im = _interp_fcl_tf(fi[m], fi[m + 1], alpha)
        tf_jm = _interp_fcl_tf(fj[m], fj[m + 1], alpha)
        g_mid = _component_pair_signed(lc, tf_im, rc, tf_jm, req, signed_req)
        if g_mid >= 0:
            continue
        ds = float(np.sqrt(step_n2))
        # Backing cleanly off an inclined face (even shallow ~2 deg) increases signed distance
        # strictly across the crossing; flat/grazing-through or deepening travel does not.
        slope_min = 1e-3
        if alpha > 1e-4 and (g_mid - gaps_c[m]) <= slope_min * alpha * ds:
            return True
        if (1. - alpha) > 1e-4 and (gaps_c[m + 1] - g_mid) <= slope_min * (1. - alpha) * ds:
            return True
    return False


def _components_near_bounds(lc, rc, fi, fj, margin):
    """Fast bounding-sphere proximity filter for one component pair over a frame grid."""
    ri = float(np.linalg.norm(lc.high - lc.low)) * 0.5
    rj = float(np.linalg.norm(rc.high - rc.low)) * 0.5
    ci = 0.5 * (lc.low + lc.high)
    cj = 0.5 * (rc.low + rc.high)
    pi = np.einsum("...ab,b->...a", fi[..., :3, :3], ci) + fi[..., :3, 3]
    pj = np.einsum("...ab,b->...a", fj[..., :3, :3], cj) + fj[..., :3, 3]
    return bool(np.any(np.linalg.norm(pi - pj, axis=-1) - (ri + rj) < margin))


def _components_escape_ok(left_comps, right_comps, fi, fj, *, margin=SELF_CLEARANCE_M):
    """Verify every colliding component pair separates monotonically without flat pass-through."""
    import fcl
    req = fcl.DistanceRequest()
    signed_req = fcl.DistanceRequest(enable_signed_distance=True)
    S, K = fi.shape[:2]
    for lc in left_comps:
        for rc in right_comps:
            if not _components_near_bounds(lc, rc, fi, fj, margin):
                continue
            cgaps = np.empty((S, K), dtype=np.float64)
            for s in range(S):
                for k in range(K):
                    tf_l = fcl.Transform(fi[s, k, :3, :3].copy(), fi[s, k, :3, 3].copy())
                    tf_r = fcl.Transform(fj[s, k, :3, :3].copy(), fj[s, k, :3, 3].copy())
                    cgaps[s, k] = _component_pair_signed(lc, tf_l, rc, tf_r, req, signed_req)
            if cgaps.min() >= margin:
                continue
            co = np.minimum(cgaps, margin)
            if (S > 1 and not np.all(np.diff(co, axis=0) >= -1e-12)) or (K > 1 and not np.all(np.diff(co, axis=1) >= -1e-12)):
                return False, float(cgaps.min())
            if K > 1:
                for s in range(S):
                    if _component_seq_passes_through(lc, rc, fi[s], fj[s], cgaps[s], req, signed_req):
                        return False, float(cgaps.min())
            if S > 1:
                for k in range(K):
                    if _component_seq_passes_through(lc, rc, fi[:, k], fj[:, k], cgaps[:, k], req, signed_req):
                        return False, float(cgaps.min())
            if S > 1 and K > 1:
                n = max(S, K)
                si = np.round(np.linspace(0, S - 1, n)).astype(int)
                ki = np.round(np.linspace(0, K - 1, n)).astype(int)
                if _component_seq_passes_through(lc, rc, fi[si, ki], fj[si, ki], cgaps[si, ki], req, signed_req):
                    return False, float(cgaps.min())
    return True, None


@dataclass
class _MeshStroke:
    mesh: object
    frames: np.ndarray
    corners: np.ndarray
    hull: object | None = None

    @cached_property
    def objects(self):
        import fcl
        return [fcl.CollisionObject(self.mesh, fcl.Transform(f[:3, :3].copy(), f[:3, 3].copy())) for f in self.frames]

    @cached_property
    def intervals(self):
        rotations = np.asarray(self.frames[:, :3, :3], dtype=np.float64)
        offsets = self.frames[:, :3, 3]
        # FCL interprets its transforms as rigid. Defer unusual input to FCL.
        if (not np.all(np.abs(rotations @ rotations.transpose(0, 2, 1) - np.eye(3)) < 1e-12)
                or not np.all(np.linalg.det(rotations) > 0) or not np.isfinite(offsets).all()):
            shape = (len(rotations), len(_DIRECTIONS))
            return np.full(shape, -np.inf), np.full(shape, np.inf)
        world = self.corners @ rotations.transpose(0, 2, 1) + offsets[:, None, :]
        projections = world @ _DIRECTIONS.T
        # Round outwards, allowing for transforms, normalization and dot products.
        pad = 1e-9 * (1. + np.max(np.abs(self.corners)) + np.max(np.abs(offsets)))
        return projections.min(axis=1) - pad, projections.max(axis=1) + pad

    @cached_property
    def spheres(self):
        # Enclose the vertex cloud in a sphere for each rigid pose.
        center = self.corners.mean(axis=0)
        return self.frames[:, :3, :3] @ center + self.frames[:, :3, 3], np.linalg.norm(self.corners - center, axis=1).max()

    def minimum(self, other, request, incumbent):
        """Exact minimum among opening pairs that can improve or tie the incumbent."""
        import fcl
        if incumbent == np.inf and len(self.frames) == len(other.frames) == 1:
            d = max(0., fcl.distance(self.objects[0], other.objects[0], request, fcl.DistanceResult()))
            if d > 0 and self.hull and other.hull and _any_contained(
                self.objects[0].getTransform(), self.hull, other.objects[0].getTransform(), other.hull
            ):
                return 0.
            return d
        low, high = self.intervals
        other_low, other_high = other.intervals
        gaps = np.maximum(low[:, None] - other_high, other_low - high[:, None]).max(axis=2).ravel()
        if np.isfinite(gaps).all():
            c, r = self.spheres; oc, orad = other.spheres
            pad = 1e-9 * (1 + np.abs(c).max() + np.abs(oc).max() + r + orad)
            gaps = np.maximum(gaps, np.linalg.norm(c[:, None] - oc, axis=2).ravel() - r - orad - pad)
        best = np.inf
        for index in np.argsort(gaps):
            # A gap along any unit axis is a lower bound on triangle distance.
            if gaps[index] > min(best, incumbent): break
            a, b = divmod(index, len(other.frames))
            distance = fcl.distance(self.objects[a], other.objects[b], request, fcl.DistanceResult())
            if distance > 0 and gaps[index] < 0 and self.hull and other.hull and _any_contained(
                self.objects[a].getTransform(), self.hull, other.objects[b].getTransform(), other.hull
            ):
                distance = 0.
            best = min(best, max(0., distance))
            if best == 0.: break
        return best

    def closure_gap(self, other, request, margin):
        """Bound the continuous gap between independently translating finger meshes."""
        left, right = self, other
        for level in range(4):
            gap = left.minimum(right, request, np.inf)
            if gap < margin:
                return gap
            # Squared point distance between slide samples can dip by at most
            # one quarter of each slide's squared stride (bilinear interpolation).
            stride2 = sum(np.sum((s.frames[1, :3, 3] - s.frames[0, :3, 3]) ** 2)
                          for s in (left, right) if len(s.frames) > 1)
            lower = float(np.sqrt(max(0., gap**2 - stride2 / 4)))
            if lower >= margin or level == 3:
                return lower
            left, right = (
                _MeshStroke(s.mesh, np.linspace(s.frames[0], s.frames[-1], 2 * len(s.frames) - 1),
                            s.corners, s.hull) for s in (left, right)
            )

    def self_distances(self, other, request, *, margin=SELF_CLEARANCE_M):
        """Links on one hand share an opening, unlike independent inter-arm strokes."""
        low, high = self.intervals
        other_low, other_high = other.intervals
        gaps = np.maximum(low - other_high, other_low - high).max(axis=1)
        distances = np.full(len(gaps), np.inf)
        for k in np.flatnonzero(gaps < margin):
            a = self.objects[k if len(self.frames) > 1 else 0]
            b = other.objects[k if len(other.frames) > 1 else 0]
            distances[k] = _signed_distance(a, b, request, self.hull, other.hull)
        return distances


def _capsule(vertices):
    center = vertices.mean(axis=0); points = vertices - center
    axis = np.linalg.svd(points, full_matrices=False)[2][0]; along = points @ axis
    return np.stack([center + along.min() * axis, center + along.max() * axis]), np.linalg.norm(points - along[:, None] * axis, axis=1).max()


def _dot(a, b): return np.sum(a * b, axis=-1)

def _point_distance2(point, start, direction, denominator):
    delta = point - start; offset = delta - np.clip(_dot(delta, direction) / denominator, 0., 1.)[..., None] * direction
    return _dot(offset, offset)


def segment_distance(a, b):
    """Broadcasted segment distance, including parallel and degenerate axes."""
    p, q = a[..., 0, :], b[..., 0, :]
    u, v = a[..., 1, :] - p, b[..., 1, :] - q
    w = p - q
    uu, uv, vv, uw, vw = _dot(u, u), _dot(u, v), _dot(v, v), _dot(u, w), _dot(v, w)
    det = uu * vv - uv * uv
    denom = np.where(det > 1e-15, det, 1.)
    s, t = (uv * vw - vv * uw) / denom, (uu * vw - uv * uw) / denom
    offset = w + s[..., None] * u - t[..., None] * v
    interior = np.where((det > 1e-15) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1),
                        _dot(offset, offset), np.inf)
    u2, v2 = np.maximum(uu, 1e-15), np.maximum(vv, 1e-15)
    return np.sqrt(np.minimum.reduce([interior, _point_distance2(p, q, v, v2), _point_distance2(p + u, q, v, v2), _point_distance2(q, p, u, u2), _point_distance2(q + v, p, u, u2)]))


@dataclass
class ArmCollisionModel:
    model: dict
    names: list[str]
    mesh_data: list | None = None

    def __post_init__(self):
        self.joints = [(j["name"], j["type"], j["parent"], j["child"], np.asarray(j["T_parent_from_joint"]), np.asarray(j["axis"])) for j in self.model["joints"]]
        self.fingers = [j for j in self.model["joints"] if j["type"] == "prismatic"]
        self.base = next(j[2] for j in self.joints if j[0] == self.names[0]); reachable = {self.base}
        for _, _, parent, child, _, _ in self.joints:
            if parent in reachable: reachable.add(child)
        base_geoms = list(self.model["collision_geometry"])
        seen, vis_by_link = {g["link"] for g in base_geoms}, {}
        for g in self.model.get("visual_geometry", ()):
            if g.get("link") not in seen and g.get("link") in reachable: vis_by_link.setdefault(g["link"], []).append(g)
        extras, extra_meshes = [], []
        for link_name, parts in vis_by_link.items():
            if (built := _visual_mesh(parts)) is not None:
                hv, hf = built; extras.append({"link": link_name, "vertices": hv}); extra_meshes.append((hv, hf))
        geoms = base_geoms + extras
        self.links = [g["link"] for g in geoms]
        # Include fixed joints and intermediate links without collision geometry.
        nodes = {link for joint in self.joints for link in joint[2:4]}
        index = {link: i for i, link in enumerate(nodes)}
        graph = np.zeros((len(nodes), len(nodes)), dtype=bool)
        for _, _, parent, child, _, _ in self.joints:
            graph[index[parent], index[child]] = graph[index[child], index[parent]] = True
        distances = shortest_path(graph, directed=False, unweighted=True)
        self.self_pairs: list[tuple[int, int]] = [
            (i, j) for i, a in enumerate(self.links) for j, b in enumerate(self.links)
            if i < j and distances[index[a], index[b]] >= 3
        ]
        # Inflated finger hulls can stop against a moving arm link before mesh contact.
        arm_links = {child for name, _, _, child, _, _ in self.joints if name in self.names}
        fingers = {joint["child"] for joint in self.fingers}
        self.self_margins = {
            (i, j): FINGER_ARM_CLEARANCE_M if (
                self.links[i] in fingers and self.links[j] in arm_links
                or self.links[j] in fingers and self.links[i] in arm_links
            ) else SELF_CLEARANCE_M
            for i, j in self.self_pairs
        }
        self.axes, self.radii = map(np.asarray, zip(*(_capsule(np.asarray(g["vertices"])) for g in geoms)))
        self.meshes = None
        if self.mesh_data is not None:
            try:
                import fcl
            except ImportError as exc:
                raise ImportError("RoboDojo mesh collision checks require python-fcl") from exc
            if len(self.mesh_data) != len(base_geoms): raise ValueError("Expected one collision mesh per collision proxy")
            self.meshes, self.mesh_bounds, self.hulls = [], [], []
            for geom, (vertices, triangles) in zip(geoms, [*self.mesh_data, *extra_meshes]):
                mesh = fcl.BVHModel(); mesh.beginModel(len(triangles), len(vertices)); mesh.addSubModel(vertices, triangles); mesh.endModel()
                self.meshes.append(mesh); self.mesh_bounds.append(_enclosing_corners(vertices))
                self.hulls.append(_component_hulls(vertices, triangles, link_bvh=mesh))

    @cached_property
    def _revolute_axes(self):
        reachable, axes = {self.base}, []
        for name, kind, parent, child, _, axis in self.joints:
            if parent in reachable:
                reachable.add(child)
                if kind in ("revolute", "continuous"): axes.append((name, axis))
        return axes

    def transforms(self, root, joints, opening):
        joints, opening = np.asarray(joints), np.asarray(opening)
        positions = dict(zip(self.names, joints.T))
        for finger in self.fingers:
            limits = finger["limits"]
            positions[finger["name"]] = limits["lower"] + opening * (limits["upper"] - limits["lower"])
        if self._revolute_axes:
            # Multiply each URDF axis in its original dtype, then let SciPy evaluate the independent joint rotations in a single batch.
            vectors = np.stack([positions[name][:, None] * axis for name, axis in self._revolute_axes])
            rotations = iter(Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(len(self._revolute_axes), len(joints), 3, 3))
        frames = {self.base: np.broadcast_to(root, (len(joints), 4, 4))}
        for name, kind, parent, child, origin, axis in self.joints:
            if parent not in frames: continue
            frame = frames[parent] @ origin
            if kind in ("revolute", "continuous"):
                frame[:, :3, :3] = frame[:, :3, :3] @ next(rotations)
            elif kind == "prismatic":
                frame[:, :3, 3] += (frame[:, :3, :3] @ axis) * positions[name][:, None]
            elif kind != "fixed": raise ValueError(f"Unsupported robot joint type: {kind}")
            frames[child] = frame
        return np.stack([frames[link] for link in self.links], axis=1)

    def segments(self, root, joints, opening): return self.transformed_axes(self.transforms(root, joints, opening))
    def transformed_axes(self, matrix): return self.axes @ matrix[..., :3, :3].swapaxes(-1, -2) + matrix[..., None, :3, 3]


class _ArmSweep:
    """Capsules and, on demand, exact meshes for one arm's sampled motion."""

    def __init__(self, model, root, q, low, high):
        self.model = model
        self.root = root
        self.q = q
        self.low, self.high = low, high
        self.low_frames = model.transforms(root, q, np.full(len(q), low))
        self.axes = model.transformed_axes(self.low_frames)
        self.radii = model.radii
        self.travel = None
        if high > low:
            # Enclose the translated finger at every intermediate opening.
            opened = model.transformed_axes(model.transforms(root, q, np.full(len(q), high)))
            self.travel = np.linalg.norm(opened - self.axes, axis=-1).max(axis=(0, 2))
            self.axes = (self.axes + opened) / 2
            self.radii = model.radii + self.travel / 2
        self.strokes = {}

    @cached_property
    def opening_frames(self):
        if self.travel is None: return self.low_frames[:, None]
        count = max(1, int(np.ceil(float(self.travel.max()) / FINGER_SAMPLE_M)))
        openings = np.linspace(self.low, self.high, count + 1)
        frames = self.model.transforms(self.root, np.repeat(self.q, len(openings), axis=0), np.tile(openings, len(self.q)))
        return frames.reshape(len(self.q), len(openings), len(self.model.links), 4, 4)

    def stroke(self, sample, link):
        if self.model.meshes is None: raise ValueError("Missing X5 URDF collision triangles for a close sweep")
        key = (sample, link)
        stroke = self.strokes.get(key)
        if stroke is None:
            frames = self.opening_frames[sample, :, link]
            if self.travel is not None and self.travel[link] <= 1e-9: frames = frames[:1]
            stroke = self.strokes[key] = _MeshStroke(self.model.meshes[link], frames,
                                                     self.model.mesh_bounds[link], self.model.hulls[link])
        return stroke

    def self_contacts_within(self, margin: float = SELF_CLEARANCE_M):
        """Signed gaps inside `margin`, indexed by joint sample and opening."""
        model = self.model
        if not model.self_pairs:
            return {}
        a, b = np.asarray(model.self_pairs).T
        bounds = segment_distance(self.axes[:, a], self.axes[:, b]) - (self.radii[a] + self.radii[b])
        contacts = {}
        if model.meshes is not None:
            import fcl
            request = fcl.DistanceRequest()
        for sample, pair in np.argwhere(bounds < margin):
            i, j = model.self_pairs[pair]
            if model.meshes is None:
                axes = model.transformed_axes(self.opening_frames[sample])
                gaps = segment_distance(axes[:, i], axes[:, j]) - (model.radii[i] + model.radii[j])
            else:
                gaps = self.stroke(sample, i).self_distances(self.stroke(sample, j), request, margin=margin)
            if gaps.min() < margin:
                if (i, j) not in contacts:
                    contacts[i, j] = np.full(self.opening_frames.shape[:2], np.inf)
                contacts[i, j][sample] = gaps
        return contacts

    @cached_property
    def self_contacts(self):
        return self.self_contacts_within(FINGER_ARM_CLEARANCE_M)

    def escape_pair_ok(self, i, j, gaps, *, reverse=False):
        """Verify per-component monotonicity and non-pass-through on both joint and jaw axes."""
        if self.model.meshes is not None and self.model.hulls[i] and self.model.hulls[j]:
            fi = self.opening_frames[:, ::-1, i] if reverse else self.opening_frames[:, :, i]
            fj = self.opening_frames[:, ::-1, j] if reverse else self.opening_frames[:, :, j]
            return _components_escape_ok(self.model.hulls[i], self.model.hulls[j], fi, fj,
                                         margin=self.model.self_margins[i, j])
        # Capsule-only fallback: reject crossing center plane while penetrating on either axis.
        ordered = gaps[:, ::-1] if reverse else gaps
        if not np.any(ordered < 0):
            return True, None
        axes = self.model.transformed_axes(self.opening_frames[:, ::-1] if reverse else self.opening_frames)
        offset = (axes[:, :, i] - axes[:, :, j]).mean(axis=2)
        if ordered.shape[1] > 1:
            contact = np.minimum(ordered[:, :-1], ordered[:, 1:]) < 0
            side = _dot(offset, (offset[:, -1] - offset[:, 0])[:, None])
            crosses = (side[:, 0] < -1e-12) & (side[:, -1] > 1e-12)
            if np.any(crosses[:, None] & contact & (side[:, :-1] <= 0) & (side[:, 1:] >= 0)):
                return False, float(ordered.min())
        if ordered.shape[0] > 1:
            contact = np.minimum(ordered[:-1, :], ordered[1:, :]) < 0
            side = _dot(offset, (offset[-1, :] - offset[0, :])[None, :])
            crosses = (side[0, :] < -1e-12) & (side[-1, :] > 1e-12)
            if np.any(crosses[None, :] & contact & (side[:-1, :] <= 0) & (side[1:, :] >= 0)):
                return False, float(ordered.min())
        return True, None


class InterArm:
    def __init__(self, models):
        self.left, self.right = models["left"], models["right"]
        self.radii = self.left.radii[:, None] + self.right.radii
        self._stationary = {}

    @cached_property
    def closure_margins(self):
        fingers = [np.isin(model.links, [joint["child"] for joint in model.fingers])
                   for model in (self.left, self.right)]
        return np.where(fingers[0][:, None] | fingers[1], FINGER_ARM_CLEARANCE_M, CLEARANCE_M)

    def _pairs(self, left, right):
        return segment_distance(left[..., :, None, :, :], right[..., None, :, :, :]) - self.radii

    def measured(self, left_root, right_root, left_q, right_q, left_open, right_open):
        distances = self._pairs(self.left.segments(left_root, left_q, left_open),
                                self.right.segments(right_root, right_q, right_open))
        return distances.min(axis=(-2, -1))

    def _arm_sweep(self, name, model, root, before, after, opening, *, self_check=False):
        q0, q1 = np.asarray(before), np.asarray(after)
        low, high = opening
        if np.any(q0 != q1):
            delta = np.max(np.abs(q1 - q0))
            # Always sample the midpoint of a moving arm's self sweep.
            count = (2 * int(np.ceil(delta / (2 * SELF_SAMPLE_RAD))) if self_check
                     else int(np.ceil(delta / SAMPLE_RAD)))
            return _ArmSweep(model, root, np.linspace(q0, q1, count + 1), low, high)

        # Keep only the last stationary geometry for each arm. Compare by value: both the measured joints and calibration arrays may be reused in place.
        root = np.asarray(root)
        if not root.flags.c_contiguous or not q0.flags.c_contiguous:
            return _ArmSweep(model, root, q0[None], low, high)
        key = tuple((a.dtype, a.shape, a.tobytes()) for a in (root, q0, np.asarray(low), np.asarray(high)))
        cached = self._stationary.get(name)
        if cached is None or key != cached[0]:
            sweep = _ArmSweep(model, root.copy(), q0.copy()[None], low, high)
            self._stationary[name] = (key, sweep)
            return sweep
        return cached[1]

    def sweep(self, roots, before, after, opening_ranges, *, closest=None, closing=False):
        """Closest report across this sweep and an optional preceding path minimum (first wins ties)."""
        left, right = (self._arm_sweep(name, model, roots[name], before[name], after[name], opening_ranges[name])
                       for name, model in (("left", self.left), ("right", self.right)))
        values = segment_distance(left.axes[:, None, :, None], right.axes[None, :, None, :])
        values -= left.radii[:, None] + right.radii
        index = np.unravel_index(np.argmin(values), values.shape)
        capsule = float(values[index])
        _, _, i, j = index
        if closing and values.shape[:2] == (1, 1) and capsule < CLEARANCE_M:
            # A nearer finger pair must never mask a violation between two arm links.
            gaps = values[0, 0].copy()
            if self.left.meshes is not None and self.right.meshes is not None:
                import fcl
                request = fcl.DistanceRequest()
                for a, b in np.argwhere(gaps < CLEARANCE_M):
                    gaps[a, b] = left.stroke(0, a).closure_gap(right.stroke(0, b), request, self.closure_margins[a, b])
            slack = gaps - self.closure_margins
            i, j = np.unravel_index(np.argmin(slack if slack.min() < 0 else gaps), gaps.shape)
            return {"minimum_link_distance_m": float(gaps[i, j]), "links": [self.left.links[i], self.right.links[j]],
                    "required_clearance_m": float(self.closure_margins[i, j])}
        if capsule >= CLEARANCE_M or self.left.meshes is None or self.right.meshes is None:
            if closest is not None and capsule >= closest["minimum_link_distance_m"]: return closest
            return {"minimum_link_distance_m": capsule, "links": [self.left.links[i], self.right.links[j]]}
        import fcl
        near = np.argwhere(values < CLEARANCE_M)
        request = fcl.DistanceRequest()
        best = float("inf") if closest is None else closest["minimum_link_distance_m"]
        best_links, best_order = None, len(near)
        # Capsule order is only a search heuristic. Break exact mesh ties by the original sample/link order (including ties at zero).
        for order in np.argsort(values[tuple(near.T)], kind="stable"):
            if best == 0. and order >= best_order: continue
            l, r, i, j = near[order]
            distance = left.stroke(l, i).minimum(right.stroke(r, j), request, best)
            if distance < best or (best_links is not None and distance == best and order < best_order): best, best_links, best_order = distance, [self.left.links[i], self.right.links[j]], order
        if best_links is None and closest is not None: return closest
        return {"minimum_link_distance_m": best, "links": best_links, "capsule_distance_m": capsule, "mesh_distance_m": best}

    def _refine_self_pair(self, model, root, q0, q1, opening, target, i, j, coarse_sweep, coarse_gaps):
        """Adaptively bisect joint intervals for a close pair until certified safe or unsafe."""
        margin = model.self_margins[i, j]
        delta = float(np.max(np.abs(q1 - q0)))
        reverse = opening > target
        low, high = (target, opening) if reverse else (opening, target)
        if coarse_sweep.travel is None:
            openings = np.array([low], dtype=np.float64)
        else:
            count = coarse_sweep.opening_frames.shape[1] - 1
            openings = np.linspace(low, high, count + 1)
            if reverse:
                openings = openings[::-1]
        if model.meshes is not None:
            import fcl
            req = fcl.DistanceRequest()
            corners_i, corners_j = model.mesh_bounds[i], model.mesh_bounds[j]
            mi, mj = model.meshes[i], model.meshes[j]
            hi, hj = model.hulls[i], model.hulls[j]
            multi_comp = len(hi) > 1 or len(hj) > 1
        else:
            req = None
            corners_i, corners_j = model.axes[i], model.axes[j]
            multi_comp = False

        def eval_t(t):
            q = (1. - t) * q0 + t * q1
            qs = np.repeat(q[None], len(openings), axis=0)
            frames = model.transforms(root, qs, openings)
            fi, fj = frames[:, i], frames[:, j]
            if model.meshes is None:
                axes = model.transformed_axes(frames)
                g = segment_distance(axes[:, i], axes[:, j]) - (model.radii[i] + model.radii[j])
            else:
                g = np.empty(len(openings), dtype=np.float64)
                for k in range(len(openings)):
                    a = fcl.CollisionObject(mi, fcl.Transform(fi[k, :3, :3].copy(), fi[k, :3, 3].copy()))
                    b = fcl.CollisionObject(mj, fcl.Transform(fj[k, :3, :3].copy(), fj[k, :3, 3].copy()))
                    g[k] = _signed_distance(a, b, req, hi, hj)
            return fi, fj, g

        def max_disp(fa, fb, corners):
            dR = fb[:, :3, :3] - fa[:, :3, :3]
            dt = fb[:, :3, 3] - fa[:, :3, 3]
            moved = np.einsum("kab,cb->kca", dR, corners) + dt[:, None, :]
            return float(np.linalg.norm(moved, axis=-1).max())

        n_coarse = len(coarse_sweep.q)
        ts = np.linspace(0., 1., n_coarse)
        c_frames = coarse_sweep.opening_frames[:, ::-1] if reverse else coarse_sweep.opening_frames
        c_gaps = coarse_gaps[:, ::-1] if reverse else coarse_gaps
        nodes = {}

        def get_node(idx):
            if idx not in nodes:
                g = c_gaps[idx]
                if np.any(~np.isfinite(g)):
                    nodes[idx] = eval_t(float(ts[idx]))
                else:
                    nodes[idx] = (c_frames[idx, :, i], c_frames[idx, :, j], g)
            return nodes[idx]

        stack = []
        for idx in range(n_coarse - 1):
            if np.all(c_gaps[idx] >= SELF_REFINE_MARGIN_M) and np.all(c_gaps[idx + 1] >= SELF_REFINE_MARGIN_M):
                continue
            fi_a, fj_a, g_a = get_node(idx)
            fi_b, fj_b, g_b = get_node(idx + 1)
            stack.append((float(ts[idx]), fi_a, fj_a, g_a, float(ts[idx + 1]), fi_b, fj_b, g_b, 0))

        while stack:
            t_a, fi_a, fj_a, g_a, t_b, fi_b, fj_b, g_b, depth = stack.pop()
            d_lo = min(float(g_a.min()), float(g_b.min()))
            M = max_disp(fi_a, fi_b, corners_i) + max_disp(fj_a, fj_b, corners_j)
            if d_lo >= margin and d_lo - 0.6 * M >= margin:
                continue
            if depth >= 8 or (t_b - t_a) * delta <= 1e-4 or (M <= (0.00015 if d_lo < margin else 0.0002)):
                continue
            t_m = 0.5 * (t_a + t_b)
            fi_m, fj_m, g_m = eval_t(t_m)
            oa = np.minimum(g_a, margin)
            om = np.minimum(g_m, margin)
            ob = np.minimum(g_b, margin)
            if (np.any(om < oa - 1e-12) or np.any(ob < om - 1e-12)
                    or (len(openings) > 1 and np.any(np.diff(om) < -1e-12))):
                return float(min(g_a.min(), g_m.min(), g_b.min()))
            if multi_comp and float(min(g_a.min(), g_m.min(), g_b.min())) < margin:
                ok, cmin = _components_escape_ok(
                    hi, hj, np.stack((fi_a, fi_m, fi_b), axis=0), np.stack((fj_a, fj_m, fj_b), axis=0), margin=margin,
                )
                if not ok:
                    return float(cmin if cmin is not None else min(g_a.min(), g_m.min(), g_b.min()))
            elif model.meshes is not None and float(min(g_a.min(), g_m.min(), g_b.min())) < 0:
                ok, cmin = _components_escape_ok(
                    hi, hj, np.stack((fi_a, fi_m, fi_b), axis=0), np.stack((fj_a, fj_m, fj_b), axis=0), margin=margin,
                )
                if not ok:
                    return float(cmin if cmin is not None else min(g_a.min(), g_m.min(), g_b.min()))
            stack.append((t_m, fi_m, fj_m, g_m, t_b, fi_b, fj_b, g_b, depth + 1))
            stack.append((t_a, fi_a, fj_a, g_a, t_m, fi_m, fj_m, g_m, depth + 1))
        return None

    def _refine_opening_pair(self, model, root, sweep, opening, target, i, j, coarse_gaps):
        """Adaptively bisect opening intervals for a close pair to catch sub-2mm jaw dips."""
        if sweep.travel is None or sweep.opening_frames.shape[1] < 2:
            return None
        margin = model.self_margins[i, j]
        max_travel = float(max(sweep.travel[i], sweep.travel[j]))
        if max_travel <= 1e-9:
            return None
        reverse = opening > target
        low, high = (target, opening) if reverse else (opening, target)
        n_open = sweep.opening_frames.shape[1]
        openings = np.linspace(low, high, n_open)
        if reverse:
            openings = openings[::-1]
        c_gaps = coarse_gaps[:, ::-1] if reverse else coarse_gaps
        if model.meshes is not None:
            import fcl
            req = fcl.DistanceRequest()
            mi, mj = model.meshes[i], model.meshes[j]
            hi, hj = model.hulls[i], model.hulls[j]
        else:
            req = None

        for s in range(len(sweep.q)):
            row = c_gaps[s]
            if row.min() >= margin + FINGER_SAMPLE_M:
                continue
            q_s = sweep.q[s:s + 1]

            def eval_o(o_val):
                frames = model.transforms(root, q_s, np.array([o_val], dtype=np.float64))
                if model.meshes is None:
                    axes = model.transformed_axes(frames)
                    return float((segment_distance(axes[:, i], axes[:, j]) - (model.radii[i] + model.radii[j]))[0])
                fi, fj = frames[0, i], frames[0, j]
                a = fcl.CollisionObject(mi, fcl.Transform(fi[:3, :3].copy(), fi[:3, 3].copy()))
                b = fcl.CollisionObject(mj, fcl.Transform(fj[:3, :3].copy(), fj[:3, 3].copy()))
                return float(_signed_distance(a, b, req, hi, hj))

            nodes = {}

            def get_o(idx):
                if idx not in nodes:
                    g = float(row[idx])
                    nodes[idx] = g if np.isfinite(g) else eval_o(float(openings[idx]))
                return nodes[idx]

            span = abs(target - opening)
            stack = []
            for k in range(n_open - 1):
                if row[k] >= margin + FINGER_SAMPLE_M and row[k + 1] >= margin + FINGER_SAMPLE_M:
                    continue
                stack.append((float(openings[k]), get_o(k), float(openings[k + 1]), get_o(k + 1), 0))

            while stack:
                o_a, g_a, o_b, g_b, depth = stack.pop()
                step_m = max_travel * abs(o_b - o_a) / max(span, 1e-12)
                d_lo = min(g_a, g_b)
                if d_lo >= margin and d_lo - 0.55 * step_m >= margin:
                    continue
                if depth >= 6 or step_m <= 0.00015:
                    continue
                o_m = 0.5 * (o_a + o_b)
                g_m = eval_o(o_m)
                oa = min(g_a, margin)
                om = min(g_m, margin)
                ob = min(g_b, margin)
                if om < oa - 1e-12 or ob < om - 1e-12:
                    return float(min(g_a, g_m, g_b))
                stack.append((o_m, g_m, o_b, g_b, depth + 1))
                stack.append((o_a, g_a, o_m, g_m, depth + 1))
        return None

    def _mast_axis(self, roots):
        """Vertical camera stand on the calibrated dual-X5 base, in world metres."""
        from .ik.recovery import is_x5_arm_chain

        if not all(name in roots and is_x5_arm_chain(model.names)
                   for name, model in (("left", self.left), ("right", self.right))):
            return None
        left, right = (np.asarray(roots[n])[:3, 3] for n in ("left", "right"))
        if not np.allclose(np.abs(left - right), [.60, 0., 0.], atol=.015):
            return None
        # Head optical Z is 0.543 m above the common root plane.
        return (left + right) / 2 + np.array([[0., -.02, -.05], [0., -.02, .543]])

    def _mast_contact(self, sweep, axis, reverse):
        radius = .035
        gaps = segment_distance(sweep.axes, axis) - sweep.radii - radius
        near = np.argwhere(gaps < SELF_CLEARANCE_M)
        if not len(near):
            return None
        if sweep.model.meshes is not None:
            import fcl
            stand = fcl.CollisionObject(fcl.Cylinder(radius, axis[1, 2] - axis[0, 2]),
                                        fcl.Transform(axis.mean(axis=0)))
            request = fcl.DistanceRequest()
            signed = fcl.DistanceRequest(enable_signed_distance=True)

            def mast_gap(obj, link):
                gap = fcl.distance(obj, stand, request, fcl.DistanceResult())
                if gap > 0:
                    return gap
                # Triangle contact returns a sentinel. Use solid hull depth to
                # distinguish a separating move from crossing through the mast.
                return min([0.] + [
                    fcl.distance(fcl.CollisionObject(c.hull, obj.getTransform()), stand, signed, fcl.DistanceResult())
                    for c in sweep.model.hulls[link]
                ])

        for link in np.unique(near[:, 1]):
            samples = near[near[:, 1] == link, 0]
            if sweep.model.meshes is None:
                axes = sweep.model.transformed_axes(sweep.opening_frames)[:, :, link]
                distances = segment_distance(axes, axis) - sweep.model.radii[link] - radius
            else:
                distances = np.full(sweep.opening_frames.shape[:2], SELF_CLEARANCE_M)
                for sample in samples:
                    distances[sample] = [mast_gap(obj, link) for obj in sweep.stroke(sample, link).objects]
            ordered = np.minimum(distances[:, ::-1] if reverse else distances, SELF_CLEARANCE_M)
            if ordered.min() >= SELF_CLEARANCE_M:
                continue
            if (ordered[-1, -1] > ordered[0, 0] and np.all(np.diff(ordered, axis=0) >= -1e-12)
                    and np.all(np.diff(ordered, axis=1) >= -1e-12)):
                continue
            return sweep.model.links[link], float(ordered.min())
        return None

    def self_sweep(self, roots, before, after, openings, targets, *, check_stationary=True):
        """Return the worst unsafe pair, allowing only separation from measured contact."""
        worst = None
        moving_qs = {n for n in before if not np.allclose(before[n], after[n], atol=1e-9, rtol=0.)}
        # Keep small, deliberate jaw-only escape strokes. During arm motion a
        # sub-millimetre opening residual is ordinary passive tracking error.
        tolerance = PASSIVE_OPENING_TOL if moving_qs else 1e-5 + 1e-12
        moving_jaws = {n for n in before if abs(openings[n] - targets[n]) > tolerance}
        moving = moving_qs | moving_jaws

        def _record_worst(name, model, i, j, minimum):
            nonlocal worst
            if worst is None or minimum < worst["signed_clearance_m"]:
                worst = {"arm": name, "links": [model.links[i], model.links[j]],
                         "minimum_link_distance_m": max(0., minimum), "signed_clearance_m": minimum,
                         "required_clearance_m": model.self_margins[i, j]}

        def _evaluate(name, model, sweep, opening, target, contacts):
            unsafe = False
            reverse = opening > target
            for (i, j), gaps in contacts.items():
                margin = model.self_margins[i, j]
                if gaps.min() >= margin:
                    continue
                # Outside the margin all gaps are safe. Inside, each pair must
                # separate monotonically along both the joint and jaw strokes.
                ordered = np.minimum(gaps[:, ::-1] if reverse else gaps, margin)
                if (ordered[-1, -1] > ordered[0, 0] + 1e-12
                        and np.all(np.diff(ordered, axis=0) >= -1e-12)
                        and np.all(np.diff(ordered, axis=1) >= -1e-12)):
                    ok, cmin = sweep.escape_pair_ok(i, j, gaps, reverse=reverse)
                    if ok:
                        continue
                    minimum = float(cmin if cmin is not None else gaps.min())
                else:
                    minimum = float(gaps.min())
                unsafe = True
                _record_worst(name, model, i, j, minimum)
            return unsafe

        mast = self._mast_axis(roots)
        for name, model in (("left", self.left), ("right", self.right)):
            if name not in moving and (moving or not check_stationary):
                continue
            opening, target = openings[name], targets[name]
            moving_o = name in moving_jaws
            if not moving_o:
                target = opening
            q0, q1 = np.asarray(before[name]), np.asarray(after[name])
            moving_q = name in moving_qs
            if not moving_q:
                q1 = q0
            sweep = self._arm_sweep(name, model, roots[name], q0, q1,
                                    sorted((opening, target)), self_check=True)
            if mast is not None and (hit := self._mast_contact(sweep, mast, opening > target)):
                link, minimum = hit
                return {"arm": name, "links": [link, "camera_stand"], "obstacle": "camera_stand",
                        "minimum_link_distance_m": max(0., minimum), "signed_clearance_m": minimum,
                        "required_clearance_m": SELF_CLEARANCE_M}
            if moving_q:
                near = sweep.self_contacts_within(SELF_REFINE_MARGIN_M)
            elif moving_o:
                near = sweep.self_contacts_within(FINGER_ARM_CLEARANCE_M + FINGER_SAMPLE_M)
            else:
                near = sweep.self_contacts
            if _evaluate(name, model, sweep, opening, target, near):
                continue
            # Adaptively bisect close opening intervals (including jaw-only sweeps) and
            # moving-arm joint intervals so narrow intermediate dips cannot hide.
            if near and moving_o:
                for (i, j), gaps in near.items():
                    bad = self._refine_opening_pair(model, roots[name], sweep, opening, target, i, j, gaps)
                    if bad is not None:
                        _record_worst(name, model, i, j, bad)
            if near and moving_q:
                for (i, j), gaps in near.items():
                    bad = self._refine_self_pair(model, roots[name], q0, q1, opening, target, i, j, sweep, gaps)
                    if bad is not None:
                        _record_worst(name, model, i, j, bad)
        return worst

    def clearance_samples(self, roots, before, after, openings, targets, *, exact=False):
        """Signed mesh clearance at coincident times on the two arm trajectories."""
        count = 1
        for name, model in (("left", self.left), ("right", self.right)):
            delta = np.max(np.abs(np.subtract(after[name], before[name])))
            stroke = max((j["limits"]["upper"] - j["limits"]["lower"] for j in model.fingers), default=0.)
            travel = stroke * abs(targets[name] - openings[name])
            count = max(count, int(np.ceil(delta / SAMPLE_RAD)), int(np.ceil(travel / FINGER_SAMPLE_M)))
        frames, axes = {}, {}
        for name, model in (("left", self.left), ("right", self.right)):
            q = np.linspace(before[name], after[name], count + 1)
            opened = np.linspace(openings[name], targets[name], count + 1)
            frame = frames[name] = model.transforms(roots[name], q, opened)
            axes[name] = model.transformed_axes(frame)
        pairs = self._pairs(axes["left"], axes["right"])
        samples = []
        penetrating_pairs = set()
        for k, values in enumerate(pairs):
            capsule = float(values.min())
            pair = np.unravel_index(np.argmin(values), values.shape)
            best = capsule
            depths = {}
            if (exact or capsule < CLEARANCE_M) and self.left.meshes is not None and self.right.meshes is not None:
                import fcl
                best = float("inf")
                objects = {}
                req = fcl.DistanceRequest()
                signed_req = fcl.DistanceRequest(enable_signed_distance=True)
                if exact:
                    # Capsules enclose every triangle. Far pairs can be skipped once their lower bound exceeds the best known mesh gap.
                    indices = zip(*np.unravel_index(np.argsort(values, axis=None), values.shape))
                else:
                    indices = np.argwhere(values < CLEARANCE_M)
                for i, j in indices:
                    if exact and values[i, j] > max(best, 0.): break
                    for name, model, idx in (("left", self.left, i), ("right", self.right, j)):
                        if (name, idx) not in objects:
                            frame = frames[name][k, idx]
                            objects[name, idx] = fcl.CollisionObject(model.meshes[idx], fcl.Transform(frame[:3, :3].copy(), frame[:3, 3].copy()))
                    left, right = objects["left", i], objects["right", j]
                    lcomps, rcomps = self.left.hulls[i], self.right.hulls[j]
                    distance = _signed_distance(left, right, req, lcomps, rcomps)
                    if distance <= 0:
                        penetrating_pairs.add((int(i), int(j)))
                        if lcomps and rcomps and (len(lcomps) > 1 or len(rcomps) > 1):
                            tf_l, tf_r = left.getTransform(), right.getTransform()
                            recorded = False
                            for ci, lc in enumerate(lcomps):
                                for cj, rc in enumerate(rcomps):
                                    dc = _component_pair_signed(lc, tf_l, rc, tf_r, req, signed_req)
                                    if dc <= 0:
                                        depths[int(i), ci, int(j), cj] = -dc
                                        recorded = True
                            if not recorded:
                                depths[int(i), int(j)] = -distance
                        else:
                            depths[int(i), int(j)] = -distance
                    if distance < best: best, pair = distance, (i, j)
            samples.append(Clearance(best, capsule, [self.left.links[pair[0]], self.right.links[pair[1]]], depths))
        if penetrating_pairs and len(samples) > 1 and self.left.meshes is not None and self.right.meshes is not None:
            import fcl
            req = fcl.DistanceRequest()
            signed_req = fcl.DistanceRequest(enable_signed_distance=True)
            for i, j in penetrating_pairs:
                lcomps, rcomps = self.left.hulls[i], self.right.hulls[j]
                if not lcomps or not rcomps:
                    continue
                fi = frames["left"][:, i]
                fj = frames["right"][:, j]
                for lc in lcomps:
                    for rc in rcomps:
                        if not _components_near_bounds(lc, rc, fi, fj, CLEARANCE_M):
                            continue
                        cgaps = np.empty(len(samples), dtype=np.float64)
                        for k in range(len(samples)):
                            tf_l = fcl.Transform(fi[k, :3, :3].copy(), fi[k, :3, 3].copy())
                            tf_r = fcl.Transform(fj[k, :3, :3].copy(), fj[k, :3, 3].copy())
                            cgaps[k] = _component_pair_signed(lc, tf_l, rc, tf_r, req, signed_req)
                        if _component_seq_passes_through(lc, rc, fi, fj, cgaps, req, signed_req):
                            samples[-1].passed_through = True
                            break
                    if samples[-1].passed_through:
                        break
                if samples[-1].passed_through:
                    break
        return samples


@dataclass
class Clearance:
    signed: float
    capsule: float
    links: list
    depths: dict
    passed_through: bool = False

    def report(self):
        return {"minimum_link_distance_m": max(0., self.signed), "signed_clearance_m": self.signed, "links": self.links, "capsule_distance_m": self.capsule}

    def deepens(self, start):
        return any(depth > start.depths.get(pair, 0.) + 1e-12 for pair, depth in self.depths.items())

    def improved_from(self, start):
        if self.signed >= CLEARANCE_M or self.signed >= start.signed + .001: return True
        return start.signed <= 0 and self.signed >= start.signed and (self.signed > start.signed + .0001 or self.capsule > start.capsule + .0001)


def escape_allowed(samples, stationary):
    start, end = samples[0], samples[-1]
    minimum = min(s.signed for s in samples[1:])
    if any(s.passed_through for s in samples): return False
    if any((a.signed > 0 and b.signed <= 0) or (b.depths.keys() - a.depths.keys()) for a, b in zip(samples, samples[1:])): return False
    if start.signed <= 0:
        # A second link pair must not start penetrating while the deepest one separates.
        if start.signed == 0 and any(s.signed == 0 and s.capsule < start.capsule - .0002 for s in samples[1:]): return False
        if any(b.deepens(a) for a, b in zip(samples, samples[1:])): return False
    if stationary:
        return (minimum >= start.signed - .0002 and end.signed >= start.signed - .0001
                and (start.signed <= .001 or minimum > 0)
                and (start.signed != 0 or end.signed != 0 or end.capsule >= start.capsule - .0001))
    if minimum < start.signed - .0005: return False
    if start.signed > .001: return minimum > .0002
    return end.signed > start.signed or (end.signed == start.signed and end.capsule > start.capsule + .0001)
