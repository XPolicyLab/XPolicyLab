"""Reconstruct the visible headphone support from synchronized RGB and camera poses."""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


@dataclass
class View:
    camera: str
    rgb: np.ndarray
    origin: np.ndarray
    rotation: np.ndarray
    focal: np.ndarray
    principal: np.ndarray
    masks: list
    table: float
    support: object = None
    base: object = None
    mast_foot: object = None

    def rays(self, pixels):
        normalized = (np.atleast_2d(pixels) - self.principal) / self.focal
        rays = np.column_stack((normalized[:, 0], -normalized[:, 1], -np.ones(len(normalized))))
        return np.einsum("ij,kj->ik", rays, self.rotation)

    def pixels(self, points):
        local = np.einsum("ij,jk->ik", np.asarray(points)-self.origin, self.rotation)
        depth = -local[:, 2]
        uv = np.full((len(depth),2),-1.,float)
        front = np.isfinite(local).all(axis=1) & (depth>1.e-7)
        uv[front] = self.principal + local[front,:2] * [1., -1.] * self.focal / depth[front,None]
        return uv, depth

    def at_height(self, pixels, height):
        rays = self.rays(pixels)
        with np.errstate(divide='ignore', invalid='ignore'):
            distance = np.divide(height-self.origin[2],rays[:,2],out=np.full(len(rays),np.nan),where=np.abs(rays[:,2])>1.e-6)
            distance[distance<=0.] = np.nan
            return self.origin + distance[:, None] * rays


def _pixels(mask):
    y, x = np.nonzero(mask)
    return np.column_stack((x, y))


def _head_parts(mask):
    """Separate the broad hanging surface and foot at the narrow intervening mast."""
    cols = np.count_nonzero(mask, axis=1)
    rows = np.flatnonzero(cols)
    if len(rows) < 12:
        return None
    first, last = int(rows[0]), int(rows[-1])
    span = last - first
    if span < 12:
        return None
    ys = np.arange(first + int(.15 * span), last - int(.15 * span) + 1)
    if not len(ys):
        return None
    above = np.maximum.accumulate(cols)
    below = np.maximum.accumulate(cols[::-1])[::-1]
    shoulders = np.minimum(above[ys], below[ys])
    width_ratio = cols[ys] / np.maximum(shoulders, 1)
    narrow = ys[(width_ratio < .40) & (shoulders > 9)]
    if len(narrow) < max(3, .12 * span):
        return None
    # A complete stand often has a short break at either end of the post.
    pivot = int(np.median(narrow))
    top_rows = np.flatnonzero((np.arange(len(cols)) < pivot) & (cols > .37 * above[pivot]))
    foot_rows = np.flatnonzero((np.arange(len(cols)) > pivot) & (cols > .37 * below[pivot]))
    if not len(top_rows) or not len(foot_rows):
        return None
    high, low = int(top_rows[-1]), int(foot_rows[0])
    if low - high < .13 * span:
        return None
    head = mask.copy()
    head[high+1:] = False
    foot = mask.copy()
    foot[:low] = False
    if min(int(head.sum()), int(foot.sum())) < 65:
        return None
    near = np.flatnonzero((np.arange(len(cols)) >= high+1) & (np.arange(len(cols)) < low) & (cols > 1))
    if len(near) >= 3:
        mx = [np.median(np.flatnonzero(mask[row])) for row in near]
        line = np.polyfit(near, mx, 1)
        foot_px = np.array([np.polyval(line, low), low])
    else:
        foot_px = None
    return head, foot, foot_px


def _cross2(a, b):
    return a[0]*b[1] - a[1]*b[0]


def _material_lobe(rgb, endpoint, outward, length):
    """Segment the wide end piece around a visually detected post endpoint."""
    h, w = rgb.shape[:2]
    seed = endpoint + outward * (.18*length)
    width, height = .82*length, .55*length
    x0, y0 = np.maximum(np.floor(seed-[width,height]).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(seed+[width,height]).astype(int), [w,h])
    if min(x1-x0, y1-y0) < 12:
        return None
    patch = np.ascontiguousarray(rgb[y0:y1, x0:x1])
    Y, X = np.indices(patch.shape[:2])
    X, Y = X+x0-seed[0], Y+y0-seed[1]
    radius = np.square(X/width)+np.square(Y/height)
    core = X**2+Y**2 <= max(2.,.045*length)**2
    if not np.any(core):
        return None
    mask = np.full(patch.shape[:2], cv2.GC_PR_BGD, np.uint8)
    mask[radius < .48] = cv2.GC_PR_FGD
    mask[radius >= .95] = cv2.GC_BGD
    mask[core] = cv2.GC_FGD
    try:
        cv2.grabCut(patch, mask, None, np.zeros((1,65)), np.zeros((1,65)), 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask % 2).astype(np.uint8))
    if n < 2:
        return None
    label = int(np.bincount(lab[core]).argmax())
    if not label:
        return None
    area = stats[label,cv2.CC_STAT_AREA]
    if not .06*length**2 < area < .95*length**2:
        return None
    local = lab == label
    if np.mean(radius[local]>.9) > .07:
        return None
    out = np.zeros((h,w), bool)
    out[y0:y1,x0:x1] = local
    return out


def _head_from_rgb(view):
    """Find two similar end pieces joined by a dark, world-vertical mast."""
    rgb = view.rgb
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lines, _, _, _ = cv2.createLineSegmentDetector().detect(gray)
    if lines is None:
        return None
    axis = np.array([0.,0.,1.]) @ view.rotation
    if abs(axis[2]) < .02:
        return None
    vertical = view.principal + axis[:2]*[1.,-1.]*view.focal/(-axis[2])
    rows, cols = gray.shape
    segments = []
    for line in lines[:,0]:
        top, foot = sorted(line.reshape(2,2), key=lambda q:q[1])
        direction = foot-top
        length = np.linalg.norm(direction)
        if foot[1]-top[1] < .06*rows or length > .5*rows:
            continue
        direction /= length
        normal = np.array([-direction[1], direction[0]])
        to_vanishing = vertical - (top+foot)/2.
        if abs(_cross2(direction,to_vanishing)) > .09*np.linalg.norm(to_vanishing):
            continue
        mid = top + np.linspace(.20,.80,9)[:,None] * (foot-top)
        half = max(2.,length*.055)
        mid = np.stack([mid + offset*half*normal for offset in (-3.,-1.,1.,3.)])
        pix = np.rint(mid).astype(int)
        if np.any(pix<0) or np.any(pix[:,:,0]>=cols) or np.any(pix[:,:,1]>=rows):
            continue
        tones = np.median(gray[pix[:,:,1],pix[:,:,0]],axis=1)
        dark_side = 1 if tones[2] < tones[1] else -1
        dark = min(tones[1:3])
        contrast = np.mean(tones[[0,3]]) - dark
        if contrast < 18 or dark > .72*np.mean(tones[[0,3]]):
            continue
        off = dark_side*half*normal
        segments.append((contrast*length, top+off, foot+off, direction, length))
    best = None
    lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(float)
    for strength, top, foot, direction, length in sorted(segments,key=lambda v:-v[0])[:12]:
        crown = _material_lobe(rgb, top, -direction, length)
        if crown is None:
            continue
        base = _material_lobe(rgb, foot, direction, length)
        if base is None:
            continue
        a,b = lab[crown],lab[base]
        colour_gap = np.linalg.norm((np.median(a,axis=0)-np.median(b,axis=0))*[.4,1.,1.])
        area_ratio = crown.sum()/base.sum()
        if colour_gap > 35 or not .28 < area_ratio < 3:
            continue
        score = strength/(1+colour_gap/12+abs(np.log(area_ratio)))
        if best is None or score>best[0]:
            best = (score, (crown,base,foot))
    return None if best is None else best[1]


def capture_view(ctx, camera, stand_masks=None):
    """Copy the image and optical transform together, before issuing the next action."""
    if camera not in ctx.vision:
        return None
    frame = ctx.vision[camera]
    rgb = np.ascontiguousarray(frame['color'][..., :3], dtype=np.uint8).copy()
    h, w = rgb.shape[:2]
    origin, rotation, fx, fy = ctx.perception.camera_geometry(camera, ctx.state, rgb.shape[:2])
    if (not np.isfinite(origin).all() or not np.isfinite(rotation).all() or
            not np.isfinite([fx,fy]).all() or min(fx,fy)<=0):
        return None
    if stand_masks is None:
        try:
            from coap.tasks.hang_axis_r31_joint_model import proposer
            stand_masks = proposer().detect(rgb, prompt='headphone stand')['proposals']
        except (ImportError, RuntimeError, ValueError, KeyError, OSError):
            stand_masks = []
    masks = []
    for item in stand_masks:
        mask = np.asarray(item['mask'] if isinstance(item, dict) else item, bool).squeeze()
        if mask.shape == (h, w) and 60 < mask.sum() < .75*h*w:
            masks.append(mask)
    view = View(camera, rgb, np.asarray(origin, float).copy(), np.asarray(rotation, float).copy(),
                np.array([fx, fy]), np.array([w, h]) / 2., [], float(ctx.table_z))
    if camera == 'cam_head':
        # A prompt can return hundreds of proposals including the robot. Identify
        # the mast and both material-matched end pieces from this image first.
        parts = _head_from_rgb(view)
        if parts is not None:
            view.support, view.base, view.mast_foot = parts
        else:
            validated = []
            gray = cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
            lab = cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
            for mask in masks:
                pieces = _head_parts(mask)
                if pieces is None:
                    continue
                crown,base,foot = pieces
                if foot is None:
                    continue
                neck = mask & ~(crown|base)
                if neck.sum()<8:
                    continue
                rows = np.flatnonzero(np.any(neck,axis=1))
                top, bottom = np.quantile(rows,[.2,.8])
                centers = []
                for row in rows[(rows>=top)&(rows<=bottom)]:
                    centers.append((np.median(np.flatnonzero(neck[row])),row))
                if len(centers)<4:
                    continue
                xy = np.asarray(centers)
                ray = view.rays(xy)
                # A vertical shaft projects into a plane containing the camera
                # and the world vertical, hence its horizontal bearing is constant.
                bearing = np.unwrap(np.arctan2(ray[:,1],ray[:,0]))
                if np.ptp(bearing)>.025:
                    continue
                crown_lab = np.median(lab[crown],axis=0)
                base_lab = np.median(lab[base],axis=0)
                gap = np.linalg.norm((crown_lab-base_lab)*[.4,1.,1.])
                contrast = min(np.median(gray[crown]),np.median(gray[base]))-np.median(gray[neck])
                if gap<24 and contrast>28:
                    validated.append((contrast/(1+gap),pieces))
            if validated:
                view.support,view.base,view.mast_foot = max(validated,key=lambda v:v[0])[1]
        if view.support is not None:
            _refine_head(view, masks)
    else:
        # Keep compact outlines; membership is tested against a predicted image
        # region later, independently for each proposal.
        for mask in masks:
            item = _contour(mask)
            if item is not None:
                view.masks.append(item[0])
    return view


def aim_point(head, table_z):
    """Aim at the support ray at the distance of the visually located foot."""
    if head.support is None or head.base is None:
        return None
    base = head.at_height(np.median(_pixels(head.base), axis=0), table_z)[0]
    ray = head.rays(np.mean(_pixels(head.support), axis=0))[0]
    scale = (base[:2] - head.origin[:2]) @ ray[:2] / (ray[:2] @ ray[:2])
    if scale <= 0 or not np.isfinite(scale):
        return None
    return head.origin + scale * ray


def _contour(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    moments = cv2.moments(hull)
    if moments['m00'] < 40:
        return None
    return hull.reshape(-1, 2), np.array([moments['m10'], moments['m01']]) / moments['m00']


def _material_distance(rgb, colours):
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    samples = colours[np.argsort(colours[:,0])]
    # Learn the wood's chroma under the current lighting. Restrict the lower
    # luminance tail so a black shaft cannot connect the base and support.
    samples = samples[int(.12*len(samples)):]
    groups = np.array_split(samples,5)
    scale = np.maximum(np.array([12.,3.,3.]), .65*np.percentile(abs(samples-np.median(samples,axis=0)),75,axis=0))
    distance = np.full(lab.shape[:2],np.inf)
    for group in groups:
        delta = (lab-np.median(group,axis=0))/scale
        distance = np.minimum(distance, np.sum(delta*delta,axis=2))
    light_floor = .24*np.median(samples[:,0])
    distance[lab[:,:,0]<light_floor] = np.inf
    return distance


def _local_material(view, colors, rect, seeds, proposal_outlines):
    H,W = view.rgb.shape[:2]
    x0,y0 = np.maximum(np.floor(rect[:2]).astype(int),0)
    x1,y1 = np.minimum(np.ceil(rect[2:]).astype(int),[W,H])
    if min(x1-x0,y1-y0)<9:
        return []
    patch=view.rgb[y0:y1,x0:x1]
    offset=np.array([x0,y0],int)
    seeds=np.asarray(seeds)-offset
    distance=_material_distance(patch,colors)
    shapes=[np.ones(patch.shape[:2],bool)]
    for outline in proposal_outlines:
        x,y,w,h=cv2.boundingRect(outline)
        if x>=x1 or y>=y1 or x+w<=x0 or y+h<=y0:
            continue
        if cv2.contourArea(outline)>2.5*distance.size:
            continue
        shape=np.zeros(patch.shape[:2],np.uint8)
        cv2.fillConvexPoly(shape,outline.astype(np.int32)-offset.astype(np.int32),1)
        shapes.append(shape.astype(bool))
    candidates=[]
    for shape in shapes:
        for cutoff in (2.2,6.,13.):
            mask=np.uint8((distance<cutoff)&shape)
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
            outlines,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            for outline in outlines:
                area=cv2.contourArea(outline)
                if area<65 or area>.72*distance.size:
                    continue
                x,y,w,h=cv2.boundingRect(outline)
                if min(x,y)<1 or x+w>=mask.shape[1] or y+h>=mask.shape[0] or min(w,h)<6:
                    continue
                hull=cv2.convexHull(outline).reshape(-1,2)
                if area<.53*cv2.contourArea(hull):
                    continue
                mom=cv2.moments(hull)
                if mom['m00']<=0:
                    continue
                ctr=np.array([mom['m10'],mom['m01']])/mom['m00']
                if min(np.linalg.norm(seeds-ctr,axis=1))>.67*max(w,h):
                    continue
                ctr=ctr+offset
                if any(np.linalg.norm(ctr-c[1])<2 and .90<area/c[2]<1.10 for c in candidates):
                    continue
                candidates.append((hull.astype(np.int32)+offset.astype(np.int32),ctr,area))
    return candidates


def _colours(head):
    lab=cv2.cvtColor(head.rgb,cv2.COLOR_RGB2LAB)
    return np.vstack((lab[head.base],lab[head.support])).astype(float)


def _refine_head(head, masks):
    """Recover both lit and shaded faces around the RGB-confirmed saddle."""
    raw=head.support
    y,x=np.nonzero(raw)
    x0,x1=float(x.min()),float(x.max())
    y0,y1=float(y.min()),float(y.max())
    extent=max(x1-x0,y1-y0)
    center=np.median(np.column_stack((x,y)),axis=0)
    candidates=[]
    for mask in masks:
        if (mask&raw).sum()<.35*raw.sum() or mask.sum()>7*(head.base.sum()+raw.sum()):
            continue
        parts=_head_parts(mask)
        if parts is not None and (parts[1]&head.base).sum()>.42*head.base.sum():
            outline=_contour(parts[0])
            if outline is not None:
                candidates.append((outline[0],outline[1],float(parts[0].sum())))
    rect=(x0-.5*extent,y0-.68*extent,x1+.5*extent,y1+.42*extent)
    candidates+=_local_material(head,_colours(head),rect,[center],[])
    if not candidates:
        return
    rawarea=raw.sum()
    best=None
    for poly,_,_ in candidates:
        mask=np.zeros(raw.shape,np.uint8)
        cv2.fillConvexPoly(mask,poly,1)
        region=mask.astype(bool)
        common=(region&raw).sum()
        ratio=region.sum()/rawarea
        if common<.40*rawarea or not .48<ratio<3.0:
            continue
        # Prefer contiguous upper material over a partial front face. Keep the
        # attached shaft out by penalizing projections below the original lobe.
        score=common/rawarea+.23*min(ratio,1.9)-.5*np.mean(np.nonzero(region)[0]>y1)
        if best is None or score>best[0]:
            best=(score,region)
    if best is not None:
        head.support=best[1]


def _appearance_components(head,view,aim):
    poly,_=_contour(head.support)
    flat=head.at_height(poly,aim[2])
    span=np.linalg.norm(np.ptp(flat[:,:2],axis=0))
    seeds=[]; outlines=[]
    for z in aim[2]+span*np.array([-.50,0.,.50]):
        q,depth=view.pixels(head.at_height(poly,z))
        if np.all(depth>0):
            outlines.append(q);seeds.append(np.mean(q,axis=0))
    if not seeds:
        return []
    all_points=np.vstack(outlines)
    side=max(np.linalg.norm(np.ptp(q,axis=0)) for q in outlines)
    a=np.min(all_points,axis=0)-.40*side
    b=np.max(all_points,axis=0)+.40*side
    return _local_material(view,_colours(head),(*a,*b),seeds,view.masks)


def _polygon_heading(points):
    poly = cv2.convexHull(np.asarray(points[:, :2], np.float32))
    _, (a, b), angle = cv2.minAreaRect(poly)
    if min(a,b) <= 0. or max(a,b) < 1.12*min(a,b):
        return None
    return np.deg2rad(angle if a >= b else angle+90.)


def _hypothesis(head, wrist, head_poly, wrist_poly, h_uv, w_uv, aim):
    r1, r2 = head.rays(h_uv)[0], wrist.rays(w_uv)[0]
    r1 /= np.linalg.norm(r1)
    r2 /= np.linalg.norm(r2)
    if np.linalg.norm(np.cross(r1, r2)) < .075:
        return None
    d = np.linalg.lstsq(np.column_stack((r1, -r2)), wrist.origin-head.origin, rcond=None)[0]
    if min(d) <= 0.:
        return None
    a, b = head.origin + d[0]*r1, wrist.origin+d[1]*r2
    center = .5*(a+b)
    if not head.table < center[2] < head.origin[2] or not np.isfinite(center).all():
        return None
    footprint = head.at_height(head_poly, center[2])
    if not np.isfinite(footprint).all():
        return None
    extent = np.linalg.norm(np.ptp(footprint[:, :2], axis=0))
    if extent < .015 or np.linalg.norm(a-b) > .38*extent:
        return None
    if np.linalg.norm(center-aim) > 1.15*extent:
        return None
    hull1 = cv2.convexHull(footprint[:, :2].astype(np.float32))
    world_poly = wrist.at_height(wrist_poly,center[2])
    if not np.isfinite(world_poly).all():
        return None
    hull2 = cv2.convexHull(world_poly[:,:2].astype(np.float32))
    a1, a2 = cv2.contourArea(hull1),cv2.contourArea(hull2)
    overlap, intersection = cv2.intersectConvexConvex(hull1, hull2)
    if intersection is None or min(a1,a2) <= 1.e-7:
        return None
    overlap = min(float(overlap), a1, a2)
    iou = overlap / (a1+a2-overlap)
    if iou < .28:
        return None
    return dict(center=center, extent=extent, score=float(iou), wrist=wrist, polygon=wrist_poly)


def _fit_crown(head, head_poly, hypotheses, yaw):
    """Fit an extruded, arched support to the measured outlines at every camera.

    Its dimensions, height, curvature and pose are unknown. Comparing directional
    contour extrema avoids treating viewpoint-dependent silhouette centroids as
    the same physical point, or equating the top of the visual hull with contact.
    """
    first = hypotheses[0]
    extent = first['extent']
    near = first['center']
    theta = np.linspace(0., 2*np.pi, 32, endpoint=False)
    normals = np.column_stack((np.cos(theta), np.sin(theta)))
    views = [(head,head_poly)] + [(h['wrist'],h['polygon']) for h in hypotheses]
    observations = []
    for view, outline in views:
        radial = np.max(np.einsum("ij,kj->ik",outline,normals),axis=0)
        scale = max(1.,np.linalg.norm(np.ptp(outline, axis=0)))
        observations.append((view, radial, scale))
    u = np.tile(np.linspace(-1.,1.,25),2)
    v = np.repeat([-1.,1.],25)
    vertices = np.column_stack((u,v))

    def geometry(p):
        center = near + extent * p[:3]
        angle = yaw+p[7]
        A = extent * np.array([[np.cos(angle),-np.sin(angle)],
                               [np.sin(angle), np.cos(angle)]])
        xy = center[:2]+np.einsum("ij,kj->ik",vertices*[p[3],p[4]],A)
        parabola = np.square(u)
        roof = center[2] - extent*p[5]*parabola
        floor = np.full_like(roof,center[2]-extent*(p[5]+p[6]))
        return np.r_[np.column_stack((xy,roof)), np.column_stack((xy,floor))]

    def residual(p):
        xyz = geometry(p)
        result = []
        for view,radial,scale in observations:
            pixel, _ = view.pixels(xyz)
            result.extend((np.max(np.einsum("ij,kj->ik",pixel,normals),axis=0)-radial)/scale)
        # A long edge is also measured on the stand's base.
        result.append(.08*p[7])
        return np.asarray(result)
    # Fit an arch along the base's long axis. A flat top remains possible.
    fit = least_squares(residual, [0,0,.04,.39,.22,.08,.045,0],
                        bounds=([-.65,-.65,-.45,.055,.04,0.,.001,-.45],
                                              [.65,.65,.65,.85,.8,.65,.5,.45]),
                        loss='soft_l1',f_scale=.018,max_nfev=60)
    error = float(np.sqrt(np.mean(np.square(residual(fit.x)))))
    if error > .105 or not np.isfinite(fit.x).all():
        return None
    return near+extent*fit.x[:3], yaw+fit.x[7], error


def _surface_gaps(head, hypotheses, center):
    """Quantify silhouette uncertainty at the fitted, potentially occluded crown."""
    views=[(head,head.support.astype(np.uint8))]
    for hyp in hypotheses:
        view=hyp['wrist']
        silhouette=np.zeros(view.rgb.shape[:2],np.uint8)
        cv2.fillPoly(silhouette,[hyp['polygon'].astype(np.int32)],1)
        views.append((view,silhouette))
    gaps=[]
    for view,mask in views:
        x,y,w,h=cv2.boundingRect(mask)
        material=_material_distance(view.rgb[y:y+h,x:x+w],_colours(head)) < 13.
        region=mask[y:y+h,x:x+w].astype(bool)&material
        q,depth=view.pixels(center[None,:])
        u,v=np.rint(q[0]).astype(int)-[x,y]
        if depth[0]<=0 or not 0<=u<w or not 0<=v<h or not np.any(region):
            return None
        gap=float(cv2.distanceTransform((~region).astype(np.uint8),cv2.DIST_L2,5)[v,u])
        # Small discrepancies arise at concave, shaded edges. Moving the
        # physical crown to match these pixels would distort the 3-D fit.
        if gap>max(2.,.12*np.hypot(w,h)):
            return None
        gaps.append(round(gap,2))
    return gaps


def _mast_position(views, base_xy, center, span):
    """Locate the stationary upright by its vertical dark strip in multiple views."""
    off = np.linspace(-.65*span, .65*span, 49)
    xx, yy = np.meshgrid(off+base_xy[0],off+base_xy[1])
    xy = np.column_stack((xx.ravel(),yy.ravel()))
    heights = views[0].table+(center[2]-views[0].table)*np.linspace(.24,.67,8)
    strengths = []
    bearings = []
    for view in views:
        direction = base_xy-view.origin[:2]
        norm = np.linalg.norm(direction)
        if norm < .02:
            continue
        normal = np.array([-direction[1],direction[0]])/norm
        points = np.zeros((len(xy),len(heights),3))
        points[:,:,:2] = xy[:,None,:]
        points[:,:,2] = heights
        strip = []
        valid = np.ones(points.shape[:2],bool)
        gray = cv2.cvtColor(view.rgb,cv2.COLOR_RGB2GRAY)
        H,W = gray.shape
        for distance in (-.10,0,.10):
            xyz = points.copy()
            xyz[:,:,:2] += distance*span*normal
            uv,depth = view.pixels(xyz.reshape(-1,3))
            px = np.rint(uv).astype(int)
            ok = (depth>0)&(px[:,0]>=0)&(px[:,0]<W)&(px[:,1]>=0)&(px[:,1]<H)
            valid &= ok.reshape(valid.shape)
            strip.append(gray[px[:,1].clip(0,H-1),px[:,0].clip(0,W-1)].reshape(valid.shape).astype(float))
        contrast = np.minimum(strip[0],strip[2])-strip[1]
        strength = np.median(np.where(valid,contrast,0), axis=1)
        strengths.append(strength)
        bearings.append(direction/norm)
    if len(strengths)<2:
        return None
    score = np.full(len(xy), -np.inf)
    for i in range(1,len(strengths)):
        if abs(_cross2(bearings[0],bearings[i]))<.15:
            continue
        score = np.maximum(score, np.minimum(strengths[0],strengths[i]))
    best = score.max()
    if best<12:
        return None
    # Every accepted point saw both flanks brighter than its centre.
    selected = xy[score >= .86*best]
    if np.linalg.norm(np.ptp(selected,axis=0)) > .35*span:
        return None
    return np.median(selected,axis=0)


def estimate_stand(views):
    """Estimate a support point and a directed planar stand frame from RGB silhouettes."""
    head = next((v for v in views if v.camera=='cam_head' and v.support is not None), None)
    if head is None:
        return None
    aim = aim_point(head, head.table)
    h = _contour(head.support)
    if aim is None or h is None:
        return None
    hypotheses = []
    for wrist in views:
        if wrist.camera=='cam_head' or np.linalg.norm(wrist.origin-head.origin)<.025:
            continue
        approximate, depth = wrist.pixels(aim[None,:])
        H, W = wrist.rgb.shape[:2]
        if depth[0] <= 0 or any(approximate[0] < [-.3*W,-.3*H]) or any(approximate[0] > [1.3*W,1.3*H]):
            continue
        for poly, uv, _ in _appearance_components(head, wrist, aim):
            x, y, w, h_box = cv2.boundingRect(poly)
            if x < 1 or y < 1 or x+w >= W or y+h_box >= H:
                continue
            hyp = _hypothesis(head, wrist, h[0], poly, h[1], uv, aim)
            if hyp is not None:
                hypotheses.append(hyp)
    if not hypotheses:
        return None
    hypotheses.sort(key=lambda h: -h['score'])
    best = hypotheses[0]
    group = [best]
    for hyp in hypotheses[1:]:
        if any(np.linalg.norm(hyp['wrist'].origin-item['wrist'].origin)<.02 for item in group):
            continue
        if np.linalg.norm(hyp['center']-best['center']) < .3*best['extent']:
            group.append(hyp)
    base_points = head.at_height(_pixels(head.base)[::3], head.table)
    base_center = np.median(base_points[:,:2],axis=0)
    yaw = _polygon_heading(base_points)
    if yaw is None:
        return None
    result = _fit_crown(head, h[0], group, yaw)
    if result is None:
        return None
    center, yaw, error = result
    gaps = _surface_gaps(head,group,center)
    if gaps is None:
        return None
    # The upright attaches at the back of the base. Use it to disambiguate the
    # two signs of the long, horizontal edge without an expected world bearing.
    forward = np.array([-np.sin(yaw), np.cos(yaw)])
    span = float(np.linalg.norm(np.ptp(base_points[:,:2],axis=0)))
    mast = _mast_position([head]+[v for v in views if v.camera!='cam_head'], base_center, center, span)
    if mast is None:
        return None
    back = mast-base_center
    if abs(forward @ back) < .055 * span:
        return None
    if forward @ back < 0:
        yaw += np.pi
    yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
    return dict(x=float(center[0]), y=float(center[1]), z=float(center[2]), yaw=yaw,
                source='head_wrist_rgb_crown_fit', overlap=best['score'], outline_rms=error,
                mast_xy=mast.tolist(), surface_gaps_px=gaps,
                cameras=[head.camera]+[h['wrist'].camera for h in group])
