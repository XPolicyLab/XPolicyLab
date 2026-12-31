"""Project the public robot collision meshes and fitted object components."""
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.spatial import ConvexHull
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from .fit import TEMPLATES,vertices
from .store import wrist


def _resolve_raster_library() -> Path:
    primary = Path(sys.prefix) / "lib" / "twin-raster.so"
    if primary.exists():
        return primary
    src = Path(__file__).with_name("raster.c")
    if not src.exists():
        return primary
    digest = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "twin-rua"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"twin-raster-{digest}.so"
    if not cached.exists():
        tmp = cache_dir / f"twin-raster-{digest}.{os.getpid()}.tmp.so"
        try:
            subprocess.check_call(
                ["cc", "-x", "c", "-std=c99", "-O3", "-shared", "-fPIC", str(src), "-lm", "-o", str(tmp)]
            )
            os.replace(tmp, cached)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return cached


@lru_cache
def renderer():
    lib=ctypes.CDLL(str(_resolve_raster_library()))
    lib.render.argtypes=[np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS'),
        np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS'),ctypes.c_int,ctypes.c_int,ctypes.c_int,
        np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')]
    lib.render.restype=None
    return lib

def draw(depth,mesh,camera):
    xyz,faces=mesh
    t=np.asarray(camera['T_world_from_optical'])
    uvz=((xyz-t[:3,3])@t[:3,:3])@np.asarray(camera['intrinsic_K']).T
    renderer().render(np.ascontiguousarray(uvz),faces,len(faces),*depth.shape,depth)

@lru_cache
def parts(family):
    parts=TEMPLATES[family]['parts'] if family in TEMPLATES else [vertices(family)]
    return [(p,np.ascontiguousarray(ConvexHull(p).simplices,dtype=np.int32)) for p in map(np.asarray,parts)]

_last_surfaces = {}


def _link_surfaces(model, *, visual=True):
    source = model.get('visual_geometry') if visual else None
    if source is None:
        source = model['collision_geometry']
    previous, arrays = _last_surfaces.get(visual, (None, ()))
    if source is not previous:
        arrays = tuple((g['link'], np.asarray(g['vertices'], dtype=float),
                        np.ascontiguousarray(g['triangles'], dtype=np.int32)) for g in source)
        _last_surfaces[visual] = source, arrays
    return arrays


def _prismatic_offsets(arm, description, model):
    hand = description['hand']['contact_geometry']
    opening = arm.get('gripper_opening_m')
    if opening is None:
        opening = arm.get('gripper_applied_target_opening_m')
    if opening is None:
        opening = arm.get('gripper_target_opening_m')
    if opening is None:
        opening = hand['reference_opening_m']
    total = float(opening - hand['reference_opening_m'])
    prismatic = [j for j in model['joints'] if j['type'] == 'prismatic']
    if len(prismatic) == 2 and model.get('visual_geometry') and 'gripper' in arm:
        g = arm.get('gripper')
        lim0 = prismatic[0].get('limits') or {}
        lim1 = prismatic[1].get('limits') or {}
        if (g is not None and np.isfinite(g)
                and 'lower' in lim0 and 'upper' in lim0
                and 'lower' in lim1 and 'upper' in lim1):
            lo0, hi0 = float(lim0['lower']), float(lim0['upper'])
            lo1, hi1 = float(lim1['lower']), float(lim1['upper'])
            if hi0 > lo0 and hi1 > lo1:
                q0 = float(np.clip(lo0 + float(g) * (hi0 - lo0), lo0, hi0))
                q1 = float(np.clip(total - q0, lo1 - .005, hi1 + .005))
                q0 = float(total - q1)
                return {id(prismatic[0]): q0, id(prismatic[1]): q1}
    half = total / 2.
    return {id(j): half for j in prismatic}


def robot_meshes(arms,descriptor, *, visual=False):
    for side,arm in arms.items():
        description=descriptor['arms'][side]
        model=descriptor['models'][description['model_id']]
        transforms={'base_link':np.array(arm['T_world_from_root'])}
        prismatic_offsets = None
        for j in model['joints']:
            t=transforms[j['parent']]@j['T_parent_from_joint']
            if j['type']=='revolute':
                a=np.array(j['axis'])*arm['joints'][int(j['name'][5:])-1]
                t[:3,:3]=t[:3,:3]@Rotation.from_rotvec(a).as_matrix()
            elif j['type']=='prismatic':
                if prismatic_offsets is None:
                    prismatic_offsets = _prismatic_offsets(arm, description, model)
                offset = prismatic_offsets[id(j)]
                t[:3,3]+=t[:3,:3]@(offset*np.array(j['axis']))
            transforms[j['child']]=t
        for link, vertices_arr, triangles in _link_surfaces(model, visual=visual):
            if link not in transforms:
                continue
            t = transforms[link]
            yield vertices_arr @ t[:3,:3].T + t[:3,3], triangles


def robot_depth(camera, meshes):
    depth = np.full(camera['image_size'], np.inf, np.float32)
    for mesh in meshes:
        draw(depth, mesh, camera)
    return depth


def optical_mask(camera, meshes):
    """Rasterize the visual silhouette, omitting faces wholly outside a clip plane."""
    height, width = camera['image_size']
    depth = np.full((height, width), np.inf, np.float32)
    pose = np.asarray(camera['T_world_from_optical'])
    intrinsic = np.asarray(camera['intrinsic_K'])
    for vertices_arr, faces in meshes:
        uvz = ((vertices_arr - pose[:3, 3]) @ pose[:3, :3]) @ intrinsic.T
        x, y, z = uvz.T
        eps = 1.e-8
        outside = (z < .001 - eps).astype(np.uint8)
        for bit, beyond in enumerate((x < -eps, y < -eps, x > (width - 1) * z + eps,
                                      y > (height - 1) * z + eps), 1):
            outside |= beyond.astype(np.uint8) << bit
        if not len(faces) or (outside[0] and np.bitwise_and.reduce(outside)):
            continue
        if outside.any():
            a, b, c = faces.T
            faces = faces[(outside[a] & outside[b] & outside[c]) == 0]
        if len(faces):
            renderer().render(np.ascontiguousarray(uvz), faces, len(faces), height, width, depth)
    return np.isfinite(depth)


def foreground_masks(frame, descriptor):
    """Robot appearance for RGB evidence, separate from the metric occlusion model."""
    if '_robot_visual_masks' not in frame:
        if not any(model.get('visual_geometry') for model in descriptor.get('models', {}).values()):
            frame['_robot_visual_masks'] = projected(frame, {}, descriptor)[1]
            return frame['_robot_visual_masks']
        public = frame['public']
        meshes = list(robot_meshes(public['arms'], descriptor, visual=True))
        frame['_robot_visual_masks'] = {
            name: optical_mask(camera, meshes) for name, camera in public['cameras'].items()
        }
    return frame['_robot_visual_masks']

def in_frame_fraction(meshes,camera):
    """Estimate clipping of a union of convex components, including wrist close-ups."""
    t=np.asarray(camera['T_world_from_optical'])
    K=np.asarray(camera['intrinsic_K'])
    h,w=camera['image_size']
    polys=[]
    for xyz,faces in meshes:
        points=(xyz-t[:3,3])@t[:3,:3]
        front=points[:,2]>=.001
        if not front.any():continue
        clipped=points[front]
        if not front.all():
            edge=faces[:,[0,1,1,2,2,0]].reshape(-1,2)
            a,b=points[edge[front[edge[:,0]]!=front[edge[:,1]]]].transpose(1,0,2)
            weight=(.001-a[:,2])/(b[:,2]-a[:,2])
            clipped=np.vstack([clipped,a+weight[:,None]*(b-a)])
        uvz=clipped@K.T
        polys.append(uvz[:,:2]/uvz[:,2:])
    if not polys:return 0.
    all_uv=np.concatenate(polys)
    lo=all_uv.min(axis=0);hi=all_uv.max(axis=0)
    if np.any(hi<0) or np.any(lo>[w-1,h-1]):return 0.
    if np.all(lo>=0) and np.all(hi<=[w-1,h-1]):return 1.
    scale=min(1.,255/max(1.,max(hi-lo)))
    dims=np.maximum(1,np.ceil((hi-lo)*scale).astype(int)+1)
    img=Image.new('1',tuple(dims))
    d=ImageDraw.Draw(img)
    for uv in polys:
        if len(uv)<3:continue
        p=(uv-lo)*scale
        if np.linalg.matrix_rank(p-p.mean(axis=0))<2:continue
        d.polygon([tuple(xy) for xy in p[ConvexHull(p).vertices]],fill=1)
    mask=np.asarray(img)
    lower=np.maximum(0,np.ceil(-lo*scale).astype(int))
    upper=np.minimum(dims,np.floor((np.array([w-1,h-1])-lo)*scale).astype(int)+1)
    return float(mask[lower[1]:upper[1],lower[0]:upper[0]].sum()/max(1,mask.sum()))

def projected(f,rows,descriptor, *, visual_exclusion=False):
    from .validation import usable
    if '_robot_depth' not in f:
        robot=list(robot_meshes(f['public']['arms'],descriptor))
        f['_robot_depth']={name:robot_depth(cam,robot) for name,cam in f['public']['cameras'].items()}
    objects={}
    for uid,r in rows.items():
        if r.get('merged_into'):continue
        rot=Rotation.from_quat(r['quaternion_wxyz'],scalar_first=True)
        objects[uid]=[(rot.apply(v*r['size_m'])+r['xyz_m'],faces) for v,faces in parts(r['family'])]
    visible={}; robots={}; fractions={}
    for name,cam in f['public']['cameras'].items():
        robot_z=f['_robot_depth'][name]
        z=robot_z.copy()
        depths={}
        for uid,meshes in objects.items():
            obj=np.full_like(z,np.inf)
            for mesh in meshes:draw(obj,mesh,cam)
            depths[uid]=obj
            # Candidate or rejected geometry must not hide other physical bodies.
            if usable(rows[uid]):np.minimum(z,obj,out=z)
        robots[name]=np.isfinite(robot_z) & (robot_z<=z)
        for uid,obj in depths.items():
            full=np.isfinite(obj)
            mask=full & (obj<=z) & ~robots[name]
            visible[uid,name]=mask
            fraction=np.count_nonzero(mask)/max(np.count_nonzero(full),1)
            if fraction and (full[0].any() or full[-1].any() or full[:,0].any() or full[:,-1].any()):
                fraction*=in_frame_fraction(objects[uid],cam)
            fractions[uid,name]=fraction
    if visual_exclusion:
        robots=foreground_masks(f,descriptor)
    return visible,robots,fractions
