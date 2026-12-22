"""Intersect a calibrated RGB ray with the fitted components of a named exposure."""
import numpy as np
from scipy.spatial.transform import Rotation
from .projection import parts, robot_meshes
from .validation import usable


def nearest(mesh, origin, direction):
    vertices, faces = mesh
    a, b, c = vertices[faces].transpose(1, 0, 2)
    e, f = b-a, c-a
    p = np.cross(direction, f)
    det = np.einsum('ij,ij->i', e, p)
    inv = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det)>1e-12)
    delta = origin-a
    u = inv*np.einsum('ij,ij->i', delta, p)
    q = np.cross(delta, e)
    v = inv*(q @ direction)
    t = inv*np.einsum('ij,ij->i', f, q)
    valid = (inv!=0) & (u>=-1e-9) & (v>=-1e-9) & (u+v<=1+1e-9) & (t>1e-8)
    if not valid.any():
        return None
    i = np.argmin(np.where(valid, t, np.inf))
    normal = np.cross(e[i], f[i])
    normal /= np.linalg.norm(normal)
    if normal @ direction > 0:
        normal = -normal
    return t[i], normal


def surface(camera, pixel, name, rows, arms, robot):
    transform = np.asarray(camera['T_world_from_optical'])
    origin = transform[:3,3]
    ray = transform[:3,:3] @ np.linalg.solve(camera['intrinsic_K'], [pixel[1], pixel[0], 1.])
    ray /= np.linalg.norm(ray)
    result = dict(camera=name, point=pixel, ray_origin_m=origin.tolist(), ray_world=ray.tolist(),
                  found=False, geometry=dict(valid=False, reasons=['no_visible_template_surface']))
    best = np.inf
    for row in rows.values():
        if name not in row.get('visible_cameras', []) or not usable(row):
            continue
        rotation = Rotation.from_quat(row['quaternion_wxyz'], scalar_first=True)
        for vertices, faces in parts(row['family']):
            mesh = rotation.apply(vertices*row['size_m']) + row['xyz_m'], faces
            hit = nearest(mesh, origin, ray)
            if hit is not None and hit[0] < best:
                best, normal = hit
                selected = dict(uid=row['uid'], quality=row['quality'], xyz_m=(origin+best*ray).tolist(),
                                normal_world=normal.tolist(), visible_cameras=row['visible_cameras'])
    if np.isfinite(best):
        for mesh in robot_meshes(arms, robot):
            hit = nearest(mesh, origin, ray)
            if hit is not None and hit[0] <= best:
                result['geometry']['reasons']=['robot_occlusion']
                return result
        result.update(selected, found=True, basis='ray intersection with fitted template',
                      geometry=dict(valid=True, reasons=['model_surface_only'],scope='estimated_exterior',contact_ready=False,
                                    unobserved_features=['cavity','wall_thickness','contact_material']))
    return result
