"""Public robot-only geometry derived from the loaded URDF and collision assets."""
from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from .gripper_geometry import finger_segments
from .kinematics import GRASP_SITE, GRASP_SITE_URDF, T_GRASP_FROM_NATIVE, T_NATIVE_FROM_GRASP


def origin(element):
    result = np.eye(4)
    if element is not None:
        result[:3, 3] = np.fromstring(element.get("xyz", "0 0 0"), sep=" ")
        result[:3, :3] = Rotation.from_euler("xyz", np.fromstring(element.get("rpy", "0 0 0"), sep=" ")).as_matrix()
    return result


def _visual_proxy(visual, folder, hashes):
    geometry = visual.find("geometry")
    asset = geometry.find("mesh")
    if asset is not None:
        source = asset.attrib["filename"]
        path = (folder / source).resolve()
        if source not in hashes:
            hashes[source] = hashlib.sha256(path.read_bytes()).hexdigest()
        loaded = trimesh.load(path, process=False)
        mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
        mesh.apply_scale(np.fromstring(asset.get("scale", "1 1 1"), sep=" "))
    elif (box := geometry.find("box")) is not None:
        mesh = trimesh.creation.box(extents=np.fromstring(box.attrib["size"], sep=" "))
    elif (cylinder := geometry.find("cylinder")) is not None:
        mesh = trimesh.creation.cylinder(radius=float(cylinder.attrib["radius"]), height=float(cylinder.attrib["length"]))
    elif (sphere := geometry.find("sphere")) is not None:
        mesh = trimesh.creation.icosphere(radius=float(sphere.attrib["radius"]))
    else:
        raise ValueError("Unsupported URDF visual geometry")
    mesh.apply_transform(origin(visual.find("origin")))
    # Weld nearby CAD vertices without spanning concavities such as the wrist cutout.
    # Keep imported mesh snap distances below 0.43 mm; retain 0.50 mm for analytic primitives.
    pitch = 0.00049 if asset is not None else 0.0005
    grid, inverse = np.unique(np.rint(mesh.vertices / pitch).astype(np.int32),
                              axis=0, return_inverse=True)
    triangles = inverse.ravel()[mesh.faces]
    i, j, k = triangles.T
    triangles = triangles[(i != j) & (j != k) & (k != i)]
    if not len(triangles):
        return {"vertices": mesh.vertices.tolist(), "triangles": mesh.faces.tolist()}
    _, indices = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    return {"vertices": (grid * pitch).round(6).tolist(), "triangles": triangles[indices].tolist()}


def load_robot_geometry(urdf, *, collision_meshes=None):
    """Export convex collision proxies and exact distal pad triangles separately."""
    path = Path(urdf).resolve()
    root = ET.parse(path).getroot()
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest(),
              GRASP_SITE_URDF.name: hashlib.sha256(GRASP_SITE_URDF.read_bytes()).hexdigest()}
    geometries, pads, bounds = [], {}, {}
    finger_surfaces = {}
    for link in root.findall("link"):
        name = link.get("name")
        for collider in link.findall("collision"):
            asset = collider.find("geometry/mesh")
            if asset is None:
                raise ValueError(f"Unsupported X5 collision geometry: {name}")
            filename = asset.get("filename")
            mesh_path = (path.parent / filename).resolve()
            hashes[filename] = hashlib.sha256(mesh_path.read_bytes()).hexdigest()
            mesh = trimesh.load_mesh(mesh_path, process=True)
            mesh.apply_scale(np.fromstring(asset.get("scale", "1 1 1"), sep=" "))
            mesh.apply_transform(origin(collider.find("origin")))
            if name in {"link7", "link8"}:
                triangles = finger_surfaces[name] = np.asarray(mesh.triangles)
                # Audited X5 distal planar pads, excluding the recessed pocket.
                selected = ((triangles[:, :, 0].min(axis=1) > .03)
                            & (np.abs(mesh.face_normals[:, 1]) > .99)
                            & (np.abs(np.abs(triangles[:, 0, 1]) - .024494417) < 1e-7))
                pad = triangles[selected]
                if not len(pad):
                    raise ValueError(f"X5 distal pad not found: {name}")
                areas = mesh.area_faces[selected]
                pads[name] = {"triangles": pad.tolist(), "area_m2": float(areas.sum()),
                              "centroid": np.average(pad.mean(axis=1), axis=0, weights=areas).tolist()}
            if collision_meshes is not None:
                collision_meshes.append((np.asarray(mesh.vertices), np.asarray(mesh.faces)))
            bounds[name] = mesh.bounds.tolist()
            hull = mesh.convex_hull
            geometries.append({"link": name, "source_asset": filename,
                               "vertices": hull.vertices.tolist(), "triangles": hull.faces.tolist()})
    optical = []
    for link in root.findall("link"):
        name = link.attrib["name"]
        visuals = link.findall("visual")
        if visuals:
            optical.extend(dict(link=name, **_visual_proxy(v, path.parent, hashes)) for v in visuals)
        else:
            optical.extend(g for g in geometries if g["link"] == name)
    joints = []
    for joint in root.findall("joint"):
        axis, limits = joint.find("axis"), joint.find("limit")
        joints.append({"name": joint.get("name"), "type": joint.get("type"),
                       "parent": joint.find("parent").get("link"), "child": joint.find("child").get("link"),
                       "T_parent_from_joint": origin(joint.find("origin")).tolist(),
                       "axis": np.fromstring(axis.get("xyz"), sep=" ").tolist() if axis is not None else None,
                       "limits": {key: float(value) for key, value in limits.attrib.items()} if limits is not None else {}})
    frames = {j["child"]: j["T_parent_from_joint"] for j in joints}
    for part in geometries:
        name = part["link"]
        if name in finger_surfaces:
            # Clip the actual STL before convexification bridges the recessed surfaces.
            frame = T_GRASP_FROM_NATIVE @ frames[name]
            part["site_segments_m"] = finger_segments(finger_surfaces[name], frame)
    return {"schema_version": 1, "robot": "RoboDojo dual X5", "units": "meters/radians",
            "asset_sha256": hashes, "joints": joints, "collision_geometry": geometries,
            "visual_geometry": optical,
            "collision_approximation": "Convex hull per URDF collision mesh; not a collision checking service",
            "links_without_collision_geometry": [link.get("name") for link in root.findall("link") if link.find("collision") is None],
            "grasp_site": {"name": GRASP_SITE, "parent": "link6", "T_parent_from_site": T_NATIVE_FROM_GRASP.tolist(),
                           "approach_axis": "+X", "closing_axis": "+/-Y"},
            "pads": pads, "link_local_bounds_m": bounds}
