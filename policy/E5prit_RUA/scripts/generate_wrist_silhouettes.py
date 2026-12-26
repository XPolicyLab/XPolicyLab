#!/usr/bin/env python3
"""Offline wrist-finger silhouette lookup table generator.

Offline generator that reads RoboDojo's public ARX-X5 robot description
(`X5A.urdf`), wrist camera mount configuration (`robot_config.yml`), pinhole
camera specification (`env_cfg/camera/template.py`), and binary STL finger
meshes (`link7.STL`, `link8.STL`) to rasterize per-row finger column spans
across the full prismatic jaw opening range.

Outputs a compressed `.npz` archive with schema:
- `gaps_mm`: (G,) float64 array of inter-finger face gaps in millimetres.
- `rows`:    (R,) int16 array of image row indices sampled.
- `a`:       (G, R, 2) int16 array of [col_min, col_max] for link7 (-1 if absent).
- `b`:       (G, R, 2) int16 array of [col_min, col_max] for link8 (-1 if absent).
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw

GENERATOR_VERSION = "1.0.0"

def _default_robodojo_root() -> Path:
    env_root = os.environ.get("ROBODOJO_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser()
    for parent in Path(__file__).resolve().parents:
        if (parent / "Assets/Robots/x5/X5A.urdf").is_file():
            return parent
    return Path(".")


DEFAULT_ROBODOJO_ROOT = _default_robodojo_root()
DEFAULT_URDF = DEFAULT_ROBODOJO_ROOT / "Assets/Robots/x5/X5A.urdf"
DEFAULT_ROBOT_CONFIG = DEFAULT_ROBODOJO_ROOT / "Assets/Robots/x5/robot_config.yml"
DEFAULT_CAMERA_TEMPLATE = DEFAULT_ROBODOJO_ROOT / "env_cfg/camera/template.py"
DEFAULT_OUTPUT = Path("wrist_finger_silhouettes.npz")
DEFAULT_PROVENANCE = Path("provenance.json")

_STL_RECORD_DTYPE = np.dtype(
    [("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")]
)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rot_x(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def rot_extrinsic_xyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """URDF fixed-axis RPY rotation matrix: Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    return _rot_z(yaw) @ _rot_y(pitch) @ _rot_x(roll)


def rot_intrinsic_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    """Intrinsic body-axis XYZ rotation matrix: Rx(rx) @ Ry(ry) @ Rz(rz)."""
    return _rot_x(rx) @ _rot_y(ry) @ _rot_z(rz)


def _make_transform(xyz: np.ndarray, rot: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = xyz
    return mat


def _parse_vec3(text: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
    if not text:
        return np.array(default, dtype=np.float64)
    vals = [float(tok) for tok in text.split()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 floats, got {text!r}")
    return np.array(vals, dtype=np.float64)


def parse_urdf_joint(root: ET.Element, joint_name: str) -> dict[str, Any]:
    """Extract origin, axis, and limits for a named URDF joint."""
    for elem in root.findall("joint"):
        if elem.attrib.get("name") == joint_name:
            origin = elem.find("origin")
            xyz = _parse_vec3(origin.attrib.get("xyz") if origin is not None else None)
            rpy = _parse_vec3(origin.attrib.get("rpy") if origin is not None else None)
            axis_el = elem.find("axis")
            axis = _parse_vec3(axis_el.attrib.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0))
            norm = float(np.linalg.norm(axis))
            if norm > 0.0:
                axis = axis / norm
            limit_el = elem.find("limit")
            lower = float(limit_el.attrib["lower"]) if limit_el is not None and "lower" in limit_el.attrib else 0.0
            upper = float(limit_el.attrib["upper"]) if limit_el is not None and "upper" in limit_el.attrib else 0.0
            return {
                "name": joint_name,
                "type": elem.attrib.get("type", ""),
                "xyz": xyz,
                "rpy": rpy,
                "axis": axis,
                "lower": lower,
                "upper": upper,
            }
    raise KeyError(f"URDF joint not found: {joint_name}")


def parse_urdf_link_mesh(root: ET.Element, link_name: str, urdf_dir: Path) -> Path:
    """Resolve the visual mesh path declared for a URDF link."""
    for elem in root.findall("link"):
        if elem.attrib.get("name") == link_name:
            mesh_el = elem.find("./visual/geometry/mesh")
            if mesh_el is None or "filename" not in mesh_el.attrib:
                raise ValueError(f"Link {link_name!r} has no visual mesh filename")
            raw_name = mesh_el.attrib["filename"].removeprefix("package://")
            mesh_path = Path(raw_name)
            if not mesh_path.is_absolute():
                mesh_path = urdf_dir / mesh_path
            if not mesh_path.is_file():
                raise FileNotFoundError(f"Visual mesh not found for {link_name!r}: {mesh_path}")
            return mesh_path.resolve()
    raise KeyError(f"URDF link not found: {link_name}")


def load_binary_stl(path: Path) -> np.ndarray:
    """Load triangle vertices (N, 3, 3) float64 from a binary STL mesh."""
    raw = path.read_bytes()
    if len(raw) < 84:
        raise ValueError(f"STL file too short ({len(raw)} bytes): {path}")
    num_tris = struct.unpack("<I", raw[80:84])[0]
    expected_bytes = 84 + 50 * num_tris
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unsupported or corrupt STL {path}: size={len(raw)}, expected={expected_bytes} for {num_tris} tris"
        )
    records = np.frombuffer(raw, dtype=_STL_RECORD_DTYPE, offset=84, count=num_tris)
    return records["vertices"].astype(np.float64).copy()


def _parse_robot_config_fallback(text: str) -> dict[str, Any]:
    """Minimal regex fallback for camera[0] block if PyYAML is unavailable."""
    cam_section = text.split("camera:", 1)[1] if "camera:" in text else text
    m_type = re.search(r'^\s*type:\s*["\']?([A-Za-z0-9_]+)["\']?', cam_section, re.M)
    m_link = re.search(r'^\s*link:\s*["\']?([A-Za-z0-9_]+)["\']?', cam_section, re.M)
    m_name = re.search(r'^\s*name:\s*["\']?([A-Za-z0-9_]+)["\']?', cam_section, re.M)
    m_pos = re.search(r'^\s*pos:\s*\[([^\]]+)\]', cam_section, re.M)
    m_ori = re.search(r'^\s*ori:\s*\[([^\]]+)\]', cam_section, re.M)
    if not (m_type and m_pos and m_ori):
        raise ValueError("Could not parse camera block from robot_config.yml")
    return {
        "name": m_name.group(1) if m_name else "cam_wrist",
        "link": m_link.group(1) if m_link else "camera",
        "type": m_type.group(1),
        "pos": [float(x.strip()) for x in m_pos.group(1).split(",")],
        "ori": [float(x.strip()) for x in m_ori.group(1).split(",")],
    }


def load_wrist_camera_config(robot_config_path: Path) -> dict[str, Any]:
    """Read the first wrist camera specification from RoboDojo's robot_config.yml."""
    text = robot_config_path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        cams = data.get("camera")
        if not isinstance(cams, list) or not cams:
            raise ValueError(f"No camera list in {robot_config_path}")
        cam = cams[0]
        return {
            "name": str(cam.get("name", "cam_wrist")),
            "link": str(cam.get("link", "camera")),
            "type": str(cam["type"]),
            "pos": [float(v) for v in cam["pos"]],
            "ori": [float(v) for v in cam["ori"]],
        }
    except ImportError:
        return _parse_robot_config_fallback(text)


def load_camera_template(template_path: Path, template_key: str) -> dict[str, Any]:
    """Safely read a camera dict literal from env_cfg/camera/template.py using AST."""
    tree = ast.parse(template_path.read_text(encoding="utf-8"), filename=str(template_path))
    target = template_key.upper()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name) and tgt.id.upper() == target:
                    val = ast.literal_eval(stmt.value)
                    if not isinstance(val, dict):
                        raise ValueError(f"{tgt.id} in {template_path} is not a dict")
                    return val
    raise KeyError(f"Camera template {target!r} not found in {template_path}")


def compute_intrinsics(cam_spec: dict[str, Any]) -> tuple[int, int, float, float, float, float]:
    """Compute pinhole intrinsics (width, height, fx, fy, cx, cy) from USD aperture spec."""
    width, height = int(cam_spec["resolution"][0]), int(cam_spec["resolution"][1])
    focal = float(cam_spec["focal_length"])
    h_ap = float(cam_spec["horizontal_aperture"])
    v_ap = float(cam_spec["vertical_aperture"])
    fx = width * focal / h_ap
    fy = height * focal / v_ap
    cx = width / 2.0
    cy = height / 2.0
    return width, height, fx, fy, cx, cy


def rasterize_finger_spans(
    tris_flange_base: np.ndarray,
    joint_xyz: np.ndarray,
    joint_axis: np.ndarray,
    joint_displacement_m: float,
    rot_cf: np.ndarray,
    trans_cf: np.ndarray,
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    rows: np.ndarray,
    near_z_m: float = 0.005,
) -> np.ndarray:
    """Project a shifted finger mesh into optical camera space and extract [min_col, max_col] per row."""
    shift = joint_xyz + joint_displacement_m * joint_axis
    pts_flange = tris_flange_base + shift[None, None, :]
    pts_cam = pts_flange @ rot_cf.T + trans_cf[None, None, :]

    valid_tris = (pts_cam[:, :, 2] > near_z_m).all(axis=1)
    pc = pts_cam[valid_tris]
    spans = np.full((rows.size, 2), -1, dtype=np.int16)
    if pc.shape[0] == 0:
        return spans

    u = fx * (pc[:, :, 0] / pc[:, :, 2]) + cx
    v = fy * (pc[:, :, 1] / pc[:, :, 2]) + cy

    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for tri_u, tri_v in zip(u, v):
        draw.polygon(
            [
                (float(tri_u[0]), float(tri_v[0])),
                (float(tri_u[1]), float(tri_v[1])),
                (float(tri_u[2]), float(tri_v[2])),
            ],
            fill=255,
        )

    mask = np.asarray(canvas)[rows]
    present = mask.any(axis=1)
    if present.any():
        active = mask[present] > 0
        first_col = np.argmax(active, axis=1)
        last_col = (width - 1) - np.argmax(active[:, ::-1], axis=1)
        spans[present, 0] = first_col.astype(np.int16)
        spans[present, 1] = last_col.astype(np.int16)
    return spans


def generate_silhouettes(
    *,
    urdf_path: Path,
    robot_config_path: Path,
    camera_template_path: Path,
    output_path: Path,
    provenance_path: Path | None,
    row_start: int = 256,
    row_end: int = 480,
    step_mm: float = 0.5,
    empty_gap_mm: float = 0.8,
    near_z_m: float = 0.005,
) -> dict[str, Any]:
    """Generate wrist finger silhouette archive and return provenance metadata."""
    urdf_path = urdf_path.resolve()
    robot_config_path = robot_config_path.resolve()
    camera_template_path = camera_template_path.resolve()
    output_path = output_path.resolve()

    urdf_root = ET.parse(urdf_path).getroot()
    j_mount = parse_urdf_joint(urdf_root, "hand_to_camera_mount")
    j_cam = parse_urdf_joint(urdf_root, "camera_joint")
    j7 = parse_urdf_joint(urdf_root, "joint7")
    j8 = parse_urdf_joint(urdf_root, "joint8")

    mesh7_path = parse_urdf_link_mesh(urdf_root, "link7", urdf_path.parent)
    mesh8_path = parse_urdf_link_mesh(urdf_root, "link8", urdf_path.parent)
    tris7_raw = load_binary_stl(mesh7_path)
    tris8_raw = load_binary_stl(mesh8_path)

    r_j7 = rot_extrinsic_xyz(*j7["rpy"])
    r_j8 = rot_extrinsic_xyz(*j8["rpy"])
    tris7_rot = tris7_raw @ r_j7.T
    tris8_rot = tris8_raw @ r_j8.T

    # Measure zero-stroke inner jaw separation along link6 Y axis for auditability.
    j7_y_min = float(j7["xyz"][1] + tris7_rot[:, :, 1].min())
    j8_y_max = float(j8["xyz"][1] + tris8_rot[:, :, 1].max())
    measured_zero_stroke_gap_mm = (j7_y_min - j8_y_max) * 1000.0

    cam_cfg = load_wrist_camera_config(robot_config_path)
    cam_spec = load_camera_template(camera_template_path, cam_cfg["type"])
    width, height, fx, fy, cx, cy = compute_intrinsics(cam_spec)

    if not (0 <= row_start < row_end <= height):
        raise ValueError(f"Invalid row range [{row_start}, {row_end}) for image height {height}")
    if step_mm <= 0.0:
        raise ValueError(f"step_mm must be positive, got {step_mm}")

    # Chain link6 -> camera_base -> camera -> USD camera -> OpenCV optical frame.
    t_6_cb = _make_transform(j_mount["xyz"], rot_extrinsic_xyz(*j_mount["rpy"]))
    t_cb_c = _make_transform(j_cam["xyz"], rot_extrinsic_xyz(*j_cam["rpy"]))
    ori_rad = np.radians(np.asarray(cam_cfg["ori"], dtype=np.float64))
    t_c_usd = _make_transform(
        np.asarray(cam_cfg["pos"], dtype=np.float64),
        rot_intrinsic_xyz(float(ori_rad[0]), float(ori_rad[1]), float(ori_rad[2])),
    )
    t_usd_cv = _make_transform(np.zeros(3, dtype=np.float64), np.diag([1.0, -1.0, -1.0]))
    t_flange_optical = t_6_cb @ t_cb_c @ t_c_usd @ t_usd_cv
    t_optical_flange = np.linalg.inv(t_flange_optical)
    rot_cf = t_optical_flange[:3, :3]
    trans_cf = t_optical_flange[:3, 3]

    q_max_m = min(j7["upper"], j8["upper"])
    if q_max_m <= 0.0:
        raise ValueError(f"Invalid prismatic upper limits: joint7={j7['upper']}, joint8={j8['upper']}")
    open_gap_mm = round(empty_gap_mm + 2000.0 * q_max_m, 6)
    n_steps = int(round((open_gap_mm - empty_gap_mm) / step_mm)) + 1
    gaps_mm = np.round(np.linspace(empty_gap_mm, open_gap_mm, n_steps), 6).astype(np.float64)
    rows = np.arange(row_start, row_end, dtype=np.int16)

    spans_a = np.full((gaps_mm.size, rows.size, 2), -1, dtype=np.int16)
    spans_b = np.full((gaps_mm.size, rows.size, 2), -1, dtype=np.int16)

    for gi, gap_mm in enumerate(gaps_mm):
        q_m = (float(gap_mm) - empty_gap_mm) / 2000.0
        spans_a[gi] = rasterize_finger_spans(
            tris7_rot,
            j7["xyz"],
            j7["axis"],
            q_m,
            rot_cf,
            trans_cf,
            width,
            height,
            fx,
            fy,
            cx,
            cy,
            rows,
            near_z_m=near_z_m,
        )
        spans_b[gi] = rasterize_finger_spans(
            tris8_rot,
            j8["xyz"],
            j8["axis"],
            q_m,
            rot_cf,
            trans_cf,
            width,
            height,
            fx,
            fy,
            cx,
            cy,
            rows,
            near_z_m=near_z_m,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, gaps_mm=gaps_mm, rows=rows, a=spans_a, b=spans_b)

    provenance: dict[str, Any] = {
        "generator": "generate_wrist_silhouettes.py",
        "generator_version": GENERATOR_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "urdf": {"path": str(urdf_path), "sha256": _file_sha256(urdf_path)},
            "robot_config": {"path": str(robot_config_path), "sha256": _file_sha256(robot_config_path)},
            "camera_template": {"path": str(camera_template_path), "sha256": _file_sha256(camera_template_path)},
            "link7_mesh": {"path": str(mesh7_path), "sha256": _file_sha256(mesh7_path), "triangles": int(tris7_raw.shape[0])},
            "link8_mesh": {"path": str(mesh8_path), "sha256": _file_sha256(mesh8_path), "triangles": int(tris8_raw.shape[0])},
        },
        "camera": {
            "name": cam_cfg["name"],
            "type": cam_cfg["type"],
            "resolution": [width, height],
            "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
            "mount_pos_in_camera_link": cam_cfg["pos"],
            "mount_ori_intrinsic_xyz_deg": cam_cfg["ori"],
            "T_flange_to_optical": t_flange_optical.tolist(),
        },
        "kinematics": {
            "joint7_upper_m": j7["upper"],
            "joint8_upper_m": j8["upper"],
            "measured_zero_stroke_gap_mm": round(measured_zero_stroke_gap_mm, 6),
            "empty_gap_mm": empty_gap_mm,
            "open_gap_mm": open_gap_mm,
            "step_mm": step_mm,
            "near_z_m": near_z_m,
        },
        "output": {
            "path": str(output_path),
            "size_bytes": int(output_path.stat().st_size),
            "sha256": _file_sha256(output_path),
            "arrays": {
                "gaps_mm": {"shape": list(gaps_mm.shape), "dtype": str(gaps_mm.dtype)},
                "rows": {"shape": list(rows.shape), "dtype": str(rows.dtype)},
                "a": {"shape": list(spans_a.shape), "dtype": str(spans_a.dtype)},
                "b": {"shape": list(spans_b.shape), "dtype": str(spans_b.dtype)},
            },
        },
    }

    if provenance_path is not None:
        provenance_path = provenance_path.resolve()
        provenance_path.parent.mkdir(parents=True, exist_ok=True)
        provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    return provenance


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ARX-X5 wrist finger silhouette lookup archive.")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="Path to public X5A.urdf")
    parser.add_argument("--robot-config", type=Path, default=DEFAULT_ROBOT_CONFIG, help="Path to public robot_config.yml")
    parser.add_argument("--camera-template", type=Path, default=DEFAULT_CAMERA_TEMPLATE, help="Path to env_cfg/camera/template.py")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .npz path")
    parser.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE, help="Output provenance JSON path (pass empty string to skip)")
    parser.add_argument("--row-start", type=int, default=256, help="First sampled image row (inclusive)")
    parser.add_argument("--row-end", type=int, default=480, help="Last sampled image row (exclusive)")
    parser.add_argument("--step-mm", type=float, default=0.5, help="Gap increment in millimetres")
    parser.add_argument("--empty-gap-mm", type=float, default=0.8, help="Zero-stroke gap in millimetres")
    parser.add_argument("--near-z-m", type=float, default=0.005, help="Minimum optical depth clip threshold (m)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prov_path = None if args.provenance is None or str(args.provenance) == "" else args.provenance
    prov = generate_silhouettes(
        urdf_path=args.urdf,
        robot_config_path=args.robot_config,
        camera_template_path=args.camera_template,
        output_path=args.output,
        provenance_path=prov_path,
        row_start=args.row_start,
        row_end=args.row_end,
        step_mm=args.step_mm,
        empty_gap_mm=args.empty_gap_mm,
        near_z_m=args.near_z_m,
    )
    out = prov["output"]
    print(
        f"Generated {out['path']} ({out['size_bytes']} bytes, sha256={out['sha256']})\n"
        f"  gaps_mm: {out['arrays']['gaps_mm']} [{prov['kinematics']['empty_gap_mm']}..{prov['kinematics']['open_gap_mm']}]\n"
        f"  rows:    {out['arrays']['rows']} [{args.row_start}..{args.row_end - 1}]\n"
        f"  measured zero-stroke gap: {prov['kinematics']['measured_zero_stroke_gap_mm']:.4f} mm"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
