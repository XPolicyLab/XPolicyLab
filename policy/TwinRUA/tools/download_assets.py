#!/usr/bin/env python3
"""Verify RoboDojo ARX-X5 geometry and optionally download weights for local SAM3."""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = POLICY_DIR.parents[2]

REQUIRED_X5_FILES = (
    "X5A.urdf",
    "curobo.yml",
    "robot_config.yml",
    "meshes/base_link.STL",
    "meshes/link1.STL",
    "meshes/link2.STL",
    "meshes/link3.STL",
    "meshes/link4.STL",
    "meshes/link5.STL",
    "meshes/link6.STL",
    "meshes/link7.STL",
    "meshes/link8.STL",
    "meshes/camera_base.glb",
    "meshes/camera.glb",
)


def resolve_assets(bench_root=WORKSPACE_ROOT):
    override = os.environ.get("TWIN_RUA_X5_ASSETS_DIR")
    root = Path(os.environ.get("ROBODOJO_ROOT") or bench_root).expanduser()
    candidates = [Path(override).expanduser()] if override else [
        root / "Assets/Robots/x5", POLICY_DIR / "calibration",
    ]
    for assets in candidates:
        if all((assets / name).is_file() for name in REQUIRED_X5_FILES):
            return assets.resolve()
    raise RuntimeError(f"Missing X5 robot assets in {candidates}. Set TWIN_RUA_X5_ASSETS_DIR")


def verify_x5_assets(urdf_dir: Path) -> None:
    for rel in REQUIRED_X5_FILES:
        target = urdf_dir / rel
        if not target.is_file():
            raise FileNotFoundError(f"Missing required X5 asset: {target}")
        if target.stat().st_size == 0:
            raise ValueError(f"Empty required X5 asset: {target}")
    print(f"[TwinRUA] Verified all {len(REQUIRED_X5_FILES)} required X5 assets at {urdf_dir}")


def download_sam3(output_dir: Path, repo_id: str, filename: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded = Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
            local_dir=str(output_dir),
        )
    )
    print(f"[TwinRUA] SAM3 weight ready: {downloaded}")
    return downloaded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sam3", action="store_true", help="Download SAM3 weights from Hugging Face (requires access)")
    parser.add_argument("--sam3-repo", default="facebook/sam3", help="Hugging Face repo ID for SAM3")
    parser.add_argument(
        "--sam3-revision", default="3c879f39826c281e95690f02c7821c4de09afae7", help="SAM3 repository revision"
    )
    parser.add_argument("--sam3-file", default="sam3.pt", help="Checkpoint filename inside SAM3 repo")
    parser.add_argument(
        "--sam3-out",
        type=Path,
        default=POLICY_DIR / "checkpoints" / "sam3",
        help="Destination directory for SAM3 weights",
    )
    parser.add_argument(
        "--stage-x5-from",
        type=Path,
        default=None,
        help="Copy the 14 ARX-X5 files into policy/TwinRUA/calibration for local verification",
    )
    parser.add_argument(
        "--verify-x5",
        action="store_true",
        help="Check the URDF, robot and cuRobo configurations and 11 meshes in the selected X5 directory",
    )
    args = parser.parse_args()

    if args.stage_x5_from is not None:
        src = args.stage_x5_from.expanduser().resolve()
        dst = POLICY_DIR / "calibration"
        verify_x5_assets(src)
        (dst / "meshes").mkdir(parents=True, exist_ok=True)
        for rel in REQUIRED_X5_FILES:
            shutil.copy2(src / rel, dst / rel)
        verify_x5_assets(dst)

    if args.verify_x5:
        verify_x5_assets(POLICY_DIR / "calibration" if args.stage_x5_from else resolve_assets())

    if args.sam3:
        download_sam3(args.sam3_out, args.sam3_repo, args.sam3_file, args.sam3_revision)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
