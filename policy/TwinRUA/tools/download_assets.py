#!/usr/bin/env python3
"""Download public perception weights (SAM3) and verify/stage ARX-X5 URDF assets.

TwinRUA has no trained policy checkpoint; it pairs an external LLM API with:
1. Public SAM3 segmentation weights (`facebook/sam3`, `sam3.pt`) when running
   with local SAM3 perception.
2. Public RoboDojo ARX-X5 geometry (13 required files: `X5A.urdf`, `curobo.yml`,
   9 `meshes/*.STL`, and 2 `meshes/*.glb` camera meshes), already present at
   `<RoboDojo>/Assets/Robots/x5/` in standard co-located runs and optionally
   staged under `policy/TwinRUA/calibration/` for split-machine runs.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_ROOT = POLICY_DIR.parents[2]

REQUIRED_X5_FILES = (
    "X5A.urdf",
    "curobo.yml",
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
    parser.add_argument("--sam3", action="store_true", help="Download public SAM3 checkpoint from Hugging Face")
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
        help="Copy required RoboDojo Assets/Robots/x5 files (X5A.urdf, curobo.yml, 9 STL meshes, 2 GLB camera meshes) into policy/TwinRUA/calibration for split-machine serving",
    )
    parser.add_argument(
        "--verify-x5",
        action="store_true",
        help="Verify required X5 geometry files exist (X5A.urdf, curobo.yml, 9 STL meshes, 2 GLB camera meshes)",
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
        cal = POLICY_DIR / "calibration"
        ws_x5 = WORKSPACE_ROOT / "Assets" / "Robots" / "x5"
        target_dir = cal if (cal / "X5A.urdf").is_file() else ws_x5
        verify_x5_assets(target_dir)

    if args.sam3:
        download_sam3(args.sam3_out, args.sam3_repo, args.sam3_file, args.sam3_revision)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
