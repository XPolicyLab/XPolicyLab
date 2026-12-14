"""Explicit code/data locations for the source checkout and installed data."""
from pathlib import Path
import os
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent.parent
RESOURCE_ROOT = Path(os.environ.get("RIEMANN_RUA_RESOURCE_ROOT", PROJECT_ROOT))
if not (RESOURCE_ROOT / "prompts").is_dir():
    RESOURCE_ROOT = Path(sys.prefix) / "share/riemann_rua"
PROMPTS_ROOT = RESOURCE_ROOT / "prompts"
ASSETS_ROOT = PACKAGE_ROOT / "robot/assets"
