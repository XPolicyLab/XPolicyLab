# SPDX-License-Identifier: Apache-2.0
# Compliance lineage and changes: docs/submission_compliance.md.
"""Pure-RGB perception package (lazy exports; zero depth/RGB-D dependencies)."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from typing import Callable

_LEGACY_MODULE_ALIASES = {
    f"{__name__}.hull": "riemann_rua.robot.perception.rgb.hull",
    f"{__name__}.matching": "riemann_rua.robot.perception.rgb.matching",
    f"{__name__}.depth": "riemann_rua.robot.perception.rgb.level_depth",
    f"{__name__}.scene": "riemann_rua.robot.perception.rgb.scene",
    f"{__name__}.triangulation": "riemann_rua.robot.perception.rgb.triangulation",
    f"{__name__}.local_segmenter": "riemann_rua.robot.perception.rgb.segmenter",
}


class _LegacyAliasFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        real = _LEGACY_MODULE_ALIASES.get(fullname)
        if real is None:
            return None
        return importlib.machinery.ModuleSpec(fullname, _LegacyAliasLoader(fullname, real))


class _LegacyAliasLoader(importlib.abc.Loader):
    def __init__(self, alias: str, target: str):
        self._alias = alias
        self._target = target

    def create_module(self, spec):
        mod = importlib.import_module(self._target)
        sys.modules[self._alias] = mod
        return mod

    def exec_module(self, module):
        return None


if not any(isinstance(f, _LegacyAliasFinder) for f in sys.meta_path):
    sys.meta_path.append(_LegacyAliasFinder())


def create_scene(url: str = "local", *, cams: list[str], check_cam: Callable[[str], str], log=None,
                 client=None, closing_yaw: Callable | None = None, use_depth: bool = False):
    """Factory that returns pure-RGB RGBScene."""
    del use_depth
    from riemann_rua.robot.perception import rgb

    if closing_yaw is None:
        closing_yaw = rgb.closing_yaw_robocasa
    return rgb.RGBScene(url=url, cams=cams, check_cam=check_cam, log=log, client=client, closing_yaw=closing_yaw)


_LAZY_ATTRS = {
    "rgb": ("riemann_rua.robot.perception.rgb", None),
    "depth": ("riemann_rua.robot.perception.rgb.level_depth", None),
    "hull": ("riemann_rua.robot.perception.rgb.hull", None),
    "matching": ("riemann_rua.robot.perception.rgb.matching", None),
    "scene": ("riemann_rua.robot.perception.rgb.scene", None),
    "triangulation": ("riemann_rua.robot.perception.rgb.triangulation", None),
    "local_segmenter": ("riemann_rua.robot.perception.rgb.segmenter", None),
    "RGBScene": ("riemann_rua.robot.perception.rgb", "RGBScene"),
    "RGBView": ("riemann_rua.robot.perception.rgb", "RGBView"),
    "Scene": ("riemann_rua.robot.perception.rgb", "Scene"),
    "View": ("riemann_rua.robot.perception.rgb", "View"),
}


def __getattr__(name: str):
    spec = _LAZY_ATTRS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = spec
    mod = importlib.import_module(mod_name)
    value = mod if attr is None else getattr(mod, attr)
    globals()[name] = value
    if attr is None and f"{__name__}.{name}" in _LEGACY_MODULE_ALIASES:
        sys.modules.setdefault(f"{__name__}.{name}", value)
    return value


__all__ = [
    "RGBScene",
    "RGBView",
    "Scene",
    "View",
    "create_scene",
    "depth",
    "hull",
    "local_segmenter",
    "matching",
    "rgb",
    "scene",
    "triangulation",
]
