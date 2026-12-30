"""Seenton-SparkBrain passive physical diagnostics.

Hard invariants:
  - NEVER changes `result["ok"]` from True to False.
  - NEVER returns status="blocked" or forces retries / extra locate() calls.
  - NEVER overrides gripper opening or blocks episode completion.
  - Only attaches objective numeric readings computed from ALREADY-RETURNED pick/place data.
"""
from __future__ import annotations

from typing import Any

THIN_MIN_DIM_M = 0.015
FLAT_OBJECT_MIN_HEIGHT_M = 0.030  # Avoid false tip warnings on flat blocks (e.g., 20-25mm tokens/blocks)
RIM_ABOVE_SEAT_MM = 12.0
TIP_HEIGHT_RATIO_ALERT = 0.72


def annotate_pick_receipt(result: dict[str, Any], source_obj: dict[str, Any] | None = None) -> dict[str, Any]:
    """Attach purely passive, non-blocking diagnostics to a pick() receipt."""
    if not isinstance(result, dict):
        return result
    diag: dict[str, Any] = {
        "advisory_only": True,
        "reading": result.get("reading"),
        "holding": bool(result.get("holding", result.get("ok", False))),
    }
    if isinstance(source_obj, dict):
        dims = [
            float(source_obj[k])
            for k in ("length_m", "width_m", "height_m")
            if k in source_obj and float(source_obj[k]) > 1e-5
        ]
        min_dim = min(dims) if dims else None
        is_thin = bool(min_dim is not None and min_dim <= THIN_MIN_DIM_M)
        diag["min_dim_m"] = round(min_dim, 4) if min_dim is not None else None
        diag["is_thin_object"] = is_thin
        if is_thin:
            diag["advisory_note"] = "thin object (<=15mm): visually confirm object followed gripper in wrist RGB"
    result["diagnostics"] = diag
    return result


def annotate_place_receipt(
    result: dict[str, Any],
    *,
    expected_release_z: float | None = None,
    pre_pick_height_m: float | None = None,
) -> dict[str, Any]:
    """Attach purely passive, non-blocking millimeter diagnostics to a place() receipt.

    Uses ONLY fields already present in `result` (zero extra locate calls, zero extra steps).
    """
    if not isinstance(result, dict):
        return result
    diag: dict[str, Any] = {"advisory_only": True}
    notes: list[str] = []

    released_at = result.get("released_at")
    if (
        expected_release_z is not None
        and isinstance(released_at, (list, tuple))
        and len(released_at) >= 3
    ):
        above_mm = round((float(released_at[2]) - float(expected_release_z)) * 1000.0, 2)
        diag["stopped_above_expected_mm"] = above_mm
        if above_mm > RIM_ABOVE_SEAT_MM:
            notes.append(
                f"released {above_mm:.1f}mm above expected seat height; inspect RGB to verify whether rim/obstacle contact occurred"
            )

    placed = result.get("placed")
    if (
        isinstance(placed, dict)
        and placed.get("seen") is not False
        and "height_m" in placed
        and pre_pick_height_m is not None
        and float(pre_pick_height_m) >= FLAT_OBJECT_MIN_HEIGHT_M
    ):
        ratio = round(float(placed["height_m"]) / float(pre_pick_height_m), 3)
        diag["post_height_ratio"] = ratio
        if ratio < TIP_HEIGHT_RATIO_ALERT:
            notes.append(
                f"measured post-place height is {ratio*100:.0f}% of pre-pick height; inspect RGB to check if tall object tilted"
            )

    if notes:
        diag["advisory_note"] = "; ".join(notes)
    result["diagnostics"] = diag
    return result
