"""Timestamp-verified resolution of press_bottom_* image labels for visual & geometry queries."""

from __future__ import annotations

from twin_rua.services.environment.contracts import RequestRejected

PRESS_BOTTOM_PREFIX = "press_bottom_"


def expand_press_camera_names(names) -> list[str]:
    base = list(names or ())
    return [*base, *(f"{PRESS_BOTTOM_PREFIX}{n}" for n in base if not str(n).startswith(PRESS_BOTTOM_PREFIX))]


def record_press_snapshots(
    episode,
    bottom_meta: dict | None,
    post_lift_sid: str | None,
    post_lift_cameras,
) -> dict:
    bottom_sid = (bottom_meta or {}).get("snapshot_id")
    bottom_cams = list((bottom_meta or {}).get("native_cameras") or ())
    post_cams = [c for c in (post_lift_cameras or ()) if not str(c).startswith(PRESS_BOTTOM_PREFIX)]
    pair = dict(
        bottom_snapshot_id=bottom_sid,
        post_lift_snapshot_id=post_lift_sid,
        bottom_cameras=bottom_cams,
        post_lift_cameras=post_cams,
    )
    pairs = getattr(episode, "_press_snapshot_pairs", None)
    if not isinstance(pairs, dict):
        pairs = {}
        try:
            setattr(episode, "_press_snapshot_pairs", pairs)
        except AttributeError:
            return pair
    # Never let a 0-step/0-descent press that reuses latest_snapshot clobber an existing bottom_snapshot_id mapping.
    if not bottom_sid and post_lift_sid and (existing := pairs.get(post_lift_sid)) and existing.get("bottom_snapshot_id"):
        return existing
    while len(pairs) >= 128:
        pairs.pop(next(iter(pairs)))
    if bottom_sid:
        pairs[bottom_sid] = pair
    if post_lift_sid:
        pairs[post_lift_sid] = pair
    if bottom_sid or getattr(episode, "_latest_press_pair", None) is None:
        try:
            setattr(episode, "_latest_press_pair", pair)
        except AttributeError:
            pass
    return pair


def resolve_press_camera(episode, snapshot_id: str | None, camera_name: str) -> dict:
    """Verify timestamp correspondence before converting press_bottom_<camera> to (bottom_sid, <camera>)."""
    pairs = getattr(episode, "_press_snapshot_pairs", None) or {}
    pair = pairs.get(snapshot_id) if snapshot_id is not None else None

    if not isinstance(camera_name, str) or not camera_name.startswith(PRESS_BOTTOM_PREFIX):
        phase = None
        if pair is not None:
            if snapshot_id == pair.get("bottom_snapshot_id"):
                phase = "press_bottom"
            elif snapshot_id == pair.get("post_lift_snapshot_id"):
                phase = "post_lift"
        return dict(
            snapshot_id=snapshot_id,
            camera=camera_name,
            requested_camera=camera_name,
            phase=phase,
            aliased=False,
        )

    base_cam = camera_name[len(PRESS_BOTTOM_PREFIX):]
    if pair is not None:
        bottom_sid = pair.get("bottom_snapshot_id")
        if not bottom_sid:
            raise RequestRejected(
                f"{camera_name!r} has no bottom-of-press snapshot because that press call executed 0 descent steps. "
                f"Available post_lift query: snapshot_id={pair.get('post_lift_snapshot_id')!r}, "
                f"cameras={pair.get('post_lift_cameras')}."
            )
        bottom_cams = pair.get("bottom_cameras") or ()
        if bottom_cams and base_cam not in bottom_cams:
            raise RequestRejected(
                f"{camera_name!r} is not available in press_bottom snapshot_id={bottom_sid!r}; "
                f"available native cameras: {list(bottom_cams)}."
            )
        return dict(
            snapshot_id=bottom_sid,
            camera=base_cam,
            requested_camera=camera_name,
            phase="press_bottom",
            aliased=True,
        )

    cur_cams = None
    if snapshot_id is not None and hasattr(getattr(episode, "env", None), "snapshot"):
        try:
            snap = episode.env.snapshot(snapshot_id)
            if isinstance(snap, dict) and isinstance(snap.get("cameras"), dict):
                cur_cams = list(snap["cameras"])
        except Exception:  # noqa: BLE001
            cur_cams = None

    latest = getattr(episode, "_latest_press_pair", None)
    hints = []
    if cur_cams:
        hints.append(f"snapshot_id={snapshot_id!r} accepts native cameras {cur_cams}")
    if isinstance(latest, dict):
        if latest.get("bottom_snapshot_id"):
            hints.append(
                f"latest press_bottom -> snapshot_id={latest['bottom_snapshot_id']!r} with cameras {latest.get('bottom_cameras')}"
            )
        if latest.get("post_lift_snapshot_id"):
            hints.append(
                f"latest post_lift -> snapshot_id={latest['post_lift_snapshot_id']!r} with cameras {latest.get('post_lift_cameras')}"
            )
    hint_str = ("; ".join(hints) + ".") if hints else "Pass a snapshot_id from the corresponding press receipt."
    raise RequestRejected(
        f"{camera_name!r} is a press-bottom image label and does not belong to snapshot_id={snapshot_id!r}. "
        f"Available (snapshot_id, camera) combinations: {hint_str}"
    )
