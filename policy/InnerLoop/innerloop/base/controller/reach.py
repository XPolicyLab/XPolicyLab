"""When a target cannot be reached in the orientation it asks for: the orientations that do reach the same grasp
point, so that the planner gets an answer instead of searching for one by dry runs.

In v1.1's twelve trial episodes "not reachable with the requested orientation" was the commonest refusal (137
dry runs and cancellations), and 72 % of those targets lay within 0.55 m of the arm base, where executed targets
reached out to 0.72 m: the point was reachable, the orientation was not. The planner then tried orientations one
dry run, and one model request of about 80k tokens, at a time.

Only the robot's own kinematics is used (the backend's IK with its joint limits). Candidates are single turns of
the requested hand frame, smallest first: about the tool axis (the jaw turns), about the jaw axis and about the
third axis (the tool axis tilts). A found candidate is given as the turn and as ready target points, the same
three reference points turned about the grasp point.
"""
from __future__ import annotations

import re
import time

import numpy as np
from scipy.spatial.transform import Rotation

UNREACHABLE = re.compile(r'^(left|right) target \[[^\]]*\] is not reachable with the requested orientation')
#: Local axes of the hand frame (columns of the rotation: tool axis, jaw axis, their cross product).
AXES = {'tool': (1., 0., 0.), 'jaw': (0., 1., 0.), 'cross': (0., 0., 1.)}
TURNS_DEG = (15, 30, 45, 60, 90)
#: At most this many alternatives, and this much time (s) for the search; one IK solve takes tens of ms.
WANTED = 3
BUDGET_S = 2.0


def candidates():
    """(degrees, axis name), smallest turn first; a half turn about the tool axis (the fingers swapped) last."""
    out = [(sign * deg, axis) for deg in TURNS_DEG for axis in ('tool', 'jaw', 'cross') for sign in (1, -1)]
    return out + [(180, 'tool')]


def describe(deg, axis):
    if axis == 'tool':
        return f'turn the hand {deg:+d} deg about its tool axis (the jaw turns with it)'
    return f'tilt the tool axis {deg:+d} deg about the {"jaw axis" if axis == "jaw" else "axis across the jaw"}'


def reachable_instead(backend, group: dict, reason: str, *, wanted=WANTED, budget_s=BUDGET_S) -> list:
    """For a refusal ``reason`` that says an arm's target is out of reach in its orientation: up to ``wanted``
    orientations that reach the same grasp point from the arm's current joints. [] for any other refusal."""
    from ..protocol import frame
    from .executor import Replan

    match = UNREACHABLE.match(reason or '')
    if not match or not isinstance(group, dict):
        return []
    arm = match.group(1)
    target = group.get(arm)
    if not isinstance(target, dict) or not hasattr(backend, 'ik_candidates'):
        return []
    try:
        p, r = frame(target)
        seed = np.asarray(backend.joints()[arm], float)
    except Exception:  # noqa: BLE001 - no alternatives rather than a second error
        return []
    started, found = time.monotonic(), []
    for deg, axis in candidates():
        if len(found) >= wanted or time.monotonic() - started > budget_s:
            break
        local = Rotation.from_rotvec(np.radians(deg) * np.asarray(AXES[axis])).as_matrix()
        turned = r @ local
        try:
            backend.ik_candidates(arm, seed, p, turned)
        except Replan:
            continue
        except Exception:  # noqa: BLE001
            continue
        world = turned @ r.T  # the same turn, in world coordinates about the grasp point
        moved = lambda x: [round(float(v), 4) for v in p + world @ (np.asarray(x, float) - p)]  # noqa: E731
        found.append({'change': describe(deg, axis), 'tool_axis': [round(float(v), 3) for v in turned[:, 0]],
                      'jaw_axis': [round(float(v), 3) for v in turned[:, 1]],
                      'target_points': [moved(x) for x in target['target_points']],
                      'orientation_point': moved(target['orientation_point'])})
    return found


def explain(found: list) -> str:
    """The sentence appended to the refusal."""
    if not found:
        return (' No single turn of this hand pose (up to 90 deg, or the fingers swapped) reaches the same grasp point: '
                'take the point closer to the arm base, approach from another side, or use the other arm.')
    return (' Reachable at the same grasp point: ' + '; '.join(item['change'] for item in found)
            + ' (ready target points in reachable_instead; check that the fingers still suit the thing).')
