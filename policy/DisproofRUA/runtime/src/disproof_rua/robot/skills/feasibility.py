"""Optional motion advice using measured hardware and public depth observations."""
from typing import Any

import numpy as np

from disproof_rua.camera.library import point_cloud
from disproof_rua.types import CameraFrame, Object, Pose, Region
from ..actions import MotionAnalysis
from ..base import select_effector
from ..artifacts import record_candidate_result


class Feasibility:
    actions: Any
    home: dict[str, Pose]
    required_actions = (MotionAnalysis,)

    def check_motion(self, target: Pose, *, via: list[Pose] | None = None,
                     frames: list[CameraFrame] | None = None,
                     carried: Object | Region | None = None,
                     contact: Object | Region | None = None,
                     opening: float | None = None,
                     candidate: dict | None = None,
                     effector: str | None = None) -> dict:
        """Inspect a proposed TCP route without moving or consuming sim steps.

        via lists optional intermediate world poses. Use recent RGB-D
        camera.frame values after observe() to supply obstacle geometry.
        Without frames, the adapter may provide its own observed geometry.
        carried estimates the whole held body at its CURRENT pose; it is moved
        rigidly with the TCP. contact allows finger contact with that observed
        region at the FINAL pose only, never palm/forearm contact. These visible
        estimates do not describe hidden surfaces or establish object identity.
        opening selects intended normalized jaw geometry (0..1); None keeps the
        measured jaws. For a grasp proposal, pass its entry opening explicitly.
        Filtering the robot's current point cloud also removes its immediate
        neighbourhood; existing near contacts cannot be certified from that cloud.

        A found IK branch and sampled joint interpolation are advisory: native
        move_to/grasp still choose their own joint motion. not_found is a search
        outcome, not proof of impossibility. When provided, stage and reason
        distinguish where the route failed. No automatic move or veto occurs.
        candidate optionally associates this result with a saved grasp's history;
        it does not select the target or change the supplied route. Read-only
        checks do not invalidate prior records or trigger another observation.
        """
        targets = [*(via or []), target]
        if opening is not None and (not np.isfinite(opening) or not 0 <= opening <= 1):
            raise ValueError('Motion-analysis opening must be in [0, 1]')
        if not 1 <= len(targets) <= 8 or any(not isinstance(pose, Pose) for pose in targets):
            raise ValueError('Supply one to eight world-frame Poses')
        for region in (carried, contact):
            if region is not None and not isinstance(region, (Object, Region)):
                raise ValueError('carried/contact must be observed Objects or Regions')
        clouds = []
        for frame in frames or []:
            if not isinstance(frame, CameraFrame) or frame.depth is None:
                raise ValueError('Motion analysis needs calibrated RGB-D CameraFrames')
            cloud = point_cloud(frame)
            valid = np.isfinite(cloud).all(axis=2) & np.isfinite(frame.depth) & (frame.depth > 0)
            clouds.append(cloud[valid])
        points = np.concatenate(clouds) if clouds else np.empty((0, 3))
        result = self.actions.analyze_motion(
            targets, points, effector=select_effector(self.home, effector),
            carried=carried.region if isinstance(carried, Object) else carried,
            contact=contact.region if isinstance(contact, Object) else contact,
            opening=opening,
        )
        record_candidate_result(candidate, 'check', result, inputs={
            'targets': targets, 'frames': [frame.sequence for frame in frames or []],
            'effector': select_effector(self.home, effector), 'opening': opening,
            'carried': carried, 'contact': contact,
        })
        return result
