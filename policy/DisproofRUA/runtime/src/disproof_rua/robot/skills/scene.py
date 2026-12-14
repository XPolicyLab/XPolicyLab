"""Observed load/contact estimates shared with an optional execution checker."""
from typing import Any
import numpy as np

from disproof_rua.types import Object, OperationStopped, Pose, Region
from ..actions import ExecutionScene
from ..base import select_effector


def observed_region(value: Object | Region | None) -> Region | None:
    if value is None or isinstance(value, Region):
        return value
    if isinstance(value, Object):
        return value.region
    raise TypeError('Use an observed Object, Region, or None')


def configure_scene(actions, effector: str, *, carried: Region | None,
                    contact: Region | None) -> None:
    if isinstance(actions, ExecutionScene):
        result = actions.set_motion_scene(effector=effector, carried=carried, contact=contact)
        if result.get('status') != 'configured':
            raise OperationStopped('unknown', result.get('message', 'Execution scene is unconfirmed'))


def region_of_points(points: np.ndarray, sequence: int) -> Region:
    lower, upper = np.min(points, axis=0), np.max(points, axis=0)
    return Region(sequence, Pose(tuple((lower + upper) / 2), (0., 0., 0., 1.)),
                  tuple(np.maximum(upper-lower, .003)))


class MotionScene:
    actions: Any
    home: dict
    required_actions = (ExecutionScene,)

    def set_motion_scene(self, *, carried: Object | Region | None = None,
                         contact: Object | Region | None = None,
                         effector: str | None = None) -> dict:
        """Bind observed load/contact estimates for subsequent native motions.

        Use a freshly observed whole body for carried; it follows measured TCP
        motion across scripts. Contact remains in its observed world frame.
        Grasp/pick bind the selected contact patch for entry. After closure,
        observe the whole held body and bind it before carrying; a pre-grasp
        contact patch is not a fresh whole-load estimate.
        For placing or inserting a bound load, contact may describe its intended
        observed support or contact patch. Declaring only carried does not permit
        that load to touch a destination. Keep the patch local to the intended
        contact; it does not permit palm, forearm or unrelated obstacle contact.
        Opening or lost grip clears the attachment. This confirms neither
        identity nor secure grasp, and does not change the physical task.
        """
        return self.actions.set_motion_scene(effector=select_effector(self.home, effector),
            carried=observed_region(carried), contact=observed_region(contact))

    def read_motion_scene(self, *, effector: str | None = None) -> dict:
        """Inspect the current observed execution context without moving."""
        return self.actions.read_motion_scene(effector=select_effector(self.home, effector))
