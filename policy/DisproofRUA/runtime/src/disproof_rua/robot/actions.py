"""Device capabilities required by the public robot classes."""
from abc import ABC, abstractmethod
import numpy as np
from disproof_rua.types import ElevationState, Pose, Region, Result, GripperState


class BaseMotion(ABC):
    @abstractmethod
    def move_base(self, target: Pose, *, timeout_s: float = 20.) -> Result:
        """Reach world XY and yaw on the floor; target Z does not command elevation."""
        ...

    @abstractmethod
    def read_base(self) -> Pose:
        """Read the measured mobile reference; its Z may follow a lifting support.

        Navigation uses XY/yaw. The complete reference motion can carry home
        TCP poses with the body, including a measured support height change.
        """
        ...


class ElevationControl(ABC):
    @abstractmethod
    def read_elevation(self) -> ElevationState:
        """Read support extension and limits without moving or stepping physics."""
        ...

    @abstractmethod
    def move_elevation(self, height_m: float, *, timeout_s: float = 8.,
                       tolerance_m: float = .005) -> Result:
        """Adjust support extension through native control; return measured state.

        Hold the arm relative to its support, rather than fixing its world TCP.
        Preserve gripper commands. Later arm/base moves retain the selected
        height. After interruption, stop pursuing the unfinished height goal.
        This does not certify arm/load clearance or task completion.
        """
        ...


class CartesianMotion(ABC):
    @abstractmethod
    def move_tcp(self, target: Pose, *, effector: str, timeout_s: float = 8.,
                 position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12,
                 stop_on_stall: bool = False) -> Result:
        """Reach a world-frame TCP pose (xyzw); success requires measured arrival.

        Result.value is the measured final Pose when available, including failures.
        It is not an ArmState or a requested target presented as a measurement.
        stop_on_stall permits early failure on sustained lack of TCP progress
        when intermediate feedback is available. The caller decides whether to
        yield for inspection; TCP stalling does not establish contact, failed
        object progress or global unreachability. False uses native completion.
        Synchronous native trajectories retain their own execution checks.
        """
        ...

    @abstractmethod
    def read_tcp(self, *, effector: str) -> Pose:
        """Read the selected TCP's current measured pose."""
        ...


class MotionPreviewControl(ABC):
    """Optional preparation and execution of a checked native trajectory."""
    @abstractmethod
    def plan_move(self, target: Pose, *, effector: str, timeout_s: float = 8.,
                  position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12,
                  stop_on_stall: bool = False, sample_count: int | None = 8) -> dict:
        """Prepare a checked world-frame TCP move without moving or stepping physics.

        Sample up to eight preview points by default. An integer count must
        be at least two and includes the start and end. None returns all
        native trajectory points and the start.
        """
        ...

    @abstractmethod
    def execute_move(self, plan_id: str) -> Result:
        """Execute the same checked samples once, provided the plan is still current."""
        ...


class GripperControl(ABC):
    @abstractmethod
    def read_gripper_width(self, *, effector: str, opening: float = 1.) -> float:
        """Resolve intended normalized opening to calibrated inner jaw width in metres.

        Calculation only; this is not a measurement of the current loaded hand.
        Use the same hardware calibration as execution and geometry queries.
        """
        ...

    @abstractmethod
    def set_gripper(self, opening: float, *, effector: str, duration_s: float = .8,
                    tolerance: float = .05) -> Result:
        """Set opening 0 closed / 1 open; report unknown if completion is unmeasured.

        Sensor-confirmed holding can complete a full closure without identifying
        the held object. duration_s is positive and tolerance is in (0, 1].
        """
        ...

    @abstractmethod
    def read_gripper(self, *, effector: str) -> GripperState:
        """Read jaw measurements and any separately identified control echo."""
        ...


class JointFeedback(ABC):
    @abstractmethod
    def read_joints(self, *, effector: str) -> tuple:
        """Read the arm's measured joint positions in hardware order, in radians."""
        ...


class CoordinatedMotion(ABC):
    @abstractmethod
    def move_tcps(self, targets: dict[str, Pose], *, timeout_s: float = 8.,
                  position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12) -> Result:
        """Command paired TCP goals in one native motion; return measured poses.

        This coordinates native execution, not a rigid Cartesian constraint or
        a guarantee of collision clearance. A partial move remains a failure.
        """
        ...


class HoldControl(ABC):
    @abstractmethod
    def hold(self, duration_s: float = .5) -> Result:
        """Maintain joint/gripper commands while measured environment time advances.

        Use short intervals when observing a moving object or another robot.
        This consumes the native control-step budget and reports measured TCPs;
        it does not reset the scene or establish task success.
        """
        ...


class GraspInference(ABC):
    @abstractmethod
    def read_grasp_geometry(self, *, effector: str, opening: float = 1.) -> dict:
        """Read calibrated gripper geometry without inference or physical motion.

        opening is the intended normalized jaw geometry, in [0, 1]. A nominal
        calibration does not certify the current loaded/passive finger pose.
        Geometry belongs to the hardware binding and remains available when
        the optional inference service is unavailable.
        """
        ...

    @abstractmethod
    def infer_grasps(self, points: np.ndarray, *, effector: str, opening: float = 1.) -> dict:
        """Compute grasp proposals from an observed object cloud without moving.

        Use the selected entry opening's calibrated geometry. Return world-frame
        model-base transforms, model scores and provenance.
        Inference runs in an external model service; scores are not calibrated
        success probabilities or comparable to geometric heuristic scores.
        """
        ...


class MotionAnalysis(ABC):
    @abstractmethod
    def analyze_motion(self, targets: list[Pose], points: np.ndarray, *, effector: str,
                       carried: Region | None = None, contact: Region | None = None,
                       opening: float | None = None) -> dict:
        """Check measured hardware against supplied world poses and observed XYZ.

        Calculation only: no controller calls or simulator steps. Report the
        sampled IK branch and collision scope, not global unreachability or a
        guarantee that the native Cartesian controller will follow that branch.
        carried/contact are visible body estimates, never simulator object truth.
        opening optionally checks an intended jaw opening; None uses measured jaws.
        """
        ...


class ExecutionScene(ABC):
    """Optional observed scene context for a collision-aware native controller."""
    @abstractmethod
    def set_motion_scene(self, *, effector: str, carried: Region | None = None,
                         contact: Region | None = None) -> dict:
        """Set observed load/contact estimates without moving or stepping physics.

        carried is attached to the measured TCP until release or lost contact.
        contact permits the selected fingers/load to touch that observed region;
        it does not permit other arm bodies or unrelated obstacles to collide.
        None clears that entry. These are estimates, never object identity or
        hidden geometry. A small contact patch does not describe the whole load.
        """
        ...

    @abstractmethod
    def read_motion_scene(self, *, effector: str) -> dict:
        """Read the current world-frame load/contact estimates without moving."""
        ...
