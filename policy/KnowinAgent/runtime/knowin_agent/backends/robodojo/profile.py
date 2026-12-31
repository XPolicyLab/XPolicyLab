"""RobotProfile builder for RoboDojo's public dual ARX-X5 embodiment."""

from __future__ import annotations

from typing import Optional

from knowin_agent.backends.base import RobotProfile
from knowin_agent.backends.robodojo.kinematics import ArxPlanner
from knowin_agent.robot_model.arx_x5 import (
    CHAIN_REACH_M,
    TCP_OFFSET_M,
    TIP_OFFSET_M,
    ArxModel,
    gripper_orientation,
)

CAMERAS = {"head": "cam_head", "left_wrist": "cam_left_wrist", "right_wrist": "cam_right_wrist"}
WRIST_CAMERA = {"left": "left_wrist", "right": "right_wrist"}
CONTROL_HZ = 25.0

EMBODIMENT_NOTES = """\
Frames: world frame (metres, +z up), shared by end-effector poses and calibrated cameras.
Arm base mounts and support-plane height are calibrated online at t=0 from proprioception and multi-view geometry.
Flange = link6: +x points from wrist to fingertips, fingers close along +y.
Grasp point = flange + 0.145 m along +x; fingertips extend 0.013 m beyond the grasp point.
Orientation (yaw, pitch, roll) in degrees: R = Rz(90 + yaw) @ Ry(pitch) @ Rx(roll); pitch=90 points straight down,
pitch=0 is horizontal; yaw=0 points +y (away from robot), +90 points -x (robot left).
Gripper command is normalised in [0, 1] (0 closed, 1 open). Control rate is 25 Hz (one action per tick)."""


def refresh_profile_from_model(profile: RobotProfile, model: ArxModel) -> RobotProfile:
    (x_lo, x_hi), (y_lo, y_hi) = model.workspace_xy
    profile.table_z = float(model.support_z)
    profile.workspace_min = (round(x_lo, 3), round(y_lo, 3), round(model.support_z, 4))
    profile.workspace_max = (round(x_hi, 3), round(y_hi, 3), round(model.support_z + CHAIN_REACH_M, 3))
    return profile


def arx_x5_profile(planner: Optional[ArxPlanner] = None) -> RobotProfile:
    planner = planner if planner is not None else ArxPlanner()
    profile = RobotProfile(
        name="robodojo_arx_x5",
        arms=("left", "right"),
        cameras=dict(CAMERAS),
        wrist_camera=dict(WRIST_CAMERA),
        grasp_offset=(TCP_OFFSET_M, 0.0, 0.0),
        tool_axis=(1.0, 0.0, 0.0),
        closing_axis=(0.0, 1.0, 0.0),
        fingertip_beyond_grasp_m=round(TIP_OFFSET_M - TCP_OFFSET_M, 4),
        table_z=planner.model.support_z,
        control_hz=CONTROL_HZ,
        kinematics=planner,
        orientation_fn=gripper_orientation,
        notes=EMBODIMENT_NOTES,
    )
    return refresh_profile_from_model(profile, planner.model)
