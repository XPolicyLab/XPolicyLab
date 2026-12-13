"""AutoCalibTool: hand-eye residual check and 6-pose Kabsch SVD self-calibration."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from tvwla.math_utils.geometry import kabsch_se3
from tvwla.sim.env import RobotInterface


class AutoCalibTool:
    """Monitors eye-to-hand extrinsic residual and performs closed-form SVD recalibration."""

    def __init__(
        self,
        robot: RobotInterface,
        residual_threshold_mm: float = 5.0,
        target_mm: float = 2.0,
        confirm_frames: int = 3,
    ) -> None:
        self.robot = robot
        self.residual_threshold_mm = float(residual_threshold_mm)
        self.target_mm = float(target_mm)
        self.confirm_frames = int(confirm_frames)

    def single_frame_residual_mm(self) -> float:
        """Compute ||T_base_cam * p_cam - p_fk(q)||_2 in millimeters."""
        fb = self.robot.get_feedback()
        p_fk, _ = self.robot.harness.fk(fb.q)
        p_cam = self.robot.observe_tcp_in_camera(noise_std_m=0.00025)
        p_est = self.robot.camera.cam_to_base_est(p_cam)
        return float(np.linalg.norm(p_est - p_fk) * 1000.0)

    def check_residual(self) -> Tuple[float, bool]:
        """Sample confirm_frames consecutive frames; return (mean_mm, needs_calibration)."""
        readings = [self.single_frame_residual_mm() for _ in range(self.confirm_frames)]
        mean_mm = float(np.mean(readings))
        exceeds_all = all(r > self.residual_threshold_mm for r in readings)
        return mean_mm, exceeds_all

    def run_auto_calib(self, n_poses: int = 6) -> Tuple[bool, float]:
        """Visit n_poses collision-free joint poses, solve T*_base_cam via Kabsch SVD, hot-update."""
        harness = self.robot.harness
        q_saved = self.robot.get_feedback().q.copy()
        poses = self._generate_calib_poses(harness.home_q, harness.q_lower, harness.q_upper, n_poses)

        cam_pts: List[np.ndarray] = []
        base_pts: List[np.ndarray] = []
        for q_pose in poses:
            self.robot.move_to_joints_blocking(q_pose)
            p_fk, _ = harness.fk(q_pose)
            p_cam = self.robot.observe_tcp_in_camera(noise_std_m=0.0002)
            base_pts.append(p_fk)
            cam_pts.append(p_cam)

        # Restore arm to safe pose before updating extrinsics
        self.robot.move_to_joints_blocking(q_saved)

        T_star, rmse_m = kabsch_se3(np.asarray(cam_pts), np.asarray(base_pts))
        rmse_mm = rmse_m * 1000.0
        if rmse_mm < self.target_mm:
            self.robot.camera.update_extrinsics(T_star)
            return True, rmse_mm
        return False, rmse_mm

    @staticmethod
    def _generate_calib_poses(
        home_q: np.ndarray, q_lower: np.ndarray, q_upper: np.ndarray, n_poses: int
    ) -> List[np.ndarray]:
        """Generate non-coplanar 3D calibration poses agnostic to robot DOF (>= 4)."""
        dof = home_q.shape[0]
        # Distinct joint delta patterns covering X, Y, Z span cleanly
        patterns = [
            (0.00, 0.00, 0.00),
            (0.32, 0.14, -0.18),
            (-0.32, 0.10, -0.12),
            (0.22, -0.16, 0.24),
            (-0.24, -0.14, 0.22),
            (0.08, 0.22, 0.15),
            (-0.12, 0.18, -0.25),
            (0.28, -0.05, 0.10),
        ]
        poses: List[np.ndarray] = []
        for idx in range(max(n_poses, 6)):
            d0, d1, d2 = patterns[idx % len(patterns)]
            q = home_q.copy()
            q[0] += d0
            if dof > 1:
                q[1] += d1
            if dof >= 6:
                q[-4] += d2
                q[-2] -= d1 + d2
            poses.append(np.clip(q, q_lower + 0.08, q_upper - 0.08))
        return poses
