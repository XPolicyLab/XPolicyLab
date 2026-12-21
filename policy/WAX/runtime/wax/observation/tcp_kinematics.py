"""Compute dual-arm end-effector positions and rotations from observed joint states."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

EEF_FRAME_FROM_FK = np.asarray(
    [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]],
    dtype=np.float32,
)


class DualArmTcpKinematics:
    """Compute end-effector poses in the requested coordinate frame."""

    def __init__(self, urdf_path: str | Path, *, robot: str) -> None:
        from wax.observation.kinematics import (
            MultiArmKinematics,
        )

        path = Path(urdf_path).resolve(strict=True)
        if robot == "piper":
            arm_link_keys = [
                [f"left_link{index}" for index in range(1, 7)],
                [f"right_link{index}" for index in range(1, 7)],
            ]
            finger_keys = [["left_link7", "left_link8"], ["right_link7", "right_link8"]]
            self._tcp_indices = ((6, 7), (14, 15))
            self._rotation_indices = (5, 13)
        elif robot == "robodojo_arx_x5a":
            arm_link_keys = [
                [f"left_link{index}" for index in range(1, 7)],
                [f"right_link{index}" for index in range(1, 7)],
            ]
            finger_keys = [["left_link6_tcp"], ["right_link6_tcp"]]
            self._tcp_indices = ((6,), (13,))
            self._rotation_indices = (5, 12)
        else:
            raise ValueError(f"Unsupported TCP kinematics robot {robot!r}")
        self._robot = robot
        self._kinematics = MultiArmKinematics(
            urdf=str(path),
            arm_link_keys=arm_link_keys,
            arm_joint_id=[list(range(6)), list(range(8, 14))],
            finger_keys=finger_keys,
            arm_connection_joint_indices=[6, 6],
        )

    def tcp_xyz(
        self,
        joint_state: np.ndarray,
        *,
        base_to_ego: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return ``[B, 6]`` left/right TCP xyz in the requested frame."""

        # Copy read-only arrays before passing them to PyTorch.
        qpos = np.array(joint_state, dtype=np.float32, copy=True)
        if qpos.ndim == 1:
            qpos = qpos[None, :]
        if qpos.ndim != 2 or qpos.shape[1] != 14:
            raise ValueError(f"TCP FK joint_state must have shape [B, 14], got {qpos.shape}")
        if not np.isfinite(qpos).all():
            raise ValueError("TCP FK joint_state contains NaN or infinity")

        embodiedment_mat = None
        if base_to_ego is not None:
            matrix = np.asarray(base_to_ego, dtype=np.float32)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError("TCP FK base_to_ego must be one finite [4, 4] matrix")
            embodiedment_mat = torch.as_tensor(matrix)
        matrices = self._kinematics.joint_state_to_robot_state(
            torch.as_tensor(qpos),
            embodiedment_mat=embodiedment_mat,
            return_matrix=True,
        )
        matrices_np = matrices.detach().cpu().numpy()
        tcp = []
        for indices in self._tcp_indices:
            # ``np.take`` preserves the batch axis even for ARX's one-link
            # TCP.  Advanced indexing with a one-element list would move that
            # axis and collapse a batch into one sample after ``mean``.
            positions = np.take(matrices_np[..., :3, 3], indices, axis=1)
            tcp.append(positions.mean(axis=1))
        output = np.concatenate(tcp, axis=-1).astype(np.float32, copy=False)
        if not np.isfinite(output).all():
            raise ValueError(f"{self._robot} TCP FK produced NaN or infinity")
        return output

    def tcp_pose_6d(
        self,
        joint_state: np.ndarray,
        *,
        base_to_ego: np.ndarray | None = None,
        reference_point: str = "tcp",
    ) -> np.ndarray:
        """Return ``[B,18]`` absolute left/right TCP xyz plus rotation6D."""

        if reference_point not in {"tcp", "arm_endpoint"}:
            raise ValueError("EEF reference_point must be tcp or arm_endpoint")
        qpos = np.array(joint_state, dtype=np.float32, copy=True)
        if qpos.ndim == 1:
            qpos = qpos[None, :]
        if qpos.ndim != 2 or qpos.shape[1] != 14:
            raise ValueError(f"TCP FK joint_state must have shape [B, 14], got {qpos.shape}")
        if not np.isfinite(qpos).all():
            raise ValueError("TCP FK joint_state contains NaN or infinity")

        embodiedment_mat = None
        if base_to_ego is not None:
            matrix = np.asarray(base_to_ego, dtype=np.float32)
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                raise ValueError("TCP FK base_to_ego must be one finite [4, 4] matrix")
            embodiedment_mat = torch.as_tensor(matrix)
        matrices = (
            self._kinematics.joint_state_to_robot_state(
                torch.as_tensor(qpos),
                embodiedment_mat=embodiedment_mat,
                return_matrix=True,
            )
            .detach()
            .cpu()
            .numpy()
        )

        poses = []
        for tcp_indices, rotation_index in zip(self._tcp_indices, self._rotation_indices, strict=True):
            position_indices = (rotation_index,) if reference_point == "arm_endpoint" else tcp_indices
            xyz = np.take(matrices[..., :3, 3], position_indices, axis=1).mean(axis=1)
            rotation = np.matmul(matrices[:, rotation_index, :3, :3], EEF_FRAME_FROM_FK)
            rotation_6d = np.concatenate((rotation[..., :, 0], rotation[..., :, 1]), axis=-1)
            poses.append(np.concatenate((xyz, rotation_6d), axis=-1))
        output = np.concatenate(poses, axis=-1).astype(np.float32, copy=False)
        if not np.isfinite(output).all():
            raise ValueError(f"{self._robot} TCP pose FK produced NaN or infinity")
        return output
