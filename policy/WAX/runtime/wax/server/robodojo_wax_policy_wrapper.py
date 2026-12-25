"""Serve WAX on RoboDojo with three RGB views and 14D absolute ARX control."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from wax.server.robodojo_raw_observation_adapter import (
    RoboDojoRawObservationAdapter,
)
from wax.eval.load_model import load_wax_inference_model
from wax.observation.camera_geometry import (
    ASPECT_PAD_RESIZE_VERSION,
    VIRTUAL_CAMERA,
    WO_VIRTUAL_CAMERA,
)
from wax.observation.joints_eef_32_abs import ROLL_X_90
from wax.observation.mosaic import compose_video
from wax.observation.unified_80_abs import (
    JOINTS_EEF_32_POSITIONS,
    Unified80AbsNormalizer,
)
from wax.observation.zscore_normalization import (
    JointsEEF32AbsNormalizer,
)
from wax.observation.pinhole_reprojection import PINHOLE_REPROJECTION_VERSION
PIPER_JOINT_DIM = 14
from wax.observation.robodojo_eef_control import (
    matrix_to_rotation_6d,
    rotation_6d_to_matrix,
)
from wax.observation.tcp_kinematics import DualArmTcpKinematics
from wax.eval.inference_artifact_manifest import resolve_artifact_asset_dir

_ACTION_KEYS = [
    *[f"action.left_joint_{index}" for index in range(1, 7)],
    "action.left_gripper",
    *[f"action.right_joint_{index}" for index in range(1, 7)],
    "action.right_gripper",
]
_STATE_KEYS = [key.replace("action.", "state.", 1) for key in _ACTION_KEYS]
_EXPECTED_PROXY_IMAGE_COUNT = 3
_TCP_XYZ_ENCODING = "joint_tcpeexyz_20"
_TCP_POSE_STATE_ENCODING = "joint_tcpee_32_state32"
_JOINTS_EEF_32_ABS_ENCODING = "joints_eef_32_abs"
_UNIFIED_80_ABS_ENCODING = "unified_80_abs"
_ABS_ENCODINGS = {_JOINTS_EEF_32_ABS_ENCODING, _UNIFIED_80_ABS_ENCODING}
_JOINT_TCP_EE_32_ENCODING = "joint_tcpee_32"
SUPPORTED_ROBODOJO_ACTION_ENCODINGS = frozenset(
    {
        _JOINT_TCP_EE_32_ENCODING,
        _TCP_POSE_STATE_ENCODING,
        _TCP_XYZ_ENCODING,
        _JOINTS_EEF_32_ABS_ENCODING,
        _UNIFIED_80_ABS_ENCODING,
    }
)
_ACTION_DIMS_BY_ENCODING = {
    _JOINT_TCP_EE_32_ENCODING: 32,
    _TCP_POSE_STATE_ENCODING: 32,
    _TCP_XYZ_ENCODING: 20,
    _JOINTS_EEF_32_ABS_ENCODING: 32,
    _UNIFIED_80_ABS_ENCODING: 80,
}
_TCP_KINEMATICS_ENCODINGS = {
    _TCP_XYZ_ENCODING,
    _TCP_POSE_STATE_ENCODING,
    _JOINTS_EEF_32_ABS_ENCODING,
    _UNIFIED_80_ABS_ENCODING,
}
_ROBODOJO_TCP_URDF_ASSET_ROLE = "robodojo_tcp_kinematics"
_ROBODOJO_ZSCORE_ASSET_ROLE = "joints_eef_32_abs_stats_robodojo"


class RoboDojoWAXPolicyServerWrapper:
    """Serve an exported WAX artifact through RoboDojo's 14-D control API."""

    def __init__(
        self,
        artifact_dir: str | Path,
        *,
        device: str = "cuda",
        unnorm_key: str = "robodojo_arx_x5",
        action_num_inference_steps: int | None = None,
    ) -> None:
        self._artifact_dir = Path(artifact_dir).expanduser().resolve(strict=True)
        if not self._artifact_dir.is_dir():
            raise ValueError(f"RoboDojo WAX artifact must be a directory, got {self._artifact_dir}")

        self._model, self._manifest, _ = load_wax_inference_model(
            self._artifact_dir,
            device,
        )
        model_contract = self._manifest["model"]
        self._model_action_dim = int(model_contract["action_dim"])
        self._joint_action_encoding = str(model_contract.get("joint_action_encoding", ""))
        if self._joint_action_encoding not in SUPPORTED_ROBODOJO_ACTION_ENCODINGS:
            raise ValueError(
                "RoboDojo WAX supports exactly "
                f"{sorted(SUPPORTED_ROBODOJO_ACTION_ENCODINGS)}, got "
                f"joint_action_encoding={self._joint_action_encoding!r}"
            )
        expected_action_dim = _ACTION_DIMS_BY_ENCODING[self._joint_action_encoding]
        if self._model_action_dim != expected_action_dim:
            raise ValueError(
                f"{self._joint_action_encoding} RoboDojo WAX requires "
                f"action_dim={expected_action_dim}, got {self._model_action_dim}"
            )
        self._action_chunk_size = int(model_contract["action_horizon"])
        parameters = self._manifest["model_setting"]["parameters"]
        if self._joint_action_encoding != _UNIFIED_80_ABS_ENCODING:
            raise ValueError("WAX requires the unified 80D action layout")
        self._abs_normalizer = self._load_abs_normalizer(parameters)
        self._state_as_action_token = bool(getattr(self._model, "state_as_action_token", False))
        self._shared_eef = None
        shared_contract = parameters.get("shared_eef_xyz")
        if shared_contract is not None:
            from wax.observation.shared_eef_normalization import SharedEEFNormalizer

            if not isinstance(self._abs_normalizer, Unified80AbsNormalizer):
                raise ValueError("Shared EEF normalization requires unified80")
            stats_dir = resolve_artifact_asset_dir(self._manifest, self._artifact_dir, role="shared_eef_xyz_stats")
            filename = shared_contract.get("filename")
            if shared_contract.get("asset_role") != "shared_eef_xyz_stats" or not isinstance(filename, str):
                raise ValueError("Invalid shared EEF artifact asset")
            self._shared_eef = SharedEEFNormalizer(stats_dir / filename)
            if self._shared_eef.metadata != shared_contract.get("metadata"):
                raise ValueError("Shared EEF statistics do not match the artifact contract")
        self._shared_gripper = None
        gripper_contract = parameters.get("shared_gripper")
        if gripper_contract is not None:
            from wax.observation.shared_gripper_normalization import SharedGripperNormalizer

            if not isinstance(self._abs_normalizer, Unified80AbsNormalizer):
                raise ValueError("Shared gripper normalization requires unified80")
            if gripper_contract.get("asset_role") != "shared_gripper_stats":
                raise ValueError("Invalid shared gripper artifact asset")
            stats_dir = resolve_artifact_asset_dir(self._manifest, self._artifact_dir, role="shared_gripper_stats")
            self._shared_gripper = SharedGripperNormalizer(stats_dir / gripper_contract["filename"])
            if self._shared_gripper.metadata != gripper_contract.get("metadata"):
                raise ValueError("Shared gripper statistics do not match the artifact contract")
        eef = parameters.get("robodojo_eef")
        self._eef_reference_point = "tcp"
        if eef is not None:
            EEF_CONTRACT = "robodojo_link6_current_camera_wax_v1"

            if eef != dict(type="wax", reference_point="arm_endpoint", version=EEF_CONTRACT):
                raise ValueError("Unsupported RoboDojo EEF reference contract")
            if not isinstance(self._abs_normalizer, Unified80AbsNormalizer):
                raise ValueError("RoboDojo wax requires unified80 normalization")
            native_stats = self._abs_normalizer.native.stats
            if native_stats.get("eef_contract") != EEF_CONTRACT or native_stats.get("complete") is not True:
                raise ValueError("RoboDojo wax normalization has a different EEF contract")
            self._eef_reference_point = "arm_endpoint"
        if self._state_as_action_token and (self._shared_eef is None or eef is None):
            raise ValueError("WAX RoboDojo requires shared EEF and arm-endpoint metadata")
        codec_metadata = self._manifest.get("action_codec")
        expected_action_contract = (
            self._abs_normalizer.metadata if self._abs_normalizer is not None else self._codec.metadata.to_dict()
        )
        if self._shared_eef is not None:
            expected_action_contract = {**expected_action_contract, "shared_eef_xyz": self._shared_eef.metadata}
        if self._shared_gripper is not None:
            expected_action_contract = {**expected_action_contract, "shared_gripper": self._shared_gripper.metadata}
        if codec_metadata != expected_action_contract:
            raise ValueError("RoboDojo WAX artifact action codec does not match its parameters")

        preprocessing = parameters.get("image_preprocessing")
        if not isinstance(preprocessing, dict):
            raise ValueError("RoboDojo WAX artifact is missing image_preprocessing")
        if tuple(preprocessing.get("camera_order", ())) != ("left", "right", "middle"):
            raise ValueError("RoboDojo WAX requires camera order [left, right, middle]")
        if preprocessing.get("input_color_space") != "bgr" or preprocessing.get("output_color_space") != "rgb":
            raise ValueError("RoboDojo WAX artifact must use BGR-to-RGB image preprocessing")
        self._image_size = tuple(int(value) for value in preprocessing["output_size"])
        preprocessing_version = preprocessing.get("version")
        if preprocessing_version == PINHOLE_REPROJECTION_VERSION:
            self._camera_type = VIRTUAL_CAMERA
            self._virtual_camera_intrinsic = np.asarray(preprocessing["output_intrinsic"], dtype=np.float64).tolist()
            self._target_aspect = None
        elif preprocessing_version == ASPECT_PAD_RESIZE_VERSION:
            if preprocessing.get("camera_type") != WO_VIRTUAL_CAMERA:
                raise ValueError("RoboDojo no-virtual-camera artifact camera_type is invalid")
            self._camera_type = WO_VIRTUAL_CAMERA
            self._virtual_camera_intrinsic = None
            self._target_aspect = [float(value) for value in preprocessing["target_aspect"]]
        else:
            raise ValueError("RoboDojo WAX artifact image preprocessing is unsupported")
        self._observation_adapter = RoboDojoRawObservationAdapter(
            preprocessing,
            require_env_origin=self._joint_action_encoding in _TCP_KINEMATICS_ENCODINGS,
        )
        artifact_sampler_steps = int(self._manifest["sampler"]["num_inference_timesteps"])
        if artifact_sampler_steps <= 0:
            raise ValueError("RoboDojo WAX artifact sampler timestep count must be positive")
        if action_num_inference_steps is not None and (
            isinstance(action_num_inference_steps, bool) or int(action_num_inference_steps) <= 0
        ):
            raise ValueError("action_num_inference_steps must be a positive integer or None")
        self._sampler_steps = (
            artifact_sampler_steps if action_num_inference_steps is None else int(action_num_inference_steps)
        )
        logging.info(
            "RoboDojo WAX action sampler steps: effective=%d artifact=%d override=%s",
            self._sampler_steps,
            artifact_sampler_steps,
            action_num_inference_steps,
        )
        self._unnorm_key = str(unnorm_key)
        self._tcp_kinematics, self._robodojo_base_to_world = self._load_tcp_kinematics(parameters)
        if getattr(self._model, "camera_layout", None) != "piper_mosaic":
            raise ValueError("RoboDojo WAX artifact must use camera_layout='piper_mosaic'")
        if int(getattr(self._model, "action_horizon", -1)) != self._action_chunk_size:
            raise ValueError("Loaded WAX action horizon does not match artifact")
        if int(getattr(self._model, "action_dim", -1)) != self._model_action_dim:
            raise ValueError("Loaded WAX action dimension does not match artifact")
        expected_proprio_dim = (
            80
            if self._joint_action_encoding == _UNIFIED_80_ABS_ENCODING
            else (
                32
                if self._joint_action_encoding in {
                    _TCP_POSE_STATE_ENCODING,
                    _JOINTS_EEF_32_ABS_ENCODING,
                }
                else 20 if self._joint_action_encoding == _TCP_XYZ_ENCODING else PIPER_JOINT_DIM
            )
        )
        if not self._state_as_action_token and (
            not bool(getattr(self._model, "proprio_enabled", False))
            or int(getattr(self._model, "proprio_dim", -1)) != expected_proprio_dim
        ):
            raise ValueError(f"RoboDojo WAX requires {expected_proprio_dim}-D proprio conditioning")

    def _load_abs_normalizer(self, parameters: dict[str, Any]) -> JointsEEF32AbsNormalizer | Unified80AbsNormalizer:
        contracts = parameters.get("joints_eef_32_abs_stats")
        contract = contracts.get("robodojo") if isinstance(contracts, dict) else None
        if not isinstance(contract, dict):
            raise ValueError("joints_eef_32_abs artifact is missing RoboDojo z-score metadata")
        if contract.get("asset_role") != _ROBODOJO_ZSCORE_ASSET_ROLE:
            raise ValueError("joints_eef_32_abs RoboDojo z-score asset role is invalid")
        filename = contract.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ValueError("joints_eef_32_abs RoboDojo z-score filename is invalid")
        stats_dir = resolve_artifact_asset_dir(
            self._manifest,
            self._artifact_dir,
            role=_ROBODOJO_ZSCORE_ASSET_ROLE,
        )
        normalizer_class = (
            Unified80AbsNormalizer
            if self._joint_action_encoding == _UNIFIED_80_ABS_ENCODING
            else JointsEEF32AbsNormalizer
        )
        return normalizer_class(
            stats_dir / filename,
            expected_dataset_name="robodojo",
            horizon=self._action_chunk_size,
        )

    def _load_tcp_kinematics(
        self,
        parameters: dict[str, Any],
    ) -> tuple[DualArmTcpKinematics | None, np.ndarray | None]:
        """Load ARX FK assets only when the model state contains TCP pose."""

        if self._joint_action_encoding not in _TCP_KINEMATICS_ENCODINGS:
            return None, None
        expected_action_dim = _ACTION_DIMS_BY_ENCODING[self._joint_action_encoding]
        if self._model_action_dim != expected_action_dim:
            raise ValueError(
                f"{self._joint_action_encoding} RoboDojo WAX requires "
                f"action_dim={expected_action_dim}, got {self._model_action_dim}"
            )
        contract = parameters.get("tcp_xyz_kinematics")
        if not isinstance(contract, dict):
            raise ValueError("TCP-state RoboDojo WAX artifact is missing tcp_xyz_kinematics")
        arx_contract = contract.get(_ROBODOJO_TCP_URDF_ASSET_ROLE)
        if not isinstance(arx_contract, dict) or arx_contract.get("asset_role") != _ROBODOJO_TCP_URDF_ASSET_ROLE:
            raise ValueError("TCP-state RoboDojo WAX ARX TCP URDF metadata is invalid")
        filename = arx_contract.get("filename")
        if not isinstance(filename, str) or not filename:
            raise ValueError("TCP-state RoboDojo WAX ARX TCP URDF filename is invalid")
        base_to_world = np.asarray(contract.get("robodojo_base_to_world"), dtype=np.float32)
        if base_to_world.shape != (4, 4) or not np.isfinite(base_to_world).all():
            raise ValueError("TCP-state RoboDojo WAX base-to-world transform is invalid")
        asset_dir = resolve_artifact_asset_dir(
            self._manifest,
            self._artifact_dir,
            role=_ROBODOJO_TCP_URDF_ASSET_ROLE,
        )
        urdf_path = asset_dir / filename
        if not urdf_path.is_file():
            raise FileNotFoundError(f"TCP-state RoboDojo WAX TCP URDF is missing: {urdf_path}")
        return DualArmTcpKinematics(urdf_path, robot="robodojo_arx_x5a"), base_to_world

    def _resolve_base_to_ego(self, example: dict[str, Any]) -> np.ndarray:
        """Use the head-camera extrinsic supplied by the simulator proxy."""

        assert self._robodojo_base_to_world is not None
        direct = example.get("t_base2ego")
        world_to_head = example.get("t_world2head")
        if direct is not None and world_to_head is not None:
            raise ValueError("RoboDojo request must provide only one of t_base2ego or t_world2head")
        if direct is not None:
            matrix = np.asarray(direct, dtype=np.float32)
        elif world_to_head is not None:
            matrix = np.asarray(world_to_head, dtype=np.float32) @ self._robodojo_base_to_world
        else:
            raise ValueError(
                "TCP-state RoboDojo WAX requires current head extrinsic: "
                "send t_world2head (CV world-to-camera) or t_base2ego with each request"
            )
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError("RoboDojo head extrinsic must resolve to one finite [4, 4] matrix")
        return matrix


    @property
    def metadata(self) -> Dict[str, Any]:
        """Contract consumed by the target RoboDojo XPolicyLab client."""
        metadata = {
            "env": "wax_policy_server",
            "ckpt_path": str(self._artifact_dir),
            "action_chunk_size": self._action_chunk_size,
            "available_unnorm_keys": [self._unnorm_key],
            "default_unnorm_key": self._unnorm_key,
            "action_format": "piper_joint_qpos",
            "joint_action_encoding": self._joint_action_encoding or "joint_tcpee_32",
            "action_keys": list(_ACTION_KEYS),
            "state_keys": list(_STATE_KEYS),
            "normalize_state_action": True,
            "proprio_enabled": True,
            "observation_image_size": list(self._image_size),
            "image_geometry_mode": self._camera_type,
            "camera_layout": "piper_mosaic",
            "action_num_inference_steps": self._sampler_steps,
            "requires_t_world2head": self._tcp_kinematics is not None,
            # Additive advertisement: tells the opt-in EEF-control proxy that
            # ``eef_ee_poses`` will accompany ``actions`` in every response.
            "provides_eef_ee_poses": False,
            "requires_eef_control": bool(self._manifest["model"].get("requires_eef_control")),
        }
        metadata.update(self._observation_adapter.metadata)
        memory = getattr(self._model, "memory_config", None)
        if memory is not None:
            metadata["video_memory"] = {
                "enabled": True,
                "num_history_frames": memory.num_history_frames,
                "stride": memory.stride,
                "source_fps": memory.source_fps,
                "camera_layout": "piper_mosaic",
                "camera_order": ["left_wrist", "right_wrist", "head"],
                "image_shape": [3, 256, 320, 3],
                "image_dtype": "uint8",
                "requires_control_step_capture": True,
                "image_preprocessing": self._manifest["model_setting"]["parameters"]["image_preprocessing"],
                "clock": "episode_control_step",
            }
        if self._camera_type == VIRTUAL_CAMERA:
            metadata["virtual_camera_intrinsic"] = self._virtual_camera_intrinsic
        else:
            metadata["camera_type"] = self._camera_type
            metadata["target_aspect"] = self._target_aspect
        return metadata

    @staticmethod
    def _as_rgb_image(value: Any, *, index: int, expected_size: tuple[int, int]) -> Image.Image:
        array = np.asarray(value)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError(f"RoboDojo image[{index}] must be HWC RGB, got shape {array.shape}")
        if array.shape[:2] != (expected_size[1], expected_size[0]):
            raise ValueError(
                f"RoboDojo image[{index}] must have shape "
                f"({expected_size[1]}, {expected_size[0]}, 3), got {array.shape}"
            )
        if np.issubdtype(array.dtype, np.floating):
            if not np.isfinite(array).all():
                raise ValueError(f"RoboDojo image[{index}] contains NaN or infinity")
            array = np.clip(array, 0.0, 1.0)
            array = (array * 255.0 + 0.5).astype(np.uint8)
        elif array.dtype != np.uint8:
            array = array.astype(np.uint8)
        return Image.fromarray(np.ascontiguousarray(array), mode="RGB")

    def _build_sample(self, example: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray]:
        memory_sample = {
            key: example[key] for key in ("memory_images", "memory_frame_offsets", "step_index") if key in example
        }
        example = self._observation_adapter.prepare(example)
        images = example.get("image")
        if not isinstance(images, (list, tuple)) or len(images) != _EXPECTED_PROXY_IMAGE_COUNT:
            raise ValueError("RoboDojo expects image=[head, left_wrist, right_wrist]")
        head, left, right = (
            self._as_rgb_image(image, index=index, expected_size=self._image_size) for index, image in enumerate(images)
        )
        # Convert the simulator order to the mosaic order of left wrist, right wrist, head.
        piper_images = [left, right, head]
        video_tensor, _ = compose_video(
            piper_images,
            "piper_mosaic",
            camera_type=getattr(self, "_camera_type", VIRTUAL_CAMERA),
        )

        state = np.asarray(example.get("state"), dtype=np.float32)
        if state.shape != (PIPER_JOINT_DIM,):
            raise ValueError(f"RoboDojo state must have shape ({PIPER_JOINT_DIM},), got {state.shape}")
        if not np.isfinite(state).all():
            raise ValueError("RoboDojo state contains NaN or infinity")
        q0_abs = np.ascontiguousarray(state[None, :])
        model_state = None
        if self._tcp_kinematics is not None:
            base_to_ego = self._resolve_base_to_ego(example)
            tcp_state = (
                self._tcp_kinematics.tcp_pose_6d(
                    q0_abs,
                    base_to_ego=base_to_ego,
                    **({"reference_point": "arm_endpoint"} if self._eef_reference_point == "arm_endpoint" else {}),
                )
                if self._joint_action_encoding in {
                    _TCP_POSE_STATE_ENCODING,
                    _JOINTS_EEF_32_ABS_ENCODING,
                    _UNIFIED_80_ABS_ENCODING,
                }
                else self._tcp_kinematics.tcp_xyz(q0_abs, base_to_ego=base_to_ego)
            )
            if self._abs_normalizer is not None:
                # Align local end-effector axes without changing the measured position.
                aligned_tcp_state = np.asarray(tcp_state, dtype=np.float32).copy()
                for offset in (3, 12):
                    rotation = rotation_6d_to_matrix(aligned_tcp_state[..., offset : offset + 6])
                    aligned_tcp_state[..., offset : offset + 6] = matrix_to_rotation_6d(rotation @ ROLL_X_90)
                raw_state = np.concatenate((q0_abs, aligned_tcp_state), axis=-1)
                model_state = self._abs_normalizer.normalize_state(raw_state)
            else:
                model_state = np.concatenate((model_state, tcp_state), axis=-1)
        assert model_state is not None
        model_sample = {
            "image": piper_images,
            "video_tensor": video_tensor.astype(np.float32, copy=False),
            "lang": str(example.get("lang", "")),
            "state": model_state,
            **memory_sample,
        }
        if self._joint_action_encoding == _UNIFIED_80_ABS_ENCODING:
            active = np.zeros((self._action_chunk_size, 80), dtype=bool)
            active[:, JOINTS_EEF_32_POSITIONS] = True
            model_sample["action_dim_mask"] = active
            if self._state_as_action_token:
                model_sample["state_dim_mask"] = active[:1].copy()
                model_sample["embodiment_id"] = "arx_x5a"
            if self._shared_eef is not None:
                indices = [14, 15, 16, 23, 24, 25]
                native = self._abs_normalizer.native
                model_sample["state"] = self._shared_eef.rebase(
                    model_state, active[:1], native.mean[indices], 1 / native.scale[indices]
                )
            if self._shared_gripper is not None:
                common = self._shared_gripper
                model_sample["state"][..., [16, 53]] = (np.clip(q0_abs[..., [6, 13]], 0, 1) - common.mean) / common.std
        return model_sample, q0_abs

    def predict_action(
        self,
        examples: List[dict],
        unnorm_key: Optional[str] = None,
        **kwargs: Any,
    ) -> Dict[str, np.ndarray]:
        if unnorm_key not in (None, self._unnorm_key):
            raise ValueError(f"RoboDojo WAX only supports unnorm_key={self._unnorm_key!r}")
        if not isinstance(examples, list) or not examples:
            raise ValueError("examples must be a non-empty list")

        samples: list[dict[str, Any]] = []
        anchors: list[np.ndarray] = []
        for example in examples:
            sample, q0_abs = self._build_sample(example)
            samples.append(sample)
            anchors.append(q0_abs)

        requested_steps = kwargs.pop("num_inference_steps", None)
        legacy_steps = kwargs.pop("num_ddim_steps", None)
        for name, value in (("num_inference_steps", requested_steps), ("num_ddim_steps", legacy_steps)):
            if value is not None and int(value) != self._sampler_steps:
                raise ValueError(
                    f"RoboDojo {name}={value} conflicts with artifact "
                    f"action_num_inference_steps={self._sampler_steps}"
                )
        # Pass the validated denoising step count to the model once.
        output = self._model.predict_action(
            samples,
            num_inference_steps=self._sampler_steps,
            **kwargs,
        )
        model_actions = np.asarray(output.get("normalized_actions"), dtype=np.float32)
        expected_shape = (len(samples), self._action_chunk_size, self._model_action_dim)
        if model_actions.shape != expected_shape:
            raise ValueError(f"WAX normalized_actions must have shape {expected_shape}, got {model_actions.shape}")
        if not np.isfinite(model_actions).all():
            raise ValueError("WAX normalized_actions contain NaN or infinity")
        if self._abs_normalizer is not None:
            # Only the first 14 absolute joint/gripper channels are executed.
            # The last 18 EEF channels remain auxiliary model outputs.
            if self._shared_eef is not None:
                indices = [14, 15, 16, 23, 24, 25]
                native = self._abs_normalizer.native
                model_actions = self._shared_eef.restore_source(
                    model_actions,
                    np.stack([sample["action_dim_mask"] for sample in samples]),
                    native.mean[indices],
                    1 / native.scale[indices],
                )
            if self._shared_gripper is not None:
                common, native = self._shared_gripper, self._abs_normalizer.native
                model_actions = model_actions.copy()
                opening = model_actions[..., [16, 53]] * common.std + common.mean
                model_actions[..., [16, 53]] = (opening - native.mean[[6, 13]]) * native.scale[[6, 13]]
            decoded = self._abs_normalizer.unnormalize_action(model_actions)[..., :PIPER_JOINT_DIM]
        return {"actions": decoded}
