"""Online EEF control for the fixed laptop and headphones task."""
from collections.abc import Mapping
from dataclasses import replace
from typing import Any
import json
from pathlib import Path

import numpy as np

from .laptop_episode import run_laptop_episode
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.policy import EefAgentPolicy
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import MotionOutcome
from ..astra_api import responses, model_name
from XPolicyLab.utils.openai_responses import (ReasoningReplayStore, chat_messages_to_responses_input,
    chat_tools_to_responses_tools, responses_to_chat_completion)
from ..model import pose_matrix
from .laptop_motion import plan_from_observation


class LaptopAstraAPI:
    def __init__(self):
        self.reasoning = ReasoningReplayStore()

    def complete(self, messages, tools):
        result = responses({
            "model": model_name(),
            "input": chat_messages_to_responses_input(messages, reasoning_store=self.reasoning),
            "tools": chat_tools_to_responses_tools(tools),
            "parallel_tool_calls": False,
        })
        return responses_to_chat_completion(result, reasoning_store=self.reasoning)


class LaptopPolicy(EefAgentPolicy):
    def __init__(self, *, fit, robot_dir, **kwargs):
        self.cameras = fit["cameras"]
        self.surface_z = fit["surface_z"]
        self.band_grasp_z = fit["band_grasp_z"]
        self.light_band_grasp_z = fit["light_band_grasp_z"]
        self.robot_dir = robot_dir
        super().__init__(planner=self._observed_plan, **kwargs)

    def _bounds(self, label):
        axis = label.partition("_")[2]
        if axis in ("x", "y"):
            return -2., 2.
        if axis == "z":
            return self.surface_z - 0.10, self.surface_z + 1.
        return pose.bounds(label)

    def _parse_targets(
        self, raw: Any
    ) -> tuple[dict[str, dict[str, float]] | None, str | None]:
        if not isinstance(raw, Mapping) or not raw:
            return None, (
                "move_eef.targets must be a non-empty object of dimension "
                "name to value"
            )
        valid = pose.labels()
        by_arm: dict[str, dict[str, float]] = {}
        for raw_label, raw_value in raw.items():
            label = str(raw_label)
            if label not in valid:
                return None, (
                    f"unknown dimension {label!r}; valid names: {', '.join(valid)}"
                )
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                return None, (
                    f"value for {label!r} must be a finite number, got {raw_value!r}"
                )
            value = float(raw_value)
            if not np.isfinite(value):
                return None, (
                    f"value for {label!r} must be a finite number, got {raw_value!r}"
                )
            low, high = self._bounds(label)
            if not low <= value <= high:
                return None, (
                    f"target for {label!r} is outside [{low:.4g}, {high:.4g}]"
                )
            arm, _, axis = label.partition("_")
            by_arm.setdefault(arm, {})[axis] = value
        return by_arm, None

    def audit_config(self):
        config = super().audit_config()
        embodiment = config["embodiment"]
        limits = [self._bounds(label) for label in embodiment["labels"]]
        embodiment["low"] = [low for low, _ in limits]
        embodiment["high"] = [high for _, high in limits]
        return config

    def reset(self):
        super().reset()
        self.band_moves = []

    def _band_start(self, observation):
        import cv2

        image = observation.images.get("cam_head")
        if image is None or image.shape[:2] != (480, 640) or not all(
                self._measured_pose(observation, arm) is not None for arm in ("left", "right")):
            return
        mask = (image.max(axis=2) < 76).astype(np.uint8)
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        rings = []
        for i, hole in enumerate(contours):
            parent = hierarchy[0, i, 3]
            if parent < 0:
                continue
            outer = contours[parent]
            area = cv2.contourArea(hole)
            _, _, w, h = cv2.boundingRect(outer)
            if 32 < min(w, h) and max(w, h) < 205 and area > 120 and 0.12 < area / max(1, cv2.contourArea(outer)) < 0.8:
                rings.append((hole, outer))
        if len(rings) == 1:
            hole, outer = rings[0]
            x, y, width, height = cv2.boundingRect(hole)
            side = 1 if x + width / 2 >= image.shape[1] / 2 else -1
            v = y + height // 3
            def edge(contour):
                region = np.zeros_like(mask)
                cv2.drawContours(region, [contour], -1, 1, cv2.FILLED)
                indices = np.flatnonzero(region[v])
                return indices[-1] if side == 1 else indices[0]
            inner, outside = edge(hole), edge(outer)
            if not 3 <= abs(outside - inner) <= 0.25 * width:
                return
            u, yaw, z = (inner + outside) / 2, 0, self.band_grasp_z
        else:
            crown = self._light_crown(observation)
            if crown is None:
                return
            u, v = crown
            yaw, z = 90, self.light_band_grasp_z

        origin, ray = self._ray("cam_head", u, v, observation)
        xyz = origin + ray * ((z - origin[2]) / ray[2])
        arm = "right" if xyz[0] >= 0 else "left"
        approach = dict(x=xyz[0], y=xyz[1], z=z + 0.08)
        for axes in (dict(pitch_deg=45, roll_deg=0, yaw_deg=0, gripper=1),
                     dict(pitch_deg=0), approach, dict(yaw_deg=yaw),
                     dict(z=z + 0.02), dict(z=z, gripper=0), dict(z=z + 0.075)):
            self.band_moves.append((arm, {f"{arm}_{key}": value for key, value in axes.items()}))

    def _light_crown(self, observation):
        import cv2

        def band_mask(rgb):
            r, g, b = np.moveaxis(rgb.astype(np.int16), 2, 0)
            return ((b > 75) & (b < 227) & (r-b > 3) & (r-b < 28) &
                    (g-b > 1) & (r-g < 14) & (r-g > -8)).astype(np.uint8)

        def plane_projection(camera):
            K, T = self._camera(camera, observation)
            world = np.linalg.inv(T)
            plane = np.column_stack((world[:3, :2], world[:3, 3] + self.band_grasp_z * world[:3, 2]))
            return K @ np.diag([1, -1, -1]) @ plane

        head = plane_projection("cam_head")
        visible = np.zeros((480, 640), np.uint8)
        for name in ("cam_left_wrist", "cam_right_wrist"):
            if name in observation.images:
                warp = head @ np.linalg.inv(plane_projection(name))
                aligned = cv2.warpPerspective(band_mask(observation.images[name]), warp,
                                              (640, 480), flags=cv2.INTER_NEAREST)
                visible |= cv2.dilate(aligned, np.ones((5, 5), np.uint8))
        mask = visible & band_mask(observation.images["cam_head"])
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        crowns = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if not (32 <= w <= 160 and 15 <= h and 1.3 < w / h < 5 and
                    0.15 < cv2.contourArea(contour) / (w * h) < 0.58):
                continue
            arc = np.zeros_like(mask)
            cv2.drawContours(arc, [contour], -1, 1, cv2.FILLED)
            top = np.where(arc[y:y+3])[1]
            u = int(np.median(top))
            if not x + 0.2*w < u < x + 0.85*w:
                continue
            column = np.flatnonzero(arc[:, u])
            crowns.append((u, (column[0] + column[-1]) / 2))
        return crowns[0] if len(crowns) == 1 else None

    def act(self, observation):
        if observation.step == 0:
            self._band_start(observation)
        if self.band_moves:
            arm, target = self.band_moves.pop(0)
            last = self._last_targets.get(arm)
            measured = self._measured_pose(observation, arm)
            if last is None or (measured is not None and np.linalg.norm(measured[:3] - last[:3]) < 0.02
                                and pose.orientation_error_deg(measured[3:], last[3:]) < 12):
                result = self._handle_motion("move_eef", {"targets": target}, observation)
                if result.chunk is not None:
                    result.chunk.meta["trace"]["controller"] = "rgb_band_pick"
                    return result.chunk
            self.band_moves.clear()
        return super().act(observation)

    def _build_tools(self, action_spec):
        tools = super()._build_tools(action_spec)
        move = tools[0]["function"]
        bounds_text = ", ".join(
            f"{label}: [{low:.4g}, {high:.4g}]"
            for label in pose.labels()
            for low, high in [self._bounds(label)]
        )
        move["description"] = move["description"].partition("Per-dimension bounds:")[0] + (
            f"Per-dimension bounds: {bounds_text}."
        )
        move["parameters"]["properties"]["head_pixel"] = {
            "type": "object",
            "description": "Aim the named hand at a visible point in cam_head (640 x 480). "
                           "Give its pixel (u right, v down) and your estimated height z in metres. "
                           "This sets world x,y from the camera ray. Set the actual grasp or hover "
                           "height in targets. Omit z to project onto the RGB-fitted tabletop.",
            "properties": {"arm": {"enum": ["left", "right"], "type": "string"},
                           **{k: {"type": "number"} for k in ("u", "v", "z")}},
            "required": ["arm", "u", "v"],
        }
        pixel = tools[0]["function"]["parameters"]["properties"]["head_pixel"]
        pixel["description"] += (
            " For a precision grasp, mark the SAME feature in both images: supply wrist "
            "(left/right), wrist_uv [u,v] and optional clearance in metres above the "
            "triangulated point. Stereo sets all xyz; omit z in this mode."
        )
        pixel["properties"].update({
            "wrist": {"type": "string", "enum": ["left", "right"]},
            "wrist_uv": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
            "clearance": {"type": "number"},
        })
        return tools

    def _camera(self, camera, observation):
        cal = self.cameras[camera]
        if "mount" in cal:
            transform = pose_matrix(observation.state[cal["ee_key"]]) @ cal["mount"]
        else:
            transform = np.asarray(cal["T"])
        return np.asarray(cal["K"]), transform

    def _state_block(self, observation):
        lines = [super()._state_block(observation)]
        for arm in ("left", "right"):
            values = self._measured_values(observation, arm)
            if values is None:
                continue
            point = np.array([values[k] for k in ("x", "y", "z")])
            for camera in ("cam_head", f"cam_{arm}_wrist"):
                if camera not in observation.images:
                    continue
                K, T = self._camera(camera, observation)
                local = (T[:3, :3].T @ (point - T[:3, 3])) * [1, -1, -1]
                if local[2] <= 0:
                    continue
                u, v, _ = K @ local / local[2]
                h, w = observation.images[camera].shape[:2]
                if 0 <= u < w and 0 <= v < h:
                    lines.append(f"{arm} jaw centre projects to ({u:.0f},{v:.0f}) in {camera}.")
        return "\n".join(lines)

    def _ray(self, camera, u, v, observation):
        image = observation.images[camera]
        if not (0 <= u < image.shape[1] and 0 <= v < image.shape[0]):
            raise ValueError("pixel outside current image")
        K, transform = self._camera(camera, observation)
        ray = transform[:3, :3] @ (np.linalg.solve(K, [u, v, 1]) * [1, -1, -1])
        return transform[:3, 3], ray / np.linalg.norm(ray)

    def _observed_plan(self, *, arm, target_pose):
        return plan_from_observation(self.motion_observation, arm, target_pose, self.surface_z, self.robot_dir)

    def _plan_arm(self, arm, target_pose):
        path, failure = super()._plan_arm(arm, target_pose)
        if failure is not None:
            return path, failure
        steps = self._arm_steps({arm: path})
        current = self._measured_pose(self.motion_observation, arm)
        shift = np.linalg.norm(target_pose[:3] - current[:3])
        turn = pose.orientation_error_deg(target_pose[3:], current[3:])
        remaining = self.motion_observation.remaining_steps
        if remaining is not None and steps > remaining:
            reason = f"motion needs {steps} steps with only {remaining} remaining"
        elif shift < 0.04 and turn < 10 and steps > 2 * self.action_spec.control_hz:
            reason = f"small Cartesian correction requires a {steps}-step joint detour"
        else:
            return path, None
        return None, MotionOutcome(None, f"{reason}. The hand remained in place; choose another approach.")

    def _handle_motion(self, name, arguments, observation):
        self.motion_observation = observation
        estimate = None
        if "head_pixel" in arguments:
            try:
                pixel = arguments["head_pixel"]
                arm = pixel["arm"]
                if arm not in ("left", "right"):
                    raise ValueError("unknown arm")
                origin, ray = self._ray("cam_head", pixel["u"], pixel["v"], observation)
                targets = dict(arguments["targets"])
                if "wrist_uv" in pixel:
                    wrist = pixel["wrist"]
                    if wrist not in ("left", "right"):
                        raise ValueError("unknown wrist")
                    wrist_origin, wrist_ray = self._ray(
                        f"cam_{wrist}_wrist", *pixel["wrist_uv"], observation)
                    lines = np.column_stack((ray, -wrist_ray))
                    distances, _, _, singular = np.linalg.lstsq(lines, wrist_origin - origin, rcond=None)
                    head_point = origin + distances[0] * ray
                    wrist_point = wrist_origin + distances[1] * wrist_ray
                    gap = np.linalg.norm(head_point - wrist_point)
                    if singular[-1] < 0.06 or min(distances) <= 0 or gap > 0.02:
                        return self._repair(f"Stereo rays disagree (gap {gap:.3f} m); "
                                            "reselect the same physical feature or use estimated z.")
                    point = (head_point + wrist_point) / 2
                    estimate = {"point_m": point.tolist(), "ray_gap_m": float(gap)}
                    targets[arm + "_z"] = point[2] + float(pixel.get("clearance", 0))
                else:
                    distance = (float(pixel.get("z", self.surface_z)) - origin[2]) / ray[2]
                    if not np.isfinite(distance) or distance <= 0:
                        raise ValueError("invalid projection plane")
                    point = origin + distance * ray
                targets.update({arm + "_x": point[0], arm + "_y": point[1]})
                arguments = {**arguments, "targets": targets}
            except (KeyError, ValueError, TypeError):
                return self._repair("Invalid head_pixel; use the visible head view and an estimated height.")
        result = super()._handle_motion(name, arguments, observation)
        if estimate is not None and result.chunk is not None:
            result.chunk.meta["trace"]["stereo_fit"] = estimate
        return result


def _policy(*, action_spec, env, task_env):
    fit = json.loads(Path(__file__).with_name("laptop_rgb_calibration.json").read_text())
    docs = (
        "World +z is up, +y faces forward, +x points right. Positions refer to the "
        "centre between the jaws. Zero angles face straight down. Gripper 1 opens and "
        f"0 closes. RGB-fitted tabletop z is about {fit['surface_z']:.3f} m; a flat "
        f"headband was grasped at z={fit['band_grasp_z']:.3f} m. Prefer head_pixel "
        "for aiming; use the same visible feature in head and wrist for stereo. "
        "Check the head view after lifting. If the cradle lies beyond the working "
        "arm, hand off at centre, securing the receiving grip before release. "
        "Thread the elevated headband over the cradle and "
        "check it stays supported. Use the visible free "
        "edge to close the lid. Align the closed laptop edge with the visible "
        "slot and check its support before opening the jaws and returning home."
    )
    policy = LaptopPolicy(
        client=LaptopAstraAPI(),
        action_spec=replace(action_spec, docs=docs),
        fit=fit, robot_dir=Path(env["ROBODOJO_ROOT"]) / "Assets/Robots/x5",
        env={**env, "L4_INSPECT_PLANNER": "astra", "L4_INSPECT_MODEL": env.get("ASTRA_MODEL", "gpt-6-astra"),
             "L4_INSPECT_BASE_URL": env.get("ASTRA_BASE_URL") or env.get("L4_INSPECT_BASE_URL", "https://aidp.bytedance.net/api/modelhub/online"),
             "L4_INSPECT_API_KEY_ENV": "ASTRA_API_KEY,ARK_API_KEY,ARK_API_KEY_BACKUP",
             "L4_INSPECT_PRIOR_TRANSCRIPT": "", "L4_INSPECT_USE_RECIPE": "0"},
    )
    return policy


def run_episode(task_env, model_client):
    run_laptop_episode(task_env, _policy)
