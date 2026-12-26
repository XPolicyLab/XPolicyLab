"""Model-facing arm-pose and scalar-gripper operations."""
from __future__ import annotations

from XPolicyLab.policy.HoloAgent_1_preview.agent.context.prompt import PromptContribution
from XPolicyLab.policy.HoloAgent_1_preview.agent.execution.scheduler import ToolExecutionPolicy
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.contracts import EnvironmentState, RequestRejected
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.toolkit import ToolOutput, ToolProvider, ToolSpec, bind_tools, schema
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.gripper.contracts import MOTION_PROFILES, MOVE_MAX_STEPS, SETTLED_GRASP_MAX_STEPS, GripperRequest, HoldRequest, HomeRequest, MoveRequest
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.gripper.opening import native_opening
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.gripper.motion import ClientPrimitiveBackend, MotionExecutor
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.presentation import round_physical, state_for_model
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.scene.images import horizontal_image_output
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.scene.perception import snapshot_images, snapshot_metadata

POSE6 = {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6,
         "description": "Absolute world grasp-site [x,y,z,roll,pitch,yaw]; metres and fixed-axis XYZ radians, R=Rz(yaw)@Ry(pitch)@Rx(roll)."}
OPENING = {"type": "number", "minimum": 0, "maximum": 1, "description": "Normalized opening: 0=closed, 1=open."}
NAMES = ("move", "grasp", "release", "hold")
_DEFAULT_STEPS = object()


def tool_policies():
    return {name: ToolExecutionPolicy(resource_key="episode", return_mode="background",
            concurrency="exclusive", mutates_world=True) for name in (*NAMES, 'home')}


def tool_specs(arms, *, opening_models=None, settle_close=False, contact_preflight=False, joint_home=False):
    opening_models = opening_models or {}
    if opening_models and set(opening_models) != set(arms):
        raise ValueError("Opening calibration must cover all tool arms")
    opening_key = "gripper_opening_m" if opening_models else "gripper"
    opening = ({"type": "number", "minimum": 0,
                "maximum": max(m["max_opening_m"] for m in opening_models.values()),
                "description": "Full inward pad gap in metres; 0 requests native preload closure. Omit to retain the drive target."}
               if opening_models else OPENING)
    arm = {"type": "string", "enum": list(arms)}

    def targets(properties=None, required=()):
        return {"type": "array", "minItems": 1, "maxItems": len(arms),
                "items": schema({"arm": arm, **(properties or {})}, ("arm", *required))}

    budget = {"type": "integer", "minimum": 1, "maximum": MOVE_MAX_STEPS, "default": MOVE_MAX_STEPS}
    position_tolerance = {"type": "number", "minimum": .001, "maximum": .1}
    orientation_tolerance = {"type": "number", "minimum": .02, "maximum": .5}

    def gripper_spec(name, verb):
        settled = bool(opening_models) and settle_close and name == "grasp"
        limit = SETTLED_GRASP_MAX_STEPS if settled else 12
        budget_note = (f"Stop when all measured pad gaps settle; steps is a shared upper bound 1..{limit}"
                       if settled else "Shared control-step budget 1..12")
        return ToolSpec(name,
            f"{verb} selected grippers while holding fresh arm poses. Reports executed control steps and measured opening; object attachment or release must be verified from observations. Returns snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available; inspect the object effect. {budget_note}; unlisted arms hold.",
            schema({"targets": targets({"opening_m": opening} if opening_models and name == "release" else {}),
                    "steps": {"type": "integer", "minimum": 1, "maximum": limit, "default": limit if settled else 6}}, ("targets",)))

    profiles = "; ".join(
        f"{name}: {limits.max_step_m:g}m increments/{limits.position_tolerance_m:g}m position/{limits.orientation_tolerance_rad:g}rad orientation tolerance"
        for name, limits in MOTION_PROFILES.items()
    )
    specs = [
        ToolSpec("move",
            "Move coordinated arms to absolute world grasp-site poses [x,y,z,roll,pitch,yaw], in metres and fixed-axis XYZ radians (R=Rz(yaw)@Ry(pitch)@Rx(roll)). All six values are required; both position and orientation are checked against the original goal and its tolerances. Copy the measured orientation to translate without reorienting, or the measured position to rotate in place. Omitted gripper preserves the previous command; a supplied opening applies during motion, not after arrival. "
            f"Profiles: {profiles}. Profiles add no offset. Tolerances define final arrival around the original goal. On supported backends, a rejected waypoint may trigger one search for a temporary execution goal within 80% of those tolerances. Native waypoint IK remains strict; arrival still uses measured error from the original goal. There is no automatic return to the exact center or coarse-to-fine phase. Inspect goal_recovery and per-arm execution_target_position/execution_target_quaternion when recovery occurs. Position and orientation interpolate together; one goal does not express 'move then rotate'. Use separate calls and inspect completed feedback before dependent actions. Rotation consumes displacement budget. These are target bounds, not collision guarantees. Unlisted arms hold; target list order is not a sequence. Inspect feedback.pose_reached, targets_reached, per-arm opening_reached, steps_executed and stop_reason. A calibrated explicit opening is tracked within the same max_steps budget; after pose arrival the arm holds while the opening continues. opening_stalled/opening_unavailable are not target completion or contact evidence. Omitted opening retains the complete drive intent without requiring a held object to close to zero. Pose arrival is not object contact. Returns state, feedback, snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available.",
            schema({"profile": {"type": "string", "enum": list(MOTION_PROFILES), "default": "standard"},
                    "targets": targets({"pose": POSE6, opening_key: opening}, ("pose",)),
                    "max_steps": budget, "position_tolerance_m": position_tolerance,
                    "orientation_tolerance_rad": orientation_tolerance}, ("targets",))),
        gripper_spec("grasp", "Close"), gripper_spec("release", "Open"),
        ToolSpec("hold",
            "Advance physics holding measured arm poses and existing gripper commands. steps=1..40; native termination stops early. Returns snapshot_id and the first scene camera RGB image when available. Inspect completed feedback and images; this consumes action steps.",
            schema({"steps": {"type": "integer", "minimum": 1, "maximum": 40, "default": 1}})),
    ]
    if contact_preflight:
        from dataclasses import replace
        specs[0] = replace(specs[0], description=specs[0].description +
            " For near-object approaches, descents and lifts use approach or precision: these profiles require "
            "whole-line IK preflight, with no fallback or partial route on preflight rejection. Standard is incremental.")
    if opening_models:
        from dataclasses import replace
        notes = {
            "move": " gripper_opening_m is a full pad gap in metres; omit to retain the drive target.",
            "release": " Optional opening_m per target requests a partial opening in metres; omission opens fully.",
        }
        specs = [replace(spec, description=spec.description.replace("gripper_targets", "gripper_openings_m")
                         + notes.get(spec.name, "")) for spec in specs]
    if joint_home:
        specs.append(ToolSpec('home',
            "Return the selected empty arm(s) to this episode's measured initial joints. Verify release and "
            "clear the swing path first. A low arm lifts along a preflighted line before swinging. Keeps "
            "gripper commands; an unselected arm holds. Check feedback.reached and stop_reason. No task verdict.",
            schema({'arm': {'type': 'string', 'enum': [*arms, 'both'], 'default': 'both'}})))
    return specs


class GripperTools(ToolProvider):
    provider_id = "gripper"

    def __init__(self, episode, *, names=NAMES, settle_close=False, contact_preflight=False, enable_home=False):
        if not names or len(set(names)) != len(names) or not set(names) <= set(NAMES):
            raise ValueError("Select distinct supported gripper tools")
        self.names = tuple(names)
        self.episode = episode
        self.opening_models = episode.description.environment.metadata.get("gripper_opening_models", {})
        self.settle_close = settle_close and bool(self.opening_models)
        self.contact_preflight = contact_preflight and bool(episode.description.environment.metadata.get('pose_path_preflight'))
        env = episode.description.environment
        if (enable_home and env.metadata.get('joint_home') and env.metadata.get('pose_path_preflight')
                and {arm.name for arm in env.arms} == {'left', 'right'}
                and all('joints' in arm.control.commands for arm in env.arms)):
            self.names += ('home',)

    @property
    def prompt_contributions(self):
        names = self.names
        return (PromptContribution(system=(
            "Gripper operation labels (not fixed callable names): " + ", ".join(names) + ". "
            "Tool schemas define parameters, defaults, limits and returned evidence. "
            "Read each arm's control_frame and grasp_site_description in the environment description. "
            "call_ok reports call validity, not motion or object success. "
            "Direct feedback reports the whole call: steps_executed counts accepted control commands; executed_native_steps counts environment steps. "
            "Read state.native_steps, state.ended and remaining_steps for episode progress. "
            "Environment state uses arms[arm].control_pose, joints, gripper (normalized measured opening) and gripper_command (complete normalized drive intent, retained across accepted actions). "
            "When metric calibration is available, arm metadata.gripper_opening_m is the actual signed pad gap in metres; gripper_target_opening_m describes the retained intent, and gripper_applied_target_opening_m describes the native slew-limited target. "
            "To preserve grip, omit the gripper argument; copying measured opening changes the command. "
            "control_pose and feedback.actual_position measure the registered grasp site. State control_pose keeps its position and wxyz quaternion; move inputs and feedback.arms[arm].target_pose/actual_pose use six values in metres and XYZ radians. Grasp-site arrival does not establish object attachment. "
            "Direct action snapshot_id identifies the returned RGB observation. camera_calibration contains same-frame intrinsic_K and T_world_from_optical for calibrated cameras; disabled or unsupported cameras have no metric calibration. An artifact_error means observation delivery failed, not that acknowledged motion failed; do not repeat an action to recover its images."
        ), source="tools/gripper"),)

    def get_tools(self):
        return self._bind_tools()

    def get_declared_tools(self):
        return self._bind_tools()

    def _bind_tools(self):
        specs = tool_specs([arm.name for arm in self.episode.description.environment.arms],
                           opening_models=self.opening_models, settle_close=self.settle_close,
                           contact_preflight=self.contact_preflight, joint_home='home' in self.names)
        return bind_tools([spec for spec in specs if spec.name in self.names], provider_id=self.provider_id,
                          handlers={name: getattr(self, name) for name in self.names}, invoke=self.invoke)

    def invoke(self, handler, **arguments):
        return self.episode.invoke(handler, **arguments)

    def action_output(self, reply, *, cameras=None):
        self.episode.publish(reply)
        image_error = None
        image_metadata = {"image_cameras": []}
        snapshot = reply.snapshot
        try:
            if cameras != [] and self.episode.description.environment.cameras:
                snapshot = self.episode.observation(cameras)
            images = [] if snapshot is None or cameras == [] else snapshot_images(
                self.episode.env, snapshot, cameras, mirror=self.episode.artifact_mirror,
                image_size=self.episode.image_size
            )
            if images:
                image_metadata = snapshot_metadata(snapshot, [image.name for image in images],
                                                   mirror=self.episode.artifact_mirror,
                                                   image_size=self.episode.image_size)
                image_metadata["image_cameras"] = [image.name for image in images]
                view = horizontal_image_output(ToolOutput(extra=image_metadata, images=images),
                                               layout=self.episode.image_layout)
                images, image_metadata = view.images, view.extra
        except Exception as error:  # noqa: BLE001 - image transport must not replay acknowledged physical work.
            images = []
            image_metadata = {"image_cameras": []}
            image_error = f"{type(error).__name__}: {error}"
        return ToolOutput(extra={"state": state_for_model(self.episode.state.model_dump(mode="json")),
            "remaining_steps": self.episode.remaining_steps, "feedback": round_physical(reply.feedback),
            **({"artifact_error": error} if (error := reply.artifact_error or image_error) else {}),
            "snapshot_id": None if snapshot is None else snapshot["snapshot_id"],
            **image_metadata}, images=images)

    def _run_motion_program(self, request, method, *, cameras=None, opening_feedback=None):
        """Run a model-level action by composing primitive service requests.

        ``EnvironmentClient.step`` is the canonical path: the tool program
        owns waypoint generation and stopping policy, while the service only
        executes one physical command at a time.
        """
        self.episode.require_active()
        start_state = self.episode.state.model_copy(deep=True)
        backend = ClientPrimitiveBackend(self.episode.env, start_state, on_reply=self.episode.accept_primitive)
        feedback = getattr(MotionExecutor(backend), method)(request)
        if opening_feedback:
            feedback["opening_requests"] = opening_feedback
        reply = backend.last_reply
        if reply is None:
            if feedback.get('stop_reason') == 'preflight_rejected' or (method == 'home' and feedback['no_execution']):
                return ToolOutput(extra={'state': state_for_model(start_state.model_dump(mode='json')),
                    'remaining_steps': self.episode.remaining_steps, 'feedback': round_physical(feedback),
                    'snapshot_id': None, 'image_cameras': []})
            raise RequestRejected("The motion program did not execute a primitive step")
        # Several primitive receipts form one model tool result.  Publish only
        # the final receipt once and attach the aggregate tool feedback.
        reply = reply.model_copy(update={
            "state_before": start_state,
            "feedback": feedback,
        })
        return self.action_output(reply, cameras=cameras)

    def _metric_targets(self, targets, *, key="gripper_opening_m"):
        converted, feedback = [], {}
        for target in targets:
            row = dict(target)
            if self.opening_models and "gripper" in row:
                raise RequestRejected("Use gripper_opening_m in metres; native gripper is not a tool parameter")
            if key in row:
                model = self.opening_models.get(row["arm"])
                if model is None:
                    raise RequestRejected("This arm has no metric opening calibration")
                row["gripper"], feedback[row["arm"]] = native_opening(row.pop(key), model)
            converted.append(row)
        return converted, feedback

    def move(self, targets, profile="standard", max_steps=MOVE_MAX_STEPS,
                position_tolerance_m=None, orientation_tolerance_rad=None):
        targets, opening_feedback = self._metric_targets(targets)
        request = MoveRequest(profile=profile, targets=targets, max_steps=max_steps,
                              preflight=self.contact_preflight and profile in {'approach', 'precision'},
                              position_tolerance_m=position_tolerance_m,
                              orientation_tolerance_rad=orientation_tolerance_rad)
        return self._run_motion_program(request, "move",
                                        cameras=self._action_cameras([target.arm for target in request.targets]),
                                        opening_feedback=opening_feedback)

    def _action_cameras(self, arms):
        cameras = self.episode.description.environment.cameras
        scene = [camera.name for camera in cameras if camera.role == "scene"]
        wrists = [camera.name for camera in cameras
                  if camera.role == "wrist" and (len(self.episode.description.environment.arms) == 1
                                                 or any(arm in camera.name for arm in arms))]
        return scene[:1] + wrists or [camera.name for camera in cameras[:1]]

    def _gripper(self, targets, action, steps):
        if action == "grasp" and any(set(target) != {"arm"} for target in targets):
            raise RequestRejected("grasp takes arm names only and preserves the closing preload")
        targets, opening_feedback = self._metric_targets(targets, key="opening_m")
        request = GripperRequest(arms=[target["arm"] for target in targets], action=action, steps=steps,
                                 settle_close=self.settle_close and action == "grasp",
                                 openings={target["arm"]: target["gripper"] for target in targets if "gripper" in target})
        return self._run_motion_program(request, "gripper", cameras=self._action_cameras(request.arms),
                                        opening_feedback=opening_feedback)

    def grasp(self, targets, steps=_DEFAULT_STEPS):
        if steps is _DEFAULT_STEPS:
            steps = SETTLED_GRASP_MAX_STEPS if self.settle_close else 6
        return self._gripper(targets, "grasp", steps)

    def release(self, targets, steps=6):
        return self._gripper(targets, "release", steps)

    def hold(self, steps=1):
        cameras = [camera.name for camera in self.episode.description.environment.cameras if camera.role == "scene"]
        request = HoldRequest(steps=steps)
        return self._run_motion_program(request, "hold", cameras=cameras[:1] or None)

    def home(self, arm='both'):
        if 'home' not in self.names:
            raise RequestRejected('Joint home is unavailable')
        self.episode.require_active()
        names = [item.name for item in self.episode.description.environment.arms]
        if arm != 'both' and arm not in names:
            raise RequestRejected('Unknown home arm')
        selected = names if arm == 'both' else [arm]
        initial = EnvironmentState.model_validate(self.episode.env.record(0)['state'])
        request = HomeRequest(initial_joints={name: initial.arms[name].joints for name in selected},
                              **self.episode.description.environment.metadata['joint_home'])
        return self._run_motion_program(request, 'home', cameras=self._action_cameras(selected))
