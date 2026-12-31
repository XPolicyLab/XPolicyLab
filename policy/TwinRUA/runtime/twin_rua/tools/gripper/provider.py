"""Model-facing arm-pose and scalar-gripper operations."""
from __future__ import annotations

import os
from copy import deepcopy
from dataclasses import replace
from threading import RLock, local as _thread_local

from twin_rua.context.prompt import PromptContribution
from twin_rua.telemetry.logging import get_logger
from twin_rua.execution.scheduler import ToolExecutionPolicy
from twin_rua.services.environment.contracts import ActionReply, EpisodeInfo, RequestIdentity, RequestRejected
from twin_rua.tools.toolkit import ActionOutcome, ImageAttachment, ToolOutput, ToolProvider, ToolSpec, bind_tools, schema
from twin_rua.tools.gripper.contracts import (
    GRASP_STEPS, MOTION_PROFILES, RELEASE_STEPS, GripperRequest, HoldRequest, MoveRequest, PressRequest, motion_profiles,
)
from twin_rua.tools.gripper.opening import OPENING_ROUNDING_M, _gap, native_opening, normalized_opening_tolerance
from twin_rua.tools.gripper.motion import ClientPrimitiveBackend, MotionExecutor, motion_execution
from twin_rua.tools.presentation import round_physical, state_for_model
from twin_rua.tools.scene.perception import snapshot_images, snapshot_metadata

logger = get_logger("gripper")

POSE6 = {"type": "array", "items": {"type": "number"}, "minItems": 6, "maxItems": 6,
         "description": "Absolute world grasp-site [x,y,z,roll,pitch,yaw]; metres and fixed-axis XYZ radians, R=Rz(yaw)@Ry(pitch)@Rx(roll)."}
OPENING = {"type": "number", "minimum": 0, "maximum": 1, "description": "Normalized opening: 0=closed, 1=open."}
MAX_PREVIEW_CANDIDATES = 8
NAMES = ("move", "grasp", "release", "hold", "press")
# Motion stops after which the requested action did not finish as planned.
INCOMPLETE_STOPS = frozenset({"planning_rejected", "unsafe_motion", "tracking_interrupted", "native_end",
                              "operator_recovery_required",
                              # A whole path that ran only its verified reachable part.
                              "reachable_prefix"})
# The step receipt's recovery facts (StepReceipt) that decide how a failed action may continue.
RECOVERY_FACTS = ("execution_outcome", "stop_confirmed", "requires_operator_recovery")


def tool_policies():
    return {name: ToolExecutionPolicy(resource_key="episode", return_mode="background",
            concurrency="exclusive", mutates_world=True) for name in NAMES}


def tool_specs(arms, *, opening_models=None, profiles=MOTION_PROFILES, normalized_opening_tolerance=None,
               execution="stepwise", safe_path=False, joint_home=False):
    opening_models = opening_models or {}
    wholepath = execution == "wholepath"
    when = "once after the path" if wholepath else "within the same max_steps budget"
    # Without a metric model, a declared tolerance checks the measured 0-1 opening instead.
    tracking = (f"A calibrated explicit opening is tracked {when};"
                if opening_models or normalized_opening_tolerance is None else
                f"An explicit opening is checked against the measured 0-1 opening within "
                f"{normalized_opening_tolerance:g} (opening_basis=measured_normalized_opening), {when}; "
                "a reading the environment does not mark as measured stays unknown;")
    after_arrival = (" a blocked or slipping gripper reports opening_status=not_reached." if wholepath else
                     " after pose arrival the arm holds while the opening continues.")
    # Stepwise waypoint behaviour that one preflighted path does not have.
    waypoint_recovery = ("" if wholepath else
        "On supported backends, a rejected waypoint may trigger one search for a temporary execution goal within 80% "
        "of those tolerances. Native waypoint IK remains strict; arrival still uses measured error from the original "
        "goal. There is no automatic return to the exact center or coarse-to-fine phase. Inspect goal_recovery and "
        "per-arm execution_target_position/execution_target_quaternion when recovery occurs. ")
    rotation_budget = "" if wholepath else "Rotation consumes displacement budget. "
    path = (" One move is one preflighted path: the environment checks the whole path before dispatch, runs it "
            "without intermediate stops and arrival is checked once. The profile increment is a path segment, not "
            "a speed, and increment times max_steps bounds travel. A distant or blocked target may stop at "
            "reachable_prefix, which is not the original goal." if wholepath else "")
    holding = ("holding every arm joint at its measured angle in one command; steps sets its duration in control "
               "periods. An arm resting outside the end-effector workspace is reported in hold_reports and does not "
               "stop the gripper command" if wholepath else "holding fresh arm poses")
    if opening_models and set(opening_models) != set(arms):
        raise ValueError("Opening calibration must cover all tool arms")
    opening_key = "gripper_opening_m" if opening_models else "gripper"
    opening = ({"type": "number", "minimum": 0,
                "maximum": max(m["max_opening_m"] for m in opening_models.values()) + OPENING_ROUNDING_M,
                "description": "Full inward pad gap in metres; 0 requests native preload closure. Omit to retain the drive target."}
               if opening_models else OPENING)
    arm = {"type": "string", "enum": list(arms)}

    def targets(properties=None, required=()):
        return {"type": "array", "minItems": 1, "maxItems": len(arms),
                "items": schema({"arm": arm, **(properties or {})}, ("arm", *required))}

    budget = {"type": "integer", "minimum": 1, "maximum": 24, "default": 24}
    position_tolerance = {"type": "number", "minimum": .001, "maximum": .1}
    orientation_tolerance = {"type": "number", "minimum": .02, "maximum": .5}
    profiles = "; ".join(
        f"{name}: {limits.max_step_m:g}m increments/{limits.position_tolerance_m:g}m position/{limits.orientation_tolerance_rad:g}rad orientation tolerance"
        for name, limits in profiles.items()
    )
    specs = [
        ToolSpec("move",
            "Move coordinated arms to absolute world grasp-site poses [x,y,z,roll,pitch,yaw], in metres and fixed-axis XYZ radians (R=Rz(yaw)@Ry(pitch)@Rx(roll)). All six values are required; both position and orientation are checked against the original goal and its tolerances. Copy the measured orientation to translate without reorienting, or the measured position to rotate in place. Omitted gripper preserves the previous command; a supplied opening applies during motion, not after arrival. "
            f"Profiles: {profiles}. Profiles add no offset. Tolerances define final arrival around the original goal. {waypoint_recovery}Position and orientation interpolate together; one goal does not express 'move then rotate'. Use separate calls and inspect completed feedback before dependent actions. {rotation_budget}These are target bounds, not collision guarantees. Unlisted arms hold; target list order is not a sequence. Inspect feedback.pose_reached, targets_reached, per-arm opening_reached, steps_executed and stop_reason. {tracking}{after_arrival} opening_stalled/opening_unavailable are not target completion or contact evidence. Omitted opening retains the complete drive intent without requiring a held object to close to zero. Pose arrival is not object contact. Returns state, feedback, snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available." + path,
            schema({"profile": {"type": "string", "enum": list(MOTION_PROFILES), "default": "standard"},
                    "targets": targets({"pose": POSE6, opening_key: opening}, ("pose",)),
                    "max_steps": budget, "position_tolerance_m": position_tolerance,
                    "orientation_tolerance_rad": orientation_tolerance}, ("targets",))),
        ToolSpec("grasp",
            f"Close selected grippers while {holding}. Reports executed control steps and measured opening; object attachment or release must be verified from observations. Returns snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available; inspect the object effect. Shared control-step budget 1..16 (default {GRASP_STEPS}). Can stop early on settled jaws when enabled. Verify settlement before lifting. If still_closing, use one brief follow-up grasp (jaw_velocity_settled=false means unconfirmed); unlisted arms hold. Before first execution, verify from the task instruction whether this action mode is permitted and pass policy='allow' with targets, or call policy='disallow' without targets to disable it for the episode in zero steps.",
            {**schema({
                "targets": targets({}),
                "steps": {"type": "integer", "minimum": 1, "maximum": 16, "default": GRASP_STEPS},
                "policy": {
                    "type": "string",
                    "enum": ["allow", "disallow"],
                    "description": "Episode permission tag derived from the task instruction. Pass policy='disallow' without targets to disable this action in zero steps, or pass policy='allow' with targets on first use to confirm it is permitted.",
                },
            }),
             "oneOf": [
                 {"required": ["targets"], "properties": {"policy": {"const": "allow"}}},
                 {"required": ["policy"], "properties": {"policy": {"const": "disallow"}},
                  "not": {"anyOf": [{"required": ["targets"]}, {"required": ["steps"]}]}},
             ]}),
        ToolSpec("release",
            f"Open selected grippers while {holding}. Reports executed control steps and measured opening; object attachment or release must be verified from observations. Returns snapshot_id and final RGB images from the first scene camera and participating arms' wrists when available; inspect the object effect. Shared control-step budget 1..16 (default {RELEASE_STEPS}, with early stop on sustained arrival or stall when enabled and supported); unlisted arms hold.",
            schema({"targets": targets({"opening_m": {**opening, "description": "Optional partial inward pad gap in metres; omit to open fully."}} if opening_models else {}), "steps": {"type": "integer", "minimum": 1, "maximum": 16, "default": RELEASE_STEPS}}, ("targets",))),
        ToolSpec("hold",
            ("Hold every arm joint at its measured angle and existing gripper commands, in one command lasting steps "
             "control periods. steps=1..40; native" if wholepath else
             "Advance physics holding measured arm poses and existing gripper commands. steps=1..40; native")
            + " termination stops early. Returns snapshot_id and the first scene camera RGB image when available. Inspect completed feedback and images; this consumes action steps.",
            schema({"steps": {"type": "integer", "minimum": 1, "maximum": 40, "default": 1}})),
        ToolSpec("press",
            "Execute one complete axial press/click or tap and clean retract cycle on a single arm along a straight line, comparing commanded target vs measured state along the pressing axis vs off-axis deflection. "
            "Use mode='press' (default) for spring-loaded, detent, or push-actuated mechanisms to overcome initial resistance, verify >=4mm surface crossing and stable bottoming, capture bottom-of-press RGB photos BEFORE lifting, and retract cleanly by at least retract_m (default 0.025m). "
            "Use mode='strike' when holding a rigid percussive/tapping tool for a brief impulse contact that stops on first contact onset, captures impact photos, and immediately rebounds without dwelling. "
            "Use mode='insert' for coaxial guarded insertion along axis (preserves current grip, defaults retract_m=0.0 to stay seated, and with search_radius_m up to 0.015m performs bounded radial dither search around entry on premature axial resistance). "
            "On axial_resistance_deep, insertion stops in place. Inspect wrist/head RGB to verify seating before retrying. "
            "On in_hand_slip, insertion stops in place. Check the grip and remeasure the held object's pose before retrying. "
            "Supply optional entry_pose ([x,y,z,roll,pitch,yaw] world grasp-site cleanly above the surface; if omitted with target_pose and the arm is not already aligned upstream along axis, press auto-transits 3cm upstream first) and either axis (default [0,0,-1]) + max_travel_m (default 0.05m) OR target_pose (must match entry orientation within 0.06 rad when entry_pose is given; adds 22mm press / 16mm strike overtravel allowance). "
            "When empty-handed with open jaws in press mode, jaws close cleanly in clear air at entry_pose before descending so fingers cannot straddle a narrow actuator rim; when already holding a tool, in strike mode, or already closed, existing grip is preserved untouched. "
            "Returns bottom-of-press photos ('press_bottom_head', 'press_bottom_<arm>_wrist') followed by post-lift photos ('head', '<arm>_wrist'), an image_sources map ({image_camera: {phase, snapshot_id, camera}}) ready to copy into follow-up queries, and force/feed-lag telemetry. "
            "For follow-up twin_query crops/coordinates, copy (snapshot_id, camera) from image_sources (passing 'press_bottom_<camera>' with that press call's bottom or post-lift snapshot_id is also accepted and routed to press_bottom_snapshot.snapshot_id). "
            "Mechanical bottoming in feedback does not by itself certify scene actuation—always inspect the attached 'press_bottom_*' and post-lift RGB images for secondary confirmation.",
            schema({
                "arm": arm,
                "entry_pose": {**POSE6, "description": "Optional clear-air start [x,y,z,roll,pitch,yaw] above the target; omit to start from current pose."},
                "target_pose": {**POSE6, "description": "Optional target pose defining press line and distance from entry (orientation must match entry within 0.06 rad)."},
                "axis": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3, "default": [0.0, 0.0, -1.0],
                         "description": "World pressing direction vector [ax,ay,az] (normalized internally); default [0,0,-1]."},
                "max_travel_m": {"type": "number", "minimum": 0.005, "maximum": 0.15,
                                 "description": "Maximum travel along axis in metres (default 0.05 if target_pose omitted)."},
                "retract_m": {"type": "number", "minimum": 0.0, "maximum": 0.15,
                              "description": "Retract distance along -axis in metres (default 0.025, min 0.015 for press/strike; default 0.0 for insert so the inserted item stays seated)."},
                "mode": {"type": "string", "enum": ["press", "strike", "insert"], "default": "press",
                         "description": "'press' = verify detent crossing + stable bottom, capture bottom photo, lift; 'strike' = brief tap, capture on contact, immediate rebound; 'insert' = coaxial guarded insertion with optional bounded radial search_radius_m, staying seated by default."},
                "search_radius_m": {"type": "number", "minimum": 0.0, "maximum": 0.015, "default": 0.0,
                                    "description": "Only for mode='insert': optional bounded radial dither radius in metres (up to 0.015m, 6 angles at 60 deg) tried after retracting on verified premature axial contact."},
            }, ("arm",))),
    ]
    specs[-1].input_schema.update({
        "if": {"properties": {"mode": {"const": "insert"}}, "required": ["mode"]},
        "then": {},
        "else": {"properties": {"retract_m": {"minimum": 0.015}, "search_radius_m": {"maximum": 0.0}}},
    })
    if safe_path:
        specs[0] = replace(specs[0], description=specs[0].description +
            " The native planner checks the full move path before dispatch. It checks the swept dual-arm clearance again before each segment. A rejected preflight executes zero native steps.")
    move_help = os.getenv("RD_TOOL_MOVE_HELP", "1").strip().casefold() not in ("0", "false", "off")
    if joint_home:
        params = dict(specs[0].input_schema)
        params["properties"] = {**params["properties"], "max_steps": {**budget, "maximum": 64},
            "return_to_initial": {"type": "boolean", "const": True}}
        params.pop("required", None)
        params["oneOf"] = [
            {"required": ["targets"], "not": {"required": ["return_to_initial"]},
             "properties": {"max_steps": {"maximum": 24}}},
            {"required": ["return_to_initial"],
             "not": {"anyOf": [{"required": [key]} for key in (
                 "targets", "profile", "position_tolerance_m", "orientation_tolerance_rad")]}},
        ]
        home = ("supply only return_to_initial=true and optional max_steps."
                if move_help else
                "supply return_to_initial=true and optionally max_steps (default 64 for this mode, up to 64).")
        specs[0] = replace(specs[0], input_schema=params, description=specs[0].description +
            " To return both arms to their measured initial joints together, " + home +
            " The return preserves both gripper commands and checks the full path.")
    if move_help:
        limits = ("With targets, use 1–24 (default 24). With return_to_initial=true, use 1–64 (default 64)."
                  if joint_home else "Target moves take 1–24 control steps (default 24).")
        specs[0].input_schema["properties"]["max_steps"]["description"] = limits
        specs[0] = replace(specs[0], description=limits + " " + specs[0].description)
    if opening_models:
        notes = {
            "move": " gripper_opening_m is a full pad gap in metres; omit to retain the drive target.",
            "release": " Optional opening_m per target requests a partial opening in metres; omission opens fully.",
        }
        specs = [replace(spec, description=spec.description.replace("gripper_targets", "gripper_openings_m")
                         + notes.get(spec.name, "")) for spec in specs]
    return specs


class GripperTools(ToolProvider):
    provider_id = "gripper"

    def __init__(self, episode, *, names=NAMES):
        if not names or len(set(names)) != len(names) or not set(names) <= set(NAMES):
            raise ValueError("Select distinct supported gripper tools")
        self.names, self.episode = tuple(names), episode
        self._preview_state, self._previews, self._preview_lock = None, {}, RLock()
        self._recently_released_arms, self._action_policy, self._hold_armed = {}, {}, {}
        self._move_stagnation: dict[tuple[str, str], dict] = {}
        self._preview_profiles: dict[str, list[dict]] = {}
        self._rejected_tight_moves: dict[str, dict] = {}
        self._move_tls = _thread_local()
        self.opening_models = episode.description.environment.metadata.get("gripper_opening_models", {})

    @property
    def prompt_contributions(self):
        # Preserve static_system_sha256 by keeping the base label list fixed; press semantics live in its ToolSpec.
        names = tuple(name for name in self.names if name != "press")
        return (PromptContribution(system=(
            "Gripper operation labels (not fixed callable names): " + ", ".join(names) + ". "
            "Tool schemas define parameters, defaults, limits and returned evidence. "
            "Read each arm's control_frame and grasp_site_description in the environment description. "
            "call_ok reports call validity, not motion or object success. "
            "Direct feedback reports the whole call: steps_executed counts accepted control commands; executed_native_steps counts environment steps. "
            "Read state.native_steps and state.ended for episode progress. "
            "Environment state uses arms[arm].control_pose, joints, gripper (normalized measured opening) and gripper_command (complete normalized drive intent, retained across accepted actions). "
            "When metric calibration is available, arm metadata.gripper_opening_m is the actual signed pad gap in metres; gripper_target_opening_m describes the retained intent, and gripper_applied_target_opening_m describes the native slew-limited target. "
            "To preserve grip, omit the gripper argument; copying measured opening changes the command. "
            "control_pose and feedback.actual_position measure the registered grasp site. State control_pose keeps its position and wxyz quaternion; move inputs and feedback.arms[arm].target_pose/actual_pose use six values in metres and XYZ radians. Grasp-site arrival does not establish object attachment. "
            "Direct action snapshot_id identifies the returned RGB observation. camera_calibration contains same-frame intrinsic_K and T_world_from_optical for calibrated cameras; disabled or unsupported cameras have no metric calibration. An artifact_error means observation delivery failed, not that acknowledged motion failed; do not repeat an action to recover its images."
        ), source="tools/gripper"),)

    def get_tools(self):
        metadata = self.episode.description.environment.metadata
        specs = tool_specs([arm.name for arm in self.episode.description.environment.arms],
                           opening_models=self.opening_models,
                           profiles=motion_profiles(metadata.get("motion_profiles")),
                           normalized_opening_tolerance=normalized_opening_tolerance(metadata),
                           execution=motion_execution(metadata),
                           safe_path=bool(metadata.get("safe_path_preview")),
                           joint_home=bool(metadata.get("joint_home")))
        tools = bind_tools([spec for spec in specs if spec.name in self.names], provider_id=self.provider_id,
                           handlers={name: getattr(self, name) for name in self.names}, invoke=self.invoke)
        for tool in tools:
            if tool.name == "move":
                bound_move = tool.handler

                def clamped_move(**args):
                    ms = args.get("max_steps")
                    if isinstance(ms, int) and not isinstance(ms, bool):
                        cap = 64 if args.get("return_to_initial") is True else 24
                        if ms > cap:
                            args = {**args, "max_steps": cap}
                    return bound_move(**args)

                tool.handler = clamped_move
        return tools

    def invoke(self, handler, **arguments):
        before = self.episode.state.state_version
        output = self.episode.invoke(handler, **arguments)
        if output.action is None and not output.success:
            # A program that failed after acknowledged steps did move, whatever its error says.
            uncertain = output.extra.get("execution_uncertain") is True
            if uncertain or self.episode.state.state_version != before:
                executed = "unknown" if uncertain else "some"
                output.action = ActionOutcome(complete=False, executed=executed, stopped=self._stopped(executed))
        return output

    def _stopped(self, executed, facts=None):
        # A stepped simulation does not advance between requests, so a known result leaves it at rest.
        # Physical and device environments confirm the stop in the step receipt (stop_confirmed).
        if executed == "unknown":
            return None
        description = self.episode.description
        simulated = (isinstance(description, EpisodeInfo)
                     and not description.environment.metadata.get("physical_hardware"))
        if simulated:
            return True
        facts = facts or {}
        confirmed = facts.get("stop_confirmed") is True and not facts.get("requires_operator_recovery")
        return True if confirmed else None

    def action_outcome(self, feedback, *, uncertain=False, facts=None) -> ActionOutcome:
        """What the action did, for the replanning execution mode (execution/replanning.py).

        ``facts`` are the last primitive receipt's recovery facts (``StepReceipt``):
        ``execution_outcome`` (``none``, ``partial`` or ``unknown``) says what a refused or
        interrupted command ran, ``stop_confirmed`` lets a physical environment resume by
        replanning, and ``requires_operator_recovery`` leaves recovery to the operator.
        """
        facts = facts or {}
        reason = feedback.get("stop_reason")
        outcome = facts.get("execution_outcome")
        uncertain = uncertain or outcome == "unknown"
        # unsafe_motion is detected on an accepted step, and a refused step may still have run in part:
        # the world moved even when no step was counted.
        executed = ("unknown" if uncertain else "some" if reason == "unsafe_motion" or outcome == "partial"
                    else "none" if feedback.get("no_execution") else "some")
        # A release or explicit opening that missed its target is incomplete; a grasp that stops
        # closing on an object is not.
        missed_opening = feedback.get("action") != "grasp" and any(
            arm.get("opening_reached") is False for arm in (feedback.get("arms") or {}).values())
        closing = feedback.get("action") == "grasp" and any(
            arm.get("jaw_velocity_settled") is False or arm.get("closure", {}).get("outcome") == "still_closing"
            for arm in (feedback.get("arms") or {}).values())
        complete = (not uncertain and not closing and feedback.get("targets_reached") is not False
                    and reason not in INCOMPLETE_STOPS and not missed_opening)
        return ActionOutcome(complete=complete, executed=executed, stopped=self._stopped(executed, facts),
                             operator_required=bool(facts.get("requires_operator_recovery")))

    def action_output(self, reply, *, cameras=None, facts=None, prefix_images=(),
                      prefix_calibration=None, extra_fields=None):
        self.episode.publish(reply)
        image_error = None
        image_metadata = {}
        snapshot = reply.snapshot
        try:
            if cameras != [] and self.episode.description.environment.cameras:
                snapshot = self.episode.observation(cameras)
            post_images = [] if snapshot is None or cameras == [] else snapshot_images(
                self.episode.env, snapshot, cameras, mirror=self.episode.artifact_mirror
            )
            if post_images:
                image_metadata = snapshot_metadata(snapshot, [image.name for image in post_images],
                                                   mirror=self.episode.artifact_mirror)
        except Exception as error:  # noqa: BLE001 - image transport must not replay acknowledged physical work.
            post_images = []
            image_error = f"{type(error).__name__}: {error}"
        images = [*prefix_images, *post_images]
        if prefix_calibration:
            cal = dict(prefix_calibration)
            cal.update(image_metadata.get("camera_calibration", {}))
            image_metadata["camera_calibration"] = cal
        available_cameras = (
            [name for name, frame in (snapshot.get("cameras") or {}).items()
             if isinstance(frame, dict) and frame.get("rgb") is not None]
            if image_error is None and isinstance(snapshot, dict) else []
        )
        image_cameras = [image.name for image in images]
        unattached = [name for name in available_cameras if name not in image_cameras]
        unattached_cameras_note = (
            f"Also saved in this snapshot_id (no capture_scene needed): {unattached}; "
            "query or inspect these saved cameras directly by referencing this snapshot_id."
            if unattached and image_cameras else None
        )
        extra = {
            "state": state_for_model(self.episode.state.model_dump(mode="json"),
                                     twin=getattr(self.episode, "twin", None) is not None),
            "feedback": round_physical(reply.feedback),
            **({"artifact_error": error} if (error := reply.artifact_error or image_error) else {}),
            "snapshot_id": None if snapshot is None else snapshot["snapshot_id"],
            **image_metadata,
            "image_cameras": image_cameras,
            **({"available_cameras": available_cameras} if available_cameras else {}),
            **({"unattached_cameras_note": unattached_cameras_note} if unattached_cameras_note else {}),
        }
        if extra_fields:
            extra.update(round_physical(extra_fields))
        return ToolOutput(extra=extra, images=images,
                          action=self.action_outcome(reply.feedback, facts=facts))

    def _run_motion_program(self, request, method, *, cameras=None, opening_feedback=None,
                            extra_kwargs=None, extra_output=None):
        """Compose waypoints and stopping policy over individual EnvironmentClient.step receipts."""
        self.episode.require_active()
        start_state = self.episode.state.model_copy(deep=True)
        skip_intermediate = os.environ.get("RD_BATCH12_INTERMEDIATE_OFFER_SKIP", "0").strip().casefold() in ("1", "true", "on")
        twin = getattr(self.episode, "twin", None)
        call_kwargs = dict(extra_kwargs or {})
        if method == "return_to_initial" and self.episode.description.environment.metadata.get("safe_path_preview"):
            call_kwargs["initial_arms"] = self.episode.initial_arms
        if skip_intermediate:
            acknowledged = False

            def acknowledge(primitive):
                nonlocal acknowledged
                acknowledged = True
                self.episode.accept_primitive(primitive, offer_twin=False)

            backend = ClientPrimitiveBackend(self.episode.env, start_state, on_reply=acknowledge)

            def offer_last():
                if acknowledged and self.episode.twin is not None and backend.last_reply is not None:
                    self.episode._offer_twin_reply(backend.last_reply)

            try:
                feedback = getattr(MotionExecutor(backend, hold_armed=self._hold_armed, twin=twin), method)(request, **call_kwargs)
            except Exception:
                try:
                    offer_last()
                except Exception as publication_error:
                    logger.warning("Post-error Twin publication failed: %s", publication_error)
                raise
            offer_last()
        else:
            backend = ClientPrimitiveBackend(self.episode.env, start_state, on_reply=self.episode.accept_primitive)
            feedback = getattr(MotionExecutor(backend, hold_armed=self._hold_armed, twin=twin), method)(request, **call_kwargs)
        if opening_feedback:
            feedback["opening_requests"] = opening_feedback
        if isinstance(feedback, dict) and int(feedback.get("executed_native_steps", 0) or 0) > 0:
            self._prune_move_stagnation(self.episode.state)
        reply = backend.last_reply
        if reply is None:
            if feedback.get("no_execution") and feedback.get("stop_reason"):
                reply = self._rejected_reply(feedback)
            else:
                raise RequestRejected("The motion program did not execute a primitive step")
        # The final receipt's recovery facts decide how the executor may continue.
        facts = {key: reply.feedback.get(key) for key in RECOVERY_FACTS}
        # Publish only the final receipt with aggregate tool feedback.
        reply = reply.model_copy(update={"state_before": start_state, "feedback": feedback})
        out_kwargs = extra_output() if callable(extra_output) else (extra_output or {})
        return self.action_output(reply, cameras=cameras, facts=facts, **out_kwargs)

    def _rejected_reply(self, feedback):
        ep = self.episode
        snap = getattr(ep, "latest_snapshot", None)
        return ActionReply(
            identity=RequestIdentity(episode_id=getattr(ep.description, "episode_id", "local"),
                                     request_id="no_execution", sequence=1),
            state_before=ep.state, state_after=ep.state, feedback=feedback, execution_status="rejected",
            snapshot=snap if isinstance(snap, dict) and snap.get("state_version") == ep.state.state_version else None,
        )

    def _metric_targets(self, targets, *, key="gripper_opening_m"):
        converted, feedback = [], {}
        for target in targets:
            row = dict(target)
            if self.opening_models and "gripper" in row:
                raise RequestRejected("Use gripper_opening_m in metres; native gripper is not a tool parameter")
            if key in row:
                arm_name = row.get("arm")
                if not isinstance(arm_name, str) or not arm_name:
                    raise RequestRejected("Each target must specify an arm")
                model = self.opening_models.get(arm_name)
                if model is None:
                    raise RequestRejected("This arm has no metric opening calibration")
                row["gripper"], feedback[arm_name] = native_opening(row.pop(key), model)
            converted.append(row)
        return converted, feedback

    def move(self, targets=None, profile="standard", max_steps=None,
                position_tolerance_m=None, orientation_tolerance_rad=None, return_to_initial=False):
        if return_to_initial is True:
            metadata = self.episode.description.environment.metadata
            if not metadata.get("joint_home"):
                raise RequestRejected("This environment does not support a joint-space return")
            if targets is not None or profile != "standard" or position_tolerance_m is not None or orientation_tolerance_rad is not None:
                raise RequestRejected("A return to initial joints accepts only max_steps")
            max_steps = 64 if max_steps is None else max_steps
            if isinstance(max_steps, float) and max_steps.is_integer():
                max_steps = int(max_steps)
            if type(max_steps) is not int or not 1 <= max_steps <= 64:
                raise RequestRejected("max_steps must be an integer from 1 to 64")
            return self._return_to_initial(max_steps)
        if targets is None:
            raise RequestRejected("Supply move targets or request a return to initial joints")
        import math as _math
        for t in targets:
            if isinstance(t, dict) and isinstance(p := t.get("pose"), (list, tuple)) and len(p) == 6:
                if any(isinstance(a, (int, float)) and not isinstance(a, bool) and _math.isfinite(a) and abs(float(a)) > 2 * _math.pi + 1e-4 for a in p[3:]):
                    raise RequestRejected(
                        "pose[3:] orientation must be Euler XYZ in RADIANS (within [-2*pi, 2*pi] plus 1e-4 rounding allowance, "
                        "e.g. 1.5708 for 90 deg; read control_pose.rpy_xyz_rad), not degrees."
                    )
        max_steps = 24 if max_steps is None else max_steps
        raw_targets = deepcopy(targets)
        targets, opening_feedback = self._metric_targets(targets)
        request = MoveRequest(profile=profile, targets=targets, max_steps=max_steps,
                              position_tolerance_m=position_tolerance_m,
                              orientation_tolerance_rad=orientation_tolerance_rad)
        all_profiles = motion_profiles(self.episode.description.environment.metadata.get("motion_profiles"))
        req_params = request.parameters(all_profiles)
        prof_defaults = all_profiles[request.profile]
        pos_tol = float(req_params.position_tolerance_m)
        ori_tol = float(req_params.orientation_tolerance_rad)
        prior_rejected = {}
        for t in request.targets:
            ent = self._rejected_tight_moves.get(t.arm)
            arm_st = self.episode.state.arms.get(t.arm)
            if (ent is not None and arm_st is not None
                    and self.episode.state.native_steps >= ent["step"]
                    and _math.dist(ent["start_pos"], arm_st.control_pose.position) <= 0.035
                    and abs(arm_st.gripper - ent["opening"]) <= 0.1
                    and _math.dist(t.pose[:3], ent["pose"]) <= 0.015
                    and (pos_tol > ent["pos_tol"] + 1e-6 or ori_tol > ent["ori_tol"] + 1e-6)):
                prior_rejected[t.arm] = deepcopy(ent)
        self._move_tls.raw_targets = raw_targets
        self._move_tls.lift_jaw_obstruction_warnings = None
        pre_rel_arms = set(self._recently_released_arms)
        try:
            lifted_arms, lift_steps_taken, early_out = self._maybe_post_release_vertical_lift(targets)
            lift_jaw_warnings = getattr(self._move_tls, "lift_jaw_obstruction_warnings", None)
        finally:
            self._move_tls.raw_targets = None
            self._move_tls.lift_jaw_obstruction_warnings = None
        if early_out is not None:
            return early_out
        out = self._run_motion_program(request, "move",
                                       cameras=self._action_cameras([target.arm for target in request.targets]),
                                       opening_feedback=opening_feedback)
        fb = out.extra.get("feedback") if isinstance(out.extra, dict) else None
        exec_steps = int(fb.get("executed_native_steps", 0) or 0) if isinstance(fb, dict) else 0
        if exec_steps > 0 or lifted_arms:
            cleared_lift_arms = list(lifted_arms)
            for name in pre_rel_arms - set(self._recently_released_arms):
                if name not in cleared_lift_arms:
                    cleared_lift_arms.append(name)
            cur_arms = self.episode.state.arms
            for t in targets:
                if isinstance(t, dict) and (name := t.get("arm")) in self._recently_released_arms:
                    rel_pos, _ = self._release_record(self._recently_released_arms[name])
                    arm_st = cur_arms.get(name)
                    if arm_st is not None and isinstance(rel_pos, (list, tuple)) and len(rel_pos) >= 3:
                        cur_p = arm_st.control_pose.position
                        dz_rel = float(cur_p[2]) - float(rel_pos[2])
                        xy_drift = _math.dist(cur_p[:2], rel_pos[:2])
                    if (name in lifted_arms or arm_st is None
                            or not (isinstance(rel_pos, (list, tuple)) and len(rel_pos) >= 3)
                            or dz_rel >= 0.035 - 1e-9
                            or (dz_rel >= 0.022 - 1e-9 and xy_drift <= 0.015 + 1e-9)
                            or xy_drift >= 0.035 - 1e-9):
                        self._recently_released_arms.pop(name, None)
                        if name not in cleared_lift_arms:
                            cleared_lift_arms.append(name)
            self._prune_move_stagnation(self.episode.state, cleared_lift_arms=cleared_lift_arms)
        if lift_steps_taken > 0:
            if isinstance(fb, dict):
                fb["no_execution"] = False
            if out.action and out.action.executed == "none":
                out.action = replace(out.action, executed="some", complete=False)
        if isinstance(fb, dict):
            if fb.get("stop_reason") == "planning_rejected":
                fb.setdefault("failed_stage", "requested_target")
                plan_reason = (
                    (fb.get("plan") or {}).get("reason")
                    or (fb.get("stop_evidence") or {}).get("reason")
                    or "planning_rejected"
                )
                if plan_reason == "self_collision":
                    fb["self_collision_advice"] = (
                        "The open fingers or wrist may collide with this arm's own proximal links. "
                        "Rotate wrist yaw or approach from another side and preview the new path."
                    )
                if exec_steps == 0:
                    arm_points = {
                        t["arm"]: tuple(float(v) for v in t["pose"][:3])
                        for t in targets
                        if isinstance(t, dict) and t.get("arm")
                        and isinstance(t.get("pose"), (list, tuple)) and len(t["pose"]) >= 3
                    }
                    self._record_move_stagnation("requested_target", arm_points, fb, self.episode.state)
                    explicit_tightened = (
                        (request.position_tolerance_m is not None
                         and pos_tol < float(prof_defaults.position_tolerance_m) - 1e-6)
                        or (request.orientation_tolerance_rad is not None
                            and ori_tol < float(prof_defaults.orientation_tolerance_rad) - 1e-6)
                    )
                    if (fb.get("failed_stage") == "requested_target"
                            and (request.profile == "precision" or pos_tol <= 0.015 or ori_tol <= 0.045
                                 or explicit_tightened)):
                        for t in request.targets:
                            arm_st = self.episode.state.arms.get(t.arm)
                            start_pos = (
                                tuple(float(v) for v in arm_st.control_pose.position)
                                if arm_st is not None else tuple(float(v) for v in t.pose[:3])
                            )
                            opening = float(arm_st.gripper) if arm_st is not None else 0.0
                            cur = self._rejected_tight_moves.get(t.arm)
                            if (cur is not None
                                    and _math.dist(t.pose[:3], cur["pose"]) <= 0.015
                                    and (arm_st is None or (
                                        _math.dist(cur["start_pos"], start_pos) <= 0.035
                                        and abs(cur["opening"] - opening) <= 0.1
                                    ))):
                                keep_pos = min(cur["pos_tol"], pos_tol)
                                keep_ori = min(cur["ori_tol"], ori_tol)
                                keep_prof = (
                                    cur["profile"]
                                    if (cur["pos_tol"] < pos_tol - 1e-6
                                        or (abs(cur["pos_tol"] - pos_tol) <= 1e-6 and cur["ori_tol"] < ori_tol - 1e-6))
                                    else request.profile
                                )
                                self._rejected_tight_moves[t.arm] = {
                                    "step": self.episode.state.native_steps,
                                    "start_pos": start_pos,
                                    "opening": opening,
                                    "pose": cur["pose"],
                                    "profile": keep_prof,
                                    "pos_tol": keep_pos,
                                    "ori_tol": keep_ori,
                                    "reason": plan_reason,
                                }
                            else:
                                self._rejected_tight_moves[t.arm] = {
                                    "step": self.episode.state.native_steps,
                                    "start_pos": start_pos,
                                    "opening": opening,
                                    "pose": tuple(float(v) for v in t.pose[:3]),
                                    "profile": request.profile,
                                    "pos_tol": pos_tol,
                                    "ori_tol": ori_tol,
                                    "reason": plan_reason,
                                }
                            with self._preview_lock:
                                self._sync_preview_cache(self.episode.state)
                                preview_recs = list(self._preview_profiles.get(t.arm, ()))
                            for rec in reversed(preview_recs):
                                if _math.dist(t.pose[:3], rec["pose"]) <= 0.015:
                                    if rec["pos_tol"] > pos_tol + 1e-6 or rec["ori_tol"] > ori_tol + 1e-6:
                                        fb.setdefault("preview_profile_mismatch", {})[t.arm] = {
                                            "previewed_profile": rec["profile"],
                                            "previewed_position_tolerance_m": rec["pos_tol"],
                                            "previewed_orientation_tolerance_rad": rec["ori_tol"],
                                            "requested_profile": request.profile,
                                            "requested_position_tolerance_m": pos_tol,
                                            "requested_orientation_tolerance_rad": ori_tol,
                                        }
                                    break
                        stage_hint = (
                            " If reason is 'step_limit', stage closer first or increase max_steps up to 24."
                            if plan_reason == "step_limit" else ""
                        )
                        named_defaults = motion_profiles(
                            self.episode.description.environment.metadata.get("motion_profiles")
                        )[request.profile]
                        tol_extras = []
                        if (request.position_tolerance_m is not None
                                or abs(pos_tol - float(named_defaults.position_tolerance_m)) > 1e-9):
                            tol_extras.append(f"'position_tolerance_m': {pos_tol:g}")
                        if (request.orientation_tolerance_rad is not None
                                or abs(ori_tol - float(named_defaults.orientation_tolerance_rad)) > 1e-9):
                            tol_extras.append(f"'orientation_tolerance_rad': {ori_tol:g}")
                        ex_fields = ", ".join([f"'profile': {request.profile!r}", *tol_extras])
                        if getattr(self.episode, "twin", None) is not None:
                            recheck_hint = (
                                f"re-preview candidates under the required profile "
                                f"(e.g. twin_query(kinematics={{..., {ex_fields}}}))."
                            )
                        else:
                            recheck_hint = (
                                f"re-check candidate poses under the required profile/tolerances "
                                f"({ex_fields}) before executing."
                            )
                        fb["precision_recheck_note"] = (
                            f"Rejected under profile={request.profile!r} (pos_tol={pos_tol:g}m, ori_tol={ori_tol:g}rad, "
                            f"reason={plan_reason!r}). Do not relax profile or tolerances on this same pose; "
                            f"{recheck_hint}{stage_hint}"
                        )
                    if (fb.get("failed_stage") == "requested_target"
                            and not fb.get("safe_retraction_alternatives")
                            and not (fb.get("plan") or {}).get("sidestep_plan")):
                        alts = self._reachable_move_alternatives(
                            request, self.episode.state, plan=fb.get("plan"), raw_targets=raw_targets,
                        )
                        if alts:
                            fb["reachable_alternatives"] = alts
            elif exec_steps > 0:
                if prior_rejected:
                    arms_fb = fb.get("arms") or {}
                    for arm, prev in prior_rejected.items():
                        arm_fb = arms_fb.get(arm) or {}
                        act_pos_err = arm_fb.get("position_error_m")
                        act_ori_err = arm_fb.get("orientation_error_rad")
                        if ((act_pos_err is not None and float(act_pos_err) > prev["pos_tol"] + 1e-6)
                                or (act_ori_err is not None and float(act_ori_err) > prev["ori_tol"] + 1e-6)):
                            fb.setdefault("precision_relaxation_warning", {})[arm] = {
                                "original_profile": prev["profile"],
                                "original_position_tolerance_m": prev["pos_tol"],
                                "original_orientation_tolerance_rad": prev["ori_tol"],
                                "executed_profile": request.profile,
                                "actual_position_error_m": act_pos_err,
                                "actual_orientation_error_rad": act_ori_err,
                                "advice": (
                                    f"Relaxed precision after an earlier {prev['profile']!r} rejection on this pose "
                                    f"and finished outside the original required tolerance (pos_err={act_pos_err}, "
                                    f"required<={prev['pos_tol']:g}m; ori_err={act_ori_err}, required<={prev['ori_tol']:g}rad). "
                                    f"Do not release or treat alignment as complete; run a short precision correction "
                                    f"or re-preview candidates under profile={prev['profile']!r}."
                                ),
                            }
                for t in request.targets:
                    self._rejected_tight_moves.pop(t.arm, None)
            total = exec_steps + lift_steps_taken
            fb["total_executed_native_steps"] = total
            if lift_steps_taken:
                latest = getattr(self.episode, "latest_feedback", None)
                if isinstance(latest, dict):
                    latest.update(total_executed_native_steps=total, no_execution=False)
                if fb.get("stop_reason") == "planning_rejected":
                    out.extra.update(partial_motion=True, acknowledged_native_steps=total, no_execution=False)
            if lifted_arms:
                fb["vertical_clearance_applied"] = lifted_arms
                if lift_steps_taken > 0:
                    fb["vertical_clearance_steps"] = lift_steps_taken
            if lift_jaw_warnings:
                merged_warnings = fb.setdefault("jaw_obstruction_warnings", {})
                for arm_name, warn in lift_jaw_warnings.items():
                    merged_warnings.setdefault(arm_name, warn)
                latest_fb = getattr(self.episode, "latest_feedback", None)
                if isinstance(latest_fb, dict) and latest_fb is not fb:
                    latest_merged = latest_fb.setdefault("jaw_obstruction_warnings", {})
                    for arm_name, warn in lift_jaw_warnings.items():
                        latest_merged.setdefault(arm_name, warn)
            plan = fb.get("plan") if isinstance(fb.get("plan"), dict) else {}
            sat = plan.get("saturated_joints")
            has_sat = isinstance(sat, dict) and bool(sat)
            if fb.get("stop_reason") == "target_not_reached" and (plan.get("endpoint_tracking") == "stalled" or has_sat):
                import json as _json
                sat_hint = (
                    f" Blocked/lagging joints (actual vs commanded): {_json.dumps(sat, separators=(',', ':'))} — "
                    "this may indicate a physical joint stop or obstacle contact; check images/pose and adjust "
                    "approach, wrist orientation, or arm rather than repeating the same blocked move."
                    if has_sat else ""
                )
                stall_parts = []
                residual_only_parts = []
                for aname, afb in (fb.get("arms") or {}).items():
                    if not isinstance(afb, dict) or afb.get("off_target_m") is None:
                        continue
                    mm = float(afb["off_target_m"]) * 1000.0
                    if afb.get("resistance_axis"):
                        stall_parts.append(f"{aname} lag along {afb['resistance_axis']} ({mm:.1f} mm)")
                    elif afb.get("residual_axis"):
                        residual_only_parts.append(f"{aname} residual toward {afb['residual_axis']} ({mm:.1f} mm)")
                res_hint = (
                    (f" Measured {', '.join(stall_parts)}." if stall_parts else "")
                    + (f" Remaining target residual: {'; '.join(residual_only_parts)}." if residual_only_parts else "")
                )
                lead = (
                    "Unverified stall / possible contact resistance — confirm in RGB before assuming contact "
                    "(endpoint_tracking='stalled'). "
                    if plan.get("endpoint_tracking") == "stalled"
                    else "Motion did not reach target before settle limit with lagging/blocked joints. "
                )
                fb["contact_stall_note"] = (
                    lead
                    + "Do not blindly repeat the same blocked move; check measured pose, held state, "
                    "images and action_effect to verify whether contact occurred before adjusting or retracting."
                    + res_hint
                    + sat_hint
                )
        return out

    def _home_scene(self, previous=None, moved=None):
        from twin_rua.tools.gripper.homing import tracked_scene

        twin = getattr(self.episode, "twin", None)
        boxes, held = tracked_scene(twin)
        if (getattr(twin, "covered", 0) < len(getattr(twin, "ids", ()))
                or self._recently_released_arms.keys() & held.keys()):
            twin.sync(force=True)
            boxes, held = tracked_scene(twin)
        for name, arm in self.episode.state.arms.items():
            gap = _gap(arm)
            model = self.opening_models.get(name)
            if model and gap is not None and gap <= model["min_opening_m"] + .0015:
                held.pop(name, None)
        # A carried box still at its old pose belongs to a lagging publication.
        for uid in held.get(moved, ()):
            if (uid in boxes and uid in previous and (boxes[uid].center == previous[uid].center).all()
                    and (boxes[uid].axes == previous[uid].axes).all()):
                del boxes[uid]
        return boxes, held

    def _return_to_initial(self, max_steps: int) -> ToolOutput:
        from twin_rua.tools.gripper.homing import contact_intervals, hand_geometry

        ep = self.episode
        arms = {a.name: a for a in ep.description.environment.arms}
        cameras = self._action_cameras(list(arms))
        twin = getattr(ep, "twin", None)
        boxes, held = self._home_scene()
        warnings = {}
        # Collect both arms' evidence before any motion can end the episode.
        for name, arm in ep.state.arms.items():
            gap = _gap(arm)
            model = self.opening_models.get(name)
            clamped = False
            if model and gap is not None:
                minimum = model["min_opening_m"]
                if arm.gripper_command <= model.get("closed_command", 0.) + .02:
                    applied = _gap(arm, "gripper_applied_target_opening_m")
                    clamped = (
                        gap > minimum + .002 and (applied is None or applied < gap - .001)
                        or minimum + .0005 < gap <= minimum + .0025
                        and applied is not None and applied <= minimum + .0015
                    )
            if name in held or clamped:
                contacts = {}
                if boxes:
                    frame, parts = hand_geometry(twin, name, arm, gap, arms[name].control_frame)
                    contacts = contact_intervals(boxes, parts, frame)
                contact = " in contact with tracked Twin objects" if contacts else ""
                advice = (f"{name} is still grasping an object{contact} during return_to_initial. "
                          "If an open hand is required, place it on support or inside the target, "
                          "release fully open, retract clear and re-home.")
                warnings[name] = dict(held_uids=held.get(name, []), opening_m=gap,
                                      contact_uids=sorted(contacts), advice=advice)

        routing = dict(mode="retract", retracted_along_gripper_arms=[], pre_stage_steps=0, avoided_uids=[])
        stage_jaw_warnings = {}
        self._move_tls.home_jaw_obstruction_warnings = stage_jaw_warnings
        try:
            out = None
            if boxes and ep.description.environment.metadata.get("safe_path_preview"):
                for name, descriptor in arms.items():
                    carried = held.get(name, ()) if name in warnings else ()
                    obstacles = {uid: box for uid, box in boxes.items() if uid not in carried}
                    if not obstacles:
                        continue
                    before = routing["pre_stage_steps"]
                    out = self._homing_clearance(name, descriptor.control_frame, obstacles,
                                                 set(warnings), routing, cameras, max_steps - before)
                    if out is not None:
                        break
                    if routing["pre_stage_steps"] > before:
                        boxes, held = self._home_scene(boxes, name)

            total = routing["pre_stage_steps"]
            interrupted = out is not None
            if out is None:
                out = self._run_motion_program(max_steps - total, "return_to_initial", cameras=cameras)
                fb = out.extra["feedback"]
                total += fb.get("executed_native_steps", 0)
                if (fb.get("stop_reason") == "planning_rejected" and fb.get("no_execution")
                        and any((fb.get(k) or {}).get("reason") in ("collision", "inter_arm_collision", "self_collision")
                                for k in ("stop_evidence", "plan"))
                        and ep.description.environment.metadata.get("safe_path_preview")
                        and not ep.state.ended and out.success and out.action and out.action.executed == "none"
                        and not out.action.operator_required):
                    before = ep.state.native_steps
                    out = self._sequential_home(out, max_steps - total, arms, warnings, routing, cameras, boxes)
                    total += ep.state.native_steps - before
                    interrupted = out.extra["feedback"].get("execution") != "joint_home"
        finally:
            self._move_tls.home_jaw_obstruction_warnings = None
        aggregate = dict(execution="joint_home", requested_max_steps=max_steps, total_executed_native_steps=total)
        fb = out.extra["feedback"]
        if stage_jaw_warnings and isinstance(fb, dict):
            merged = fb.setdefault("jaw_obstruction_warnings", {})
            for arm_name, warn in stage_jaw_warnings.items():
                merged.setdefault(arm_name, warn)
            aggregate["jaw_obstruction_warnings"] = merged
        if interrupted:
            aggregate.update(home_reached=False, targets_reached=False)
            if out.action:
                out.action = replace(out.action, complete=False)
        if total:
            self._recently_released_arms.clear()
            aggregate["no_execution"] = False
            if out.action and out.action.executed == "none":
                out.action = replace(out.action, executed="some", complete=False)
        if routing["avoided_uids"] or "sequential_arm_order" in routing:
            routing["avoided_uids"] = sorted(set(routing["avoided_uids"]))
            aggregate["homing_clearance_routing"] = round_physical(routing)
        if warnings:
            aggregate["holding_during_homing_warning"] = round_physical(warnings)
            out.extra.setdefault("warnings", []).extend(w["advice"] for w in warnings.values())
        fb.update(aggregate)
        if isinstance(getattr(ep, "latest_feedback", None), dict):
            ep.latest_feedback.update(aggregate)
        return out

    def _sequential_home(self, rejected: ToolOutput, max_steps: int, arms, warnings, routing, cameras, boxes) -> ToolOutput:
        from twin_rua.services.environment.contracts import PreviewRequest
        from twin_rua.tools.gripper.homing import away_from_home

        ep = self.episode
        away = away_from_home(ep.state.arms, ep.initial_arms)
        if len(away) != 2:
            return rejected

        start = ep.state.native_steps

        def remaining():
            return max_steps - (ep.state.native_steps - start)

        def preview(names):
            state = ep.state
            paths = [MotionExecutor.home_command(state, remaining(), arm=name, initial_arms=ep.initial_arms)
                     for name in names]
            result = ep.env.preview(PreviewRequest(paths=paths, expected_state_version=state.state_version))
            return zip(names, paths, result["results"], strict=True)

        def execute(path):
            return self._run_motion_program(remaining(), "return_to_initial", cameras=cameras,
                                            extra_kwargs=dict(stage=path, initial_arms=ep.initial_arms))

        for first, path, report in preview(away):
            if report["feasible"] and report.get("remaining_home_feasible"):
                break
        else:
            return rejected

        second = next(name for name in away if name != first)
        routing["sequential_arm_order"] = [first, second]
        out = execute(path)
        fb = out.extra["feedback"]
        if isinstance(fb, dict) and fb.get("jaw_obstruction_warnings"):
            if isinstance(home_warn := getattr(self._move_tls, "home_jaw_obstruction_warnings", None), dict):
                home_warn.update(deepcopy(fb["jaw_obstruction_warnings"]))
        if (not out.success or ep.state.ended or remaining() <= 0 or fb["stop_reason"] != "initial_joints_not_reached"
                or out.action.operator_required or out.action.executed != "some"
                or away_from_home(ep.state.arms, ep.initial_arms) != [second]
                or any(fb.get(k) for k in ("grip_gap_drift_warnings", "slip_detected_arms", "grasp_slip_warning"))):
            return out

        # Refresh tracked obstacles after the first arm has moved. A clearance
        # stage may itself change the start of the second joint path.
        boxes, held = self._home_scene(boxes, first)
        obstacles = {uid: box for uid, box in boxes.items() if uid not in held.get(second, ())}
        if obstacles:
            out = self._homing_clearance(second, arms[second].control_frame, obstacles,
                                         set(warnings) | set(held), routing, cameras, remaining())
            if out is not None:
                return out
        (_, path, report), = preview([second])
        if not report["feasible"] or report.get("planned_native_steps", 0) > remaining():
            fb = dict(stop_reason="planning_rejected", stop_evidence=report, plan=report,
                      executed_native_steps=0, no_execution=True, targets_reached=False)
            return self.action_output(self._rejected_reply(fb), cameras=cameras)
        return execute(path)

    def _preview_home_stage(self, name, points, rpy, steps, profile="standard", **tolerances) -> MoveRequest | None:
        for i in range(0, len(points), MAX_PREVIEW_CANDIDATES):
            moves = [dict(targets=[dict(arm=name, pose=[float(v) for v in (*point, *rpy)])],
                          profile=profile, max_steps=steps, **tolerances)
                     for point in points[i:i + MAX_PREVIEW_CANDIDATES]]
            reports = self.preview_candidates(
                moves, include_post_release_lift=False, record_profiles=False)["results"]
            for move, report in zip(moves, reports, strict=True):
                if report.get("evaluated", True) and report["feasible"]:
                    return MoveRequest(**move)
        return None

    def _homing_clearance(self, name, control_frame, boxes, loaded_arms, routing, cameras, budget) -> ToolOutput | None:
        """Return a receipt on interruption, or None when ready for joint home."""
        import math
        import numpy as np
        from twin_rua.tools.gripper.homing import HandSweep, contact_intervals, hand_geometry, obstruction_distance
        from twin_rua.tools.gripper.pose import quaternion_distance, quaternion_to_rpy

        ep = self.episode
        workspace = ep.description.environment.metadata.get("workspace_bounds")
        home_pose = ep.initial_arms[name].control_pose
        home = np.asarray(home_pose.position, float)

        deadline = ep.state.native_steps + budget

        def preview(points, angles, steps, profile="standard", **tolerances):
            return self._preview_home_stage(name, points, angles, min(steps, deadline - ep.state.native_steps),
                                            profile, **tolerances)

        def geometry():
            arm = ep.state.arms[name]
            return hand_geometry(ep.twin, name, arm, _gap(arm), control_frame)

        def execute(request):
            out = self._run_motion_program(request, "move", cameras=cameras)
            fb = out.extra["feedback"]
            if isinstance(fb, dict) and fb.get("jaw_obstruction_warnings"):
                if isinstance(home_warn := getattr(self._move_tls, "home_jaw_obstruction_warnings", None), dict):
                    home_warn.update(deepcopy(fb["jaw_obstruction_warnings"]))
            routing["pre_stage_steps"] += fb.get("executed_native_steps", 0)
            if ep.state.native_steps >= deadline:
                fb.update(stop_reason="requested_step_budget", targets_reached=False)
                return out
            if any(loaded_arms.intersection(fb.get(key) or ())
                   for key in ("grip_gap_drift_warnings", "slip_detected_arms", "grasp_slip_warning")):
                return out
            # A preflight refusal can follow a successful preview. Only skip it
            # when the receipt confirms nothing ran and no recovery is pending.
            if (not ep.state.ended and out.success and fb.get("stop_reason") == "planning_rejected"
                    and out.action and out.action.executed == "none" and not out.action.operator_required):
                return None
            if ep.state.ended or not out.success or fb.get("targets_reached") is False:
                return out
            return None

        frame, parts = geometry()
        contacts = contact_intervals(boxes, parts, frame)
        pose = ep.state.arms[name].control_pose
        if (not contacts and np.linalg.norm(frame[:3, 3] - home) <= .025 + 1e-12
                and quaternion_distance(pose.quaternion, home_pose.quaternion) <= .08 + 1e-12):
            return None

        if contacts and name not in loaded_arms:
            routing["avoided_uids"].extend(contacts)
            axis = -frame[:3, 0]
            # Size the pullout with the wider swept clearance, only after confirming contact.
            exit_at = max(boxes[uid].overlap_interval(parts, frame, axis)[1] for uid in contacts)
            distance = np.clip(exit_at + .027, .040, .095)
            obstruction = obstruction_distance(boxes, parts, frame, axis, contacts)
            if obstruction > distance:
                count = max(1, math.ceil(distance / .040))
                rpy = quaternion_to_rpy(pose.quaternion)
                for index in range(count):
                    point = frame[:3, 3] + axis * (distance / count)
                    profile = "precision" if index == 0 else "approach"
                    request = preview([point], rpy, 8, profile)
                    if request is None:
                        break
                    before = routing["pre_stage_steps"]
                    out = execute(request)
                    if index == 0 and routing["pre_stage_steps"] > before:
                        routing["retracted_along_gripper_arms"].append(name)
                    if out is not None:
                        return out
                    if routing["pre_stage_steps"] == before:
                        break
                    frame, parts = geometry()

        start = frame[:3, 3]
        sweep = HandSweep(boxes, parts, frame, home_pose)
        hits = sweep.blockers(start, home, turn=True)
        if not hits:
            return None
        routing["avoided_uids"].extend(hits)
        rpy = quaternion_to_rpy(ep.state.arms[name].control_pose.quaternion)
        points = sweep.detours(start, workspace)
        if request := preview(points, rpy, 18):
            if routing["mode"] != "lift":
                routing["mode"] = "detour"
            if (out := execute(request)) is not None:
                return out
            frame, parts = geometry()
            start = frame[:3, 3]
            sweep = HandSweep(boxes, parts, frame, home_pose)
            hits = sweep.blockers(start, home, turn=True)
            if not hits:
                return None
            routing["avoided_uids"].extend(hits)
            rpy = quaternion_to_rpy(ep.state.arms[name].control_pose.quaternion)

        routing["mode"] = "lift"
        up = np.array([0., 0., 1.])
        contacts = contact_intervals(boxes, parts, frame)
        overhead = obstruction_distance(boxes, parts, frame, up, contacts)
        ceiling = workspace[1][2] - .025 if workspace is not None else np.inf
        minimum = start[2] + .030
        for uid in contacts:
            # An underside at contact tolerance leaves no upward travel. A side
            # insertion can still have a clear exit above the object's top.
            if (span := boxes[uid].overlap_interval(parts, frame, up, padding=.003)) is None:
                continue
            entry, exit_at = span
            if entry >= -.006:
                overhead = 0.
            minimum = max(minimum, start[2] + exit_at + .005)
        overhead_limit = start[2] + overhead - .001
        height = min(ceiling, overhead_limit, max(start[2] + .06, sweep.lift_height(hits), home[2]))
        request = None
        if height >= minimum:
            heights = np.r_[height, np.arange(height - .005, minimum, -.010), minimum]
            lifts = [[*start[:2], z] for z in heights]
            request = preview(lifts, rpy, 16, "approach", position_tolerance_m=.005, orientation_tolerance_rad=.05)
            if request is None and name not in loaded_arms:
                home_rpy = quaternion_to_rpy(home_pose.quaternion)
                request = preview(lifts, home_rpy, 16, "standard", position_tolerance_m=.01, orientation_tolerance_rad=.15)
        if request is None:
            if overhead_limit < minimum:
                fb = dict(stop_reason="planning_rejected", no_execution=not routing["pre_stage_steps"],
                          executed_native_steps=0, targets_reached=False,
                          stop_evidence=dict(reason="homing_clearance_unavailable"))
                return self.action_output(self._rejected_reply(fb), cameras=cameras)
            return None
        before = routing["pre_stage_steps"]
        if (out := execute(request)) is not None:
            return out
        if routing["pre_stage_steps"] == before:
            return None
        frame, parts = geometry()
        lifted = frame[:3, 3]
        sweep = HandSweep(boxes, parts, frame, home_pose)
        if sweep.blockers(lifted, home, turn=True, top_margin=.040):
            bridge = np.r_[home[:2], max(lifted[2], home[2])]
            if (not sweep.blockers(lifted, bridge, turn=True, top_margin=.040)
                    and not sweep.blockers(bridge, home, at_home=True, top_margin=.040)):
                home_rpy = quaternion_to_rpy(home_pose.quaternion)
                if request := preview([bridge], home_rpy, 18):
                    return execute(request)
        return None

    @staticmethod
    def _release_record(entry):
        if isinstance(entry, dict):
            return entry.get("pos"), entry.get("step")
        return entry, None

    def _post_release_lift_candidates(self, targets, *, mutate: bool = False):
        import math
        from twin_rua.tools.gripper.pose import quaternion_to_rpy, rotate_vector

        if not self._recently_released_arms:
            return []
        guard_on = os.environ.get("RD_POST_RELEASE_LIFT_GUARD", "0").strip().casefold() in ("1", "true", "on")
        arm_names = [t["arm"] for t in targets if isinstance(t, dict) and "arm" in t]
        if not guard_on:
            if mutate:
                for name in arm_names:
                    self._recently_released_arms.pop(name, None)
            return []
        state = self.episode.state
        if state.ended:
            if mutate:
                self._recently_released_arms.clear()
            return []
        candidates = []
        for t in targets:
            if not isinstance(t, dict):
                continue
            name = t.get("arm")
            if name not in self._recently_released_arms:
                continue
            pose = t.get("pose")
            arm_state = state.arms.get(name)
            if not (isinstance(pose, (list, tuple)) and len(pose) == 6 and arm_state is not None):
                continue
            # Do not interfere if the caller is explicitly closing the gripper on this move.
            if t.get("gripper") is not None and float(t["gripper"]) < 0.5:
                if mutate:
                    self._recently_released_arms.pop(name, None)
                continue
            cur_pos = arm_state.control_pose.position
            rel_pos, rel_step = self._release_record(self._recently_released_arms[name])
            if not (isinstance(rel_pos, (list, tuple)) and len(rel_pos) >= 3):
                if mutate:
                    self._recently_released_arms.pop(name, None)
                continue
            dz_rel = float(cur_pos[2]) - float(rel_pos[2])
            xy_rel = math.dist(cur_pos[:2], rel_pos[:2])
            rel_age = (int(state.native_steps) - int(rel_step)) if rel_step is not None else 0
            # Expire only on upward/horizontal withdrawal (>=3.5cm) or true step-age staleness (>=40 steps),
            # never on downward plunge toward the released object.
            if (dz_rel >= 0.035 - 1e-9 or (dz_rel >= 0.022 - 1e-9 and xy_rel <= 0.015 + 1e-9)
                    or xy_rel >= 0.035 - 1e-9 or rel_age >= 40):
                if mutate:
                    self._recently_released_arms.pop(name, None)
                continue
            dx = float(pose[0]) - float(cur_pos[0])
            dy = float(pose[1]) - float(cur_pos[1])
            dz = float(pose[2]) - float(cur_pos[2])
            app_ax = rotate_vector(arm_state.control_pose.quaternion, [1.0, 0.0, 0.0])
            # Exempt pure horizontal backout along -approach_axis after a horizontal side-approach release (e.g. open-ended lateral fixtures).
            if abs(float(app_ax[2])) < 0.45 and abs(dz) <= 0.035:
                backout = -(dx * float(app_ax[0]) + dy * float(app_ax[1]) + dz * float(app_ax[2]))
                perp = math.sqrt(max(0.0, dx * dx + dy * dy + dz * dz - backout * backout))
                if backout >= 0.025 and perp <= max(0.030, 0.8 * backout):
                    if mutate:
                        self._recently_released_arms.pop(name, None)
                    continue
            # Protect against ANY lateral/diagonal sweep from near release height (even when final dz >= 0.05).
            if math.hypot(dx, dy) > 0.04 and float(cur_pos[2]) < 0.96:
                cur_rpy = quaternion_to_rpy(arm_state.control_pose.quaternion)
                candidates.append((name, cur_pos, cur_rpy, rel_pos))
        return candidates

    @staticmethod
    def _post_release_lift_target_z(cur_pos, rel_pos, lift_dz: float) -> float:
        cur_z = float(cur_pos[2])
        rel_z = float(rel_pos[2]) if rel_pos is not None else cur_z
        return max(cur_z, rel_z + float(lift_dz))

    @classmethod
    def _post_release_lift_move(cls, candidates, lift_dz: float) -> dict:
        lift_targets = []
        for item in candidates:
            name, cur_pos, cur_rpy = item[:3]
            rel_pos = item[3] if len(item) >= 4 else None
            target_z = cls._post_release_lift_target_z(cur_pos, rel_pos, lift_dz)
            lift_targets.append({
                "arm": name,
                "pose": [float(cur_pos[0]), float(cur_pos[1]), target_z,
                         float(cur_rpy[0]), float(cur_rpy[1]), float(cur_rpy[2])],
            })
        return {
            "profile": "approach",
            "targets": lift_targets,
            "max_steps": 5,
            "position_tolerance_m": 0.005,
            "orientation_tolerance_rad": 0.035,
        }

    @classmethod
    def _post_release_lift_request(cls, candidates, lift_dz: float) -> MoveRequest:
        return MoveRequest(**cls._post_release_lift_move(candidates, lift_dz))

    def _sync_preview_cache(self, state) -> None:
        signature = (
            state.state_version,
            state.native_steps,
            tuple((name, arm.model_dump_json()) for name, arm in sorted(state.arms.items())),
            tuple(sorted(
                (k, tuple(round(float(v), 5) for v in (pos or ())), step)
                for k, ent in self._recently_released_arms.items()
                for pos, step in (self._release_record(ent),)
            )),
            os.environ.get("RD_POST_RELEASE_LIFT_GUARD", "0").strip().casefold(),
        )
        if signature != self._preview_state:
            self._preview_state = signature
            self._previews.clear()
            self._preview_profiles.clear()

    def _preview_commands_cached(self, motion, state, items, *, cached_only: bool, prefix=None) -> dict[str, dict]:
        from twin_rua.services.environment.contracts import PreviewRequest
        from twin_rua.services.environment.preview import ChainedPreviewRequest

        pending = {}
        for key, command, candidate in items:
            if key not in self._previews:
                pending.setdefault(key, (command, candidate))
        if not pending or cached_only:
            return {}
        fetched_reports: dict[str, dict] = {}
        pending_keys = list(pending)
        for i in range(0, len(pending_keys), MAX_PREVIEW_CANDIDATES):
            chunk_keys = pending_keys[i:i + MAX_PREVIEW_CANDIDATES]
            paths = [pending[k][0] for k in chunk_keys]
            request = (PreviewRequest(paths=paths, expected_state_version=state.state_version)
                       if prefix is None else ChainedPreviewRequest(
                           prefix=prefix, paths=paths, expected_state_version=state.state_version))
            receipt = self.episode.env.preview(request)
            for key, report in zip(chunk_keys, receipt["results"], strict=True):
                _, candidate = pending[key]
                report = dict(report)
                report["move"] = deepcopy(candidate) if report["feasible"] else None
                if alternative := report.get("nearest_feasible_alternative"):
                    alternative = dict(alternative)
                    openings = {target["arm"]: {k: v for k, v in target.items() if k != "pose"}
                                for target in candidate["targets"]}
                    alternative["move"] = deepcopy({**candidate, "targets": [
                        {**openings[target["arm"]], "pose": target["pose"]} for target in alternative.pop("targets")
                    ]})
                    report["nearest_feasible_alternative"] = alternative
                fetched_reports[key] = report
                # Never poison the persistent preview cache with a batch-deadline-truncated report.
                if "recovery_search_skipped" not in report:
                    self._previews[key] = report
        return fetched_reports

    def _probe_safe_retraction_alternatives(self, motion, state, lift_cands, requested_targets) -> list[dict]:
        import math
        from twin_rua.services.environment.client import EnvironmentRequestError
        from twin_rua.tools.gripper.pose import rotate_vector

        req_by_arm = {
            t["arm"]: t for t in (requested_targets or ())
            if isinstance(t, dict) and "arm" in t
        }
        escapes: list[tuple[str, dict]] = []
        escapes.append(("vertical_lift_short", {
            "profile": "approach",
            "targets": [
                {"arm": item[0], "pose": [
                    float(item[1][0]), float(item[1][1]), float(item[1][2]) + 0.025,
                    float(item[2][0]), float(item[2][1]), float(item[2][2]),
                ]}
                for item in lift_cands
            ],
            "max_steps": 8,
            "position_tolerance_m": 0.005,
            "orientation_tolerance_rad": 0.05,
        }))

        target_rpys = {}
        diff_ori = False
        for item in lift_cands:
            name, _, cur_rpy = item[:3]
            t_pose = req_by_arm.get(name, {}).get("pose")
            if isinstance(t_pose, (list, tuple)) and len(t_pose) == 6:
                t_rpy = [float(t_pose[3]), float(t_pose[4]), float(t_pose[5])]
                target_rpys[name] = t_rpy
                if any(abs(t_rpy[i] - float(cur_rpy[i])) > 0.05 for i in range(3)):
                    diff_ori = True
            else:
                target_rpys[name] = [float(v) for v in cur_rpy]
        if diff_ori:
            for dz in (0.045, 0.030):
                t_list = [
                    {"arm": item[0], "pose": [
                        float(item[1][0]), float(item[1][1]),
                        self._post_release_lift_target_z(item[1], item[3] if len(item) >= 4 else None, dz),
                        *target_rpys[item[0]],
                    ]}
                    for item in lift_cands
                ]
                if any(t["pose"][2] - float(item[1][2]) >= 0.005 for t, item in zip(t_list, lift_cands, strict=True)):
                    escapes.append(("vertical_lift_target_orientation", {
                        "profile": "standard",
                        "targets": t_list,
                        "max_steps": 10,
                    }))

        escapes.append(("vertical_lift_neutral_orientation", {
            "profile": "standard",
            "targets": [
                {"arm": item[0], "pose": [
                    float(item[1][0]), float(item[1][1]),
                    self._post_release_lift_target_z(item[1], item[3] if len(item) >= 4 else None, 0.045),
                    0.0, math.pi / 2, float(item[2][2]),
                ]}
                for item in lift_cands
            ],
            "max_steps": 10,
        }))

        app_axes = {}
        all_horiz = bool(lift_cands)
        for item in lift_cands:
            name = item[0]
            arm_state = state.arms.get(name)
            if arm_state is None:
                all_horiz = False
                break
            app_ax = rotate_vector(arm_state.control_pose.quaternion, [1.0, 0.0, 0.0])
            if abs(float(app_ax[2])) >= 0.45:
                all_horiz = False
                break
            app_axes[name] = app_ax
        if all_horiz:
            escapes.append(("horizontal_backout", {
                "profile": "approach",
                "targets": [
                    {"arm": item[0], "pose": [
                        float(item[1][0]) - 0.05 * float(app_axes[item[0]][0]),
                        float(item[1][1]) - 0.05 * float(app_axes[item[0]][1]),
                        float(item[1][2]) - 0.05 * float(app_axes[item[0]][2]),
                        float(item[2][0]), float(item[2][1]), float(item[2][2]),
                    ]}
                    for item in lift_cands
                ],
                "max_steps": 8,
            }))

        escapes = escapes[:6]
        items = []
        meta_list = []
        for strat, move_dict in escapes:
            cmd = motion.path_command(MoveRequest(**move_dict), state)
            key = cmd.model_copy(update={"arms": dict(sorted(cmd.arms.items()))}).model_dump_json()
            items.append((key, cmd, move_dict))
            meta_list.append((strat, key, move_dict))
        alternatives = []
        try:
            with self._preview_lock:
                self._sync_preview_cache(state)
                fetched_alt = self._preview_commands_cached(motion, state, items, cached_only=False)
                for strat, key, move_dict in meta_list:
                    rep = fetched_alt.get(key) or self._previews.get(key)
                    if rep and rep.get("feasible"):
                        alternatives.append({
                            "strategy": strat,
                            "move": deepcopy(move_dict),
                            "planned_native_steps": rep.get("planned_native_steps"),
                        })
        except (RequestRejected, EnvironmentRequestError):
            pass
        if bool(self.episode.description.environment.metadata.get("joint_home")):
            alternatives.append({"strategy": "return_to_initial", "move": {"return_to_initial": True, "max_steps": 64}})
        return alternatives

    def _reachable_move_alternatives(self, request: MoveRequest, state, *, plan: dict | None = None,
                                     raw_targets: list[dict] | None = None) -> list[dict]:
        """Batch-preview up to 8 whole-path alternatives (height, pitch, yaw, alternate arm) on planning rejection."""
        import math

        meta = getattr(getattr(getattr(self.episode, "description", None), "environment", None), "metadata", None) or {}
        if not meta.get("safe_path_preview"):
            return []
        single_arm = len(request.targets) == 1
        if single_arm:
            target = request.targets[0]
        else:
            reports = (plan or {}).get("targets") or {}
            failed = [
                t for t in request.targets
                if (reports.get(t.arm) or {}).get("reason") in {
                    "ik_failed", "ik_candidate_rejected", "bounded_ik_rejected", "self_collision",
                }
            ]
            if len(failed) != 1:
                return []
            target = failed[0]
        arm = target.arm
        if arm not in state.arms or len(target.pose) != 6:
            return []
        env = getattr(self.episode, "env", None)
        if env is None or not hasattr(env, "preview") or getattr(env, "info", None) is None:
            return []
        try:
            motion = MotionExecutor(
                ClientPrimitiveBackend(env, state),
                hold_armed=self._hold_armed,
                twin=getattr(self.episode, "twin", None),
            )
        except Exception:
            return []
        x, y, z, roll, pitch, yaw = [float(v) for v in target.pose]
        z_floor, z_hi = -math.inf, math.inf
        ws = meta.get("workspace_bounds")
        try:
            if isinstance(ws, (list, tuple)) and len(ws) == 2 and len(ws[0]) >= 3 and len(ws[1]) >= 3:
                lo_v, hi_v = float(ws[0][2]), float(ws[1][2])
                if math.isfinite(lo_v) and math.isfinite(hi_v) and lo_v <= hi_v:
                    z_floor, z_hi = lo_v, hi_v
        except (TypeError, ValueError):
            pass

        def _wrap(a: float) -> float:
            return ((a + math.pi) % (2.0 * math.pi)) - math.pi

        cands: list[tuple[str, str, list[float], bool]] = []
        # 1. Heights at same XY & orientation
        table_z = getattr(getattr(self.episode, "twin", None), "table_support_z_m", None)
        if isinstance(table_z, (int, float)) and math.isfinite(table_z):
            z_floor = max(z_floor, float(table_z) + 0.005)
        # Coordinated alternatives must keep every companion target unchanged.
        if any(t.arm != arm and t.pose[2] < z_floor for t in request.targets):
            return []
        for dz in (0.03, 0.06, -0.03):
            zc = round(z + dz, 5)
            if dz < 0 and zc < z_floor:
                # Round clearance upward so the reported pose also clears the table.
                zc = math.ceil(z_floor * 1e5) / 1e5
                if zc >= z:
                    continue
            if z_floor <= zc <= z_hi:
                cands.append((f"height_{dz:+.2f}m", arm, [x, y, zc, roll, pitch, yaw], False))
        # Keep the symmetric parallel-jaw turn within the first four results even if all heights work.
        half_turn = round(_wrap(yaw + math.pi), 5)
        cands.append(("yaw_+180deg", arm, [x, y, z, roll, pitch, half_turn], False))
        # 2. Distinct pitches at same XYZ (helps escape flat/steep joint4 stops without abandoning XYZ)
        pitch_added = 0
        for pc in (1.20, 0.90, 0.55, 0.0):
            if abs(pc - pitch) >= 0.20:
                cands.append((f"pitch_{pc:.2f}rad", arm, [x, y, z, roll, pc, yaw], False))
                pitch_added += 1
                if pitch_added >= 2:
                    break
        # 3. Yaw rotations at same XYZ & pitch
        for dy in (math.pi / 2.0, -math.pi / 2.0):
            yc = round(_wrap(yaw + dy), 5)
            cands.append((f"yaw_{math.degrees(dy):+.0f}deg", arm, [x, y, z, roll, pitch, yc], False))
        # 4. Alternate arm at exact same pose — ONLY when alternate arm is verified free (fail-closed on query error!)
        other_arms = [a for a in state.arms if a != arm]
        if single_arm and other_arms:
            other = other_arms[0]
            try:
                holding_now = bool(motion._is_arm_holding(arm, state))
                other_holding = bool(motion._is_arm_holding(other, state))
            except Exception:
                holding_now, other_holding = True, True
            if not other_holding:
                cands.append((f"alternate_arm_{other}", other, [x, y, z, roll, pitch, yaw], holding_now))

        if len(cands) > MAX_PREVIEW_CANDIDATES:
            # Keep the free arm and all yaw choices in one batch by dropping the second upward offset.
            cands = [c for c in cands if c[0] != "height_+0.06m"]
        if z > state.arms[arm].control_pose.position[2] + .02:
            cands.sort(key=lambda candidate: candidate[2][2] < z)
        if (plan or {}).get("reason") == "self_collision":
            cands.sort(key=lambda candidate: not candidate[0].startswith("yaw_"))
        items = []
        meta_list = []
        targets = raw_targets or [t.model_dump(mode="json", exclude_none=True) for t in request.targets]
        for change, cand_arm, pose_c, needs_handover in cands:
            if pose_c[2] < z_floor:
                continue
            move_dict = {
                "profile": request.profile,
                "targets": [
                    {**t, "arm": cand_arm, "pose": pose_c} if t["arm"] == arm else t for t in targets
                ],
                "max_steps": request.max_steps,
                **({"position_tolerance_m": request.position_tolerance_m} if request.position_tolerance_m is not None else {}),
                **({"orientation_tolerance_rad": request.orientation_tolerance_rad} if request.orientation_tolerance_rad is not None else {}),
            }
            try:
                # Convert the public gap with the candidate arm's calibration, just as move() does.
                native_targets = move_dict["targets"]
                if raw_targets:
                    native_targets, _ = self._metric_targets(native_targets)
                cmd = motion.path_command(MoveRequest(**{**move_dict, "targets": native_targets}), state)
                key = cmd.model_copy(update={"arms": dict(sorted(cmd.arms.items()))}).model_dump_json()
            except Exception:
                continue
            items.append((key, cmd, move_dict))
            meta_list.append((change, cand_arm, pose_c, needs_handover, key, move_dict))
        if not items:
            return []
        out_alts: list[dict] = []
        try:
            with self._preview_lock:
                self._sync_preview_cache(state)
                fetched = self._preview_commands_cached(motion, state, items, cached_only=False)
                for change, cand_arm, pose_c, needs_handover, key, move_dict in meta_list:
                    rep = fetched.get(key) or self._previews.get(key)
                    if rep and rep.get("feasible"):
                        entry = {
                            "change": change,
                            "arm": cand_arm,
                            "pose": [round(float(v), 5) for v in pose_c],
                            "planned_native_steps": rep.get("planned_native_steps"),
                            "path_verified": True,
                            "move": deepcopy(move_dict),
                        }
                        if needs_handover:
                            entry["requires_handover_or_restage"] = True
                        out_alts.append(entry)
                        if len(out_alts) >= 4:
                            break
        except Exception:
            return []
        return out_alts

    def _prune_move_stagnation(self, state, *, cleared_lift_arms=()) -> None:
        import math

        for arm in cleared_lift_arms:
            self._move_stagnation.pop((arm, "post_release_vertical_lift"), None)
        stale = []
        for (arm, stg), entry in self._move_stagnation.items():
            actual = state.arms.get(arm)
            if (actual is None
                    or state.native_steps < entry["step"]
                    or math.dist(entry["start"], actual.control_pose.position) > 0.035
                    or abs(actual.gripper - entry["opening"]) > 0.1):
                stale.append((arm, stg))
        for key in stale:
            self._move_stagnation.pop(key, None)
        for arm in [
            a for a, ent in self._rejected_tight_moves.items()
            if (actual := state.arms.get(a)) is None
            or state.native_steps < ent["step"]
            or math.dist(ent["start_pos"], actual.control_pose.position) > 0.035
            or abs(actual.gripper - ent["opening"]) > 0.1
        ]:
            self._rejected_tight_moves.pop(arm, None)

    def _record_move_stagnation(self, stage: str, arm_points: dict[str, tuple[float, float, float]],
                                feedback: dict, state) -> None:
        import math

        self._prune_move_stagnation(state)
        stagnation = {}
        for arm, point in arm_points.items():
            actual = state.arms.get(arm)
            if actual is None:
                continue
            key = (arm, stage)
            entry = self._move_stagnation.get(key)
            if (entry is None
                    or state.native_steps < entry["step"]
                    or (entry["count"] >= 16 and math.dist(point, entry["points"][0]) > 0.015)
                    or math.dist(entry["start"], actual.control_pose.position) > 0.035
                    or abs(actual.gripper - entry["opening"]) > 0.1
                    or any(math.dist(point, p) > 0.030 + 1e-12 for p in entry["points"])):
                entry = {
                    "step": state.native_steps,
                    "start": list(actual.control_pose.position),
                    "opening": actual.gripper,
                    "points": [],
                    "count": 0,
                }
                self._move_stagnation[key] = entry
            entry["count"] += 1
            if len(entry["points"]) < 16:
                entry["points"].append(point)
            count = entry["count"]
            if count >= 4:
                if stage == "post_release_vertical_lift":
                    stagnation[arm] = {
                        "count": count,
                        "failed_stage": "post_release_vertical_lift",
                        "reason": "post_release_vertical_lift_rejections",
                        "retreat_min_m": 0.035,
                        "escalation": "change_strategy" if count == 4 else "stop_retrying_basin",
                        "next": "use_safe_retraction_alternative",
                    }
                else:
                    stagnation[arm] = {
                        "count": count,
                        "failed_stage": "requested_target",
                        "reason": "local_rejections",
                        "retreat_min_m": 0.035,
                        "escalation": "change_strategy" if count == 4 else "stop_retrying_basin",
                        "next": "use_verified_retreat_or_reobserve",
                    }
        plan = feedback.get("plan") if isinstance(feedback.get("plan"), dict) else None
        if stagnation:
            feedback["phase_stagnation"] = deepcopy(stagnation)
            if plan is not None:
                plan["phase_stagnation"] = deepcopy(stagnation)
        else:
            feedback.pop("phase_stagnation", None)
            if plan is not None:
                plan.pop("phase_stagnation", None)

    def _maybe_post_release_vertical_lift(self, targets) -> tuple[list[str], int, ToolOutput | None]:
        """Insert a short pure-vertical clearance lift if a lateral/diagonal exit immediately follows release."""
        import math

        raw_targets = getattr(getattr(self, "_move_tls", None), "raw_targets", None)

        candidates = self._post_release_lift_candidates(targets, mutate=True)
        if not candidates:
            return [], 0, None
        joint_home = bool(self.episode.description.environment.metadata.get("joint_home"))
        lift_dz_attempts = [0.055, 0.035]
        preview_attempted = None
        if (self.episode.description.environment.metadata.get("safe_path_preview")
                and hasattr(self.episode.env, "preview")):
            from twin_rua.services.environment.client import EnvironmentRequestError
            try:
                prev = self.preview_candidates(
                    [self._post_release_lift_move(candidates, 0.055),
                     self._post_release_lift_move(candidates, 0.035)],
                    include_post_release_lift=False,
                    record_profiles=False,
                )["results"]
                if len(prev) == 2:
                    if prev[0].get("feasible"):
                        lift_dz_attempts = [0.055]
                        preview_attempted = [0.055]
                    else:
                        lift_dz_attempts = [0.035]
                        preview_attempted = [0.055, 0.035]
            except (RequestRejected, EnvironmentRequestError):
                pass
        tried_dz: list[float] = []
        idx = 0
        while idx < len(lift_dz_attempts):
            lift_dz = lift_dz_attempts[idx]
            tried_dz.append(lift_dz)
            before = self.episode.state.native_steps
            try:
                lift_req = self._post_release_lift_request(candidates, lift_dz)
                lift_out = self._run_motion_program(lift_req, "move", cameras=[])
            except RequestRejected:
                if self.episode.state.native_steps != before:
                    raise
                if lift_dz == 0.055 and 0.035 not in lift_dz_attempts:
                    lift_dz_attempts.append(0.035)
                    if preview_attempted is not None and 0.035 not in preview_attempted:
                        preview_attempted.append(0.035)
                idx += 1
                continue
            lfb = lift_out.extra.get("feedback") if isinstance(lift_out.extra, dict) else None
            lsteps = max(self.episode.state.native_steps - before,
                         int(lfb.get("executed_native_steps", 0) or 0) if isinstance(lfb, dict) else 0)
            if isinstance(lfb, dict):
                lfb["total_executed_native_steps"] = lsteps
            after_arms = self.episode.state.arms
            cleared = [
                item[0] for item in candidates
                if item[0] in after_arms
                and (pos := after_arms[item[0]].control_pose.position) is not None
                and (
                    pos[2] - float(item[3][2] if len(item) >= 4 and item[3] is not None else item[1][2]) >= .025
                    or pos[2] - float(item[1][2]) >= .025
                )
                and math.dist(pos[:2], item[1][:2]) <= .015
            ]
            if (len(cleared) == len(candidates) and not self.episode.state.ended and lift_out.success
                    and (not lift_out.action or lift_out.action.complete)
                    and lfb and lfb.get("stop_reason") not in INCOMPLETE_STOPS
                    and not lfb.get("tracking_interrupted") and lfb.get("targets_reached") is not False):
                for name in cleared:
                    self._recently_released_arms.pop(name, None)
                if isinstance(lfb, dict) and lfb.get("jaw_obstruction_warnings"):
                    self._move_tls.lift_jaw_obstruction_warnings = deepcopy(lfb["jaw_obstruction_warnings"])
                return cleared, lsteps, None
            if (lift_dz == 0.055 and lsteps == 0 and not self.episode.state.ended and lift_out.success
                    and lfb and lfb.get("stop_reason") == "planning_rejected"
                    and lift_out.action and lift_out.action.executed == "none"
                    and not lift_out.action.operator_required and 0.035 not in lift_dz_attempts):
                lift_dz_attempts.append(0.035)
                if preview_attempted is not None and 0.035 not in preview_attempted:
                    preview_attempted.append(0.035)
                idx += 1
                continue
            if (lsteps or self.episode.state.ended or idx == len(lift_dz_attempts) - 1 or not lift_out.success
                    or not lfb or lfb.get("stop_reason") != "planning_rejected"
                    or not lift_out.action or lift_out.action.executed != "none" or lift_out.action.operator_required):
                if lift_out.action:
                    lift_out.action = replace(lift_out.action, complete=False)
                if isinstance(lfb, dict):
                    lfb["targets_reached"] = False
                    lfb["failed_stage"] = "post_release_vertical_lift"
                    lfb["post_release_lift_blocked"] = True
                    lfb["post_release_lift_arms"] = [item[0] for item in candidates]
                    lfb["post_release_lift_attempted_dz_m"] = (
                        list(preview_attempted) if preview_attempted is not None else list(tried_dz)
                    )
                    lfb["requested_targets"] = deepcopy(raw_targets if raw_targets is not None else targets)
                    if lsteps == 0 and lfb.get("stop_reason") == "planning_rejected":
                        self._record_move_stagnation(
                            "post_release_vertical_lift",
                            {item[0]: tuple(float(v) for v in item[1]) for item in candidates},
                            lfb,
                            self.episode.state,
                        )
                    if (not self.episode.state.ended
                            and self.episode.description.environment.metadata.get("safe_path_preview")
                            and hasattr(self.episode.env, "preview")):
                        from twin_rua.tools.gripper.pose import quaternion_to_rpy
                        st_now = self.episode.state
                        cands_now = [
                            (item[0], st_now.arms[item[0]].control_pose.position,
                             quaternion_to_rpy(st_now.arms[item[0]].control_pose.quaternion),
                             item[3] if len(item) >= 4 else None)
                            if item[0] in st_now.arms else item
                            for item in candidates
                        ]
                        motion_now = MotionExecutor(ClientPrimitiveBackend(self.episode.env, st_now))
                        lfb["safe_retraction_alternatives"] = self._probe_safe_retraction_alternatives(
                            motion_now, st_now, cands_now, targets)
                    ret_hint = ", or return_to_initial=true" if joint_home else ""
                    if lfb.get("safe_retraction_alternatives"):
                        lfb["post_release_lift_note"] = (
                            "Automatic post-release vertical clearance lift (+55mm/+35mm at fixed current orientation) failed "
                            "before the requested lateral target move was attempted. Do not keep tweaking the lateral target pose; "
                            "first execute one of safe_retraction_alternatives (e.g. a short vertical lift with relaxed orientation, "
                            f"a horizontal backout along -approach_axis{ret_hint})."
                        )
                    else:
                        lfb["post_release_lift_note"] = (
                            "Automatic post-release vertical clearance lift (+55mm/+35mm at fixed current orientation) failed "
                            "before the requested lateral target move was attempted. Do not keep tweaking the lateral target pose; "
                            f"first execute a short vertical lift with relaxed orientation or horizontal backout along -approach_axis{ret_hint}."
                        )
                return [], lsteps, lift_out
            idx += 1
        raise RequestRejected("Post-release vertical clearance unavailable")

    def preview_grasp_entry(self, pregrasp: dict, grasp: dict) -> dict:
        """Check a short final entry from an already feasible pregrasp."""
        with self._preview_lock:
            state = self.episode.state
            self._sync_preview_cache(state)
            motion = MotionExecutor(ClientPrimitiveBackend(self.episode.env, state))
            commands = []
            for move in (pregrasp, grasp):
                targets, _ = self._metric_targets(move["targets"])
                request = MoveRequest(**{**move, "targets": targets})
                commands.append(motion.path_command(request, state))
            prefix, entry = commands
            key = "\n".join(c.model_copy(update={"arms": dict(sorted(c.arms.items()))}).model_dump_json()
                            for c in commands)
            fetched = self._preview_commands_cached(
                motion, state, [(key, entry, grasp)], cached_only=False, prefix=prefix)
            return dict(fetched.get(key) or self._previews[key], evaluated=True, cache_hit=key not in fetched)

    def preview_candidates(self, candidates, *, cached_only=False, include_post_release_lift=True, record_profiles=True):
        if not 1 <= len(candidates) <= MAX_PREVIEW_CANDIDATES:
            raise RequestRejected("Use one to eight native preview candidates")
        with self._preview_lock:
            return self._preview_candidates(
                candidates,
                cached_only=cached_only,
                include_post_release_lift=include_post_release_lift,
                record_profiles=record_profiles,
            )

    def _preview_candidates(self, candidates, *, cached_only, include_post_release_lift=True, record_profiles=True):
        from pydantic import ValidationError

        state = self.episode.state
        self._sync_preview_cache(state)

        motion = MotionExecutor(ClientPrimitiveBackend(self.episode.env, state))
        target_items = {}
        entries = []
        lift_items = []
        for candidate in candidates:
            if isinstance(candidate, MoveRequest):
                cand = candidate.model_dump(exclude_none=True)
            elif isinstance(candidate, dict):
                cand = deepcopy(candidate)
            else:
                raise RequestRejected("Each preview candidate must be a move dict or MoveRequest")
            raw_tlist = cand.get("targets")
            if cand.get("return_to_initial") or not isinstance(raw_tlist, (list, tuple)) or not raw_tlist:
                raise RequestRejected("Preview candidates must supply non-empty move targets")
            norm_targets = [
                t.model_dump(exclude_none=True) if hasattr(t, "model_dump") else deepcopy(t)
                for t in raw_tlist
            ]
            if not all(isinstance(t, dict) for t in norm_targets):
                raise RequestRejected("Preview candidates must supply non-empty move targets")
            cand["targets"] = norm_targets
            converted, _ = self._metric_targets(norm_targets)
            try:
                request = MoveRequest(**{**cand, "targets": converted})
            except ValidationError as exc:
                raise RequestRejected(str(exc)) from exc
            command = motion.path_command(request, state)
            key = command.model_copy(update={"arms": dict(sorted(command.arms.items()))}).model_dump_json()
            target_items[key] = command
            lift_info = None
            if include_post_release_lift:
                lift_cands = self._post_release_lift_candidates(converted, mutate=False)
                if lift_cands:
                    pair = []
                    for lift_dz in (0.055, 0.035):
                        lift_move = self._post_release_lift_move(lift_cands, lift_dz)
                        lift_cmd = motion.path_command(MoveRequest(**lift_move), state)
                        lift_key = lift_cmd.model_copy(
                            update={"arms": dict(sorted(lift_cmd.arms.items()))}).model_dump_json()
                        lift_items.append((lift_key, lift_cmd, lift_move))
                        pair.append((lift_dz, lift_key))
                    lift_info = (lift_cands, pair)
            entries.append((key, request, cand, converted, lift_info))

        all_fetched = self._preview_commands_cached(motion, state, lift_items, cached_only=cached_only)

        def _get_preview(k):
            return all_fetched.get(k) if k in all_fetched else self._previews.get(k)

        # Match execution's first feasible lift. A blocked lift still gets a direct
        # target diagnostic, but a successful lift needs a distinct cache key.
        prefixes = {key: cmd for key, cmd, _ in lift_items}
        batches = {}
        for i, (key, req, cand, converted, lift_info) in enumerate(entries):
            prefix_key = None
            if lift_info:
                prefix_key = next((k for _, k in lift_info[1] if (_get_preview(k) or {}).get("feasible")), None)
            cache_key = prefix_key + "\n" + key if prefix_key else key
            entries[i] = (cache_key, req, cand, converted, lift_info)
            batches.setdefault(prefix_key, []).append((cache_key, target_items[key], cand))
        for prefix_key, items in batches.items():
            all_fetched.update(self._preview_commands_cached(
                motion, state, items, cached_only=cached_only, prefix=prefixes.get(prefix_key)))

        profiles = motion_profiles(self.episode.description.environment.metadata.get("motion_profiles"))

        def _record_profile(req_obj, cand_obj):
            if len(cand_obj["targets"]) != 1:
                return
            t0 = cand_obj["targets"][0]
            p0 = t0.get("pose")
            if not (isinstance(p0, (list, tuple)) and len(p0) >= 3 and t0.get("arm")):
                return
            p_eff = req_obj.parameters(profiles)
            lst = self._preview_profiles.setdefault(t0["arm"], [])
            lst.append({
                "pose": tuple(float(v) for v in p0[:3]),
                "profile": req_obj.profile,
                "pos_tol": float(p_eff.position_tolerance_m),
                "ori_tol": float(p_eff.orientation_tolerance_rad),
            })
            if len(lst) > 32:
                del lst[:-32]

        results = []
        for key, req_obj, cand_obj, converted, lift_info in entries:
            orig_rep = _get_preview(key)
            if orig_rep is None:
                results.append({"feasible": None, "evaluated": False,
                                "reason": "not_previewed"})
                continue
            if lift_info is None:
                res_item = {**deepcopy(orig_rep), "evaluated": True,
                            "cache_hit": key not in all_fetched or bool(orig_rep.get("cache_hit", False))}
                if record_profiles and res_item.get("feasible") is True:
                    _record_profile(req_obj, cand_obj)
                results.append(res_item)
                continue
            lift_cands, pair = lift_info
            (_, l55_key), (_, l35_key) = pair
            l55_rep = _get_preview(l55_key)
            l35_rep = _get_preview(l35_key)
            if cached_only and (l55_rep is None or l35_rep is None):
                results.append({"feasible": None, "evaluated": False,
                                "reason": "not_previewed"})
                continue
            orig_feasible = bool(orig_rep["feasible"])
            cache_hit = all(
                k not in all_fetched or bool(_get_preview(k).get("cache_hit", False))
                for k in (key, l55_key, l35_key)
            )
            if l55_rep["feasible"] or l35_rep["feasible"]:
                chosen_dz, chosen_rep = (0.055, l55_rep) if l55_rep["feasible"] else (0.035, l35_rep)
                res = {**deepcopy(orig_rep), "evaluated": True, "cache_hit": cache_hit}
                res["post_release_vertical_lift"] = {
                    "required": True,
                    "feasible": True,
                    "arms": [item[0] for item in lift_cands],
                    "lift_dz_m": chosen_dz,
                    "planned_native_steps": chosen_rep.get("planned_native_steps", 0),
                }
                if not orig_feasible:
                    res["failed_stage"] = "requested_target"
                elif record_profiles and res.get("feasible") is True:
                    _record_profile(req_obj, cand_obj)
                results.append(res)
            else:
                lift_reason = l35_rep.get("reason") or l55_rep.get("reason") or "ik_failed"
                lift_targets_rep = deepcopy(l35_rep.get("targets") or l55_rep.get("targets") or {})
                res = {
                    "feasible": False,
                    "evaluated": True,
                    "cache_hit": cache_hit,
                    "move": None,
                    "reason": lift_reason,
                    "failed_stage": "post_release_vertical_lift",
                    "post_release_lift_blocked": True,
                    "requested_target_direct_feasible": orig_feasible,
                    "targets": lift_targets_rep,
                    "post_release_vertical_lift": {
                        "required": True,
                        "feasible": False,
                        "arms": [item[0] for item in lift_cands],
                        "attempted_dz_m": [0.055, 0.035],
                        "reason": lift_reason,
                        "targets": deepcopy(lift_targets_rep),
                    },
                }
                lift_skipped = l35_rep.get("recovery_search_skipped") or l55_rep.get("recovery_search_skipped")
                orig_skipped = orig_rep.get("recovery_search_skipped")
                if lift_skipped:
                    res["recovery_search_skipped"] = lift_skipped
                elif orig_skipped:
                    res["recovery_search_skipped"] = orig_skipped
                if orig_skipped:
                    res["requested_target_recovery_search_skipped"] = orig_skipped
                if not cached_only:
                    res["safe_retraction_alternatives"] = self._probe_safe_retraction_alternatives(
                        motion, state, lift_cands, converted)
                results.append(res)

        return {"results": results, "state_version": state.state_version,
                "native_steps_before": state.native_steps, "native_steps_after": state.native_steps,
                "executed_native_steps": 0, "robot_state_unchanged": True}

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
                                 openings={target["arm"]: target["gripper"] for target in targets if "gripper" in target})
        return self._run_motion_program(request, "gripper", cameras=self._action_cameras(request.arms),
                                        opening_feedback=opening_feedback)

    def grasp(self, targets=None, steps=GRASP_STEPS, policy=None):
        if policy == "disallow":
            self._action_policy["grasp"] = "disallow"
            state = self.episode.state
            return ToolOutput(extra={"action": "grasp", "policy": "disallow", "status": "recorded_disallowed",
                                     "executed_native_steps": 0, "state_version": state.state_version, "native_steps": state.native_steps})
        if self._action_policy.get("grasp") == "disallow":
            raise RequestRejected(
                "Action 'grasp' is tagged policy='disallow' for this episode; "
                "use a permitted alternative action mode."
            )
        if policy == "allow":
            self._action_policy["grasp"] = "allow"
        elif self._action_policy.get("grasp") != "allow":
            raise RequestRejected(
                "First use of 'grasp' requires a one-time episode permission tag: "
                "re-check the task instruction for any action-mode restrictions, then "
                "retry with policy='allow' to execute or call grasp(policy='disallow') to lock it out."
            )
        for t in targets or ():
            if isinstance(t, dict) and "arm" in t:
                self._recently_released_arms.pop(t["arm"], None)
        return self._gripper(targets, "grasp", steps)

    def release(self, targets, steps=RELEASE_STEPS):
        from .opening import TRUE_EMPTY_MARGIN_M, _gap, _pressed
        pre_arms = dict(getattr(getattr(self.episode, "state", None), "arms", None) or {})
        models = (getattr(getattr(getattr(self.episode, "description", None), "environment", None), "metadata", None) or {}).get("gripper_opening_models") or {}
        twin_rows = getattr(getattr(self.episode, "twin", None), "rows", None) or {}
        twin_held_arms = {
            r.get("held_by") for r in twin_rows.values()
            if isinstance(r, dict) and r.get("held_by")
        }
        out = self._gripper(targets, "release", steps)
        fb = out.extra.get("feedback") if isinstance(out.extra, dict) else None
        if isinstance(fb, dict) and (fb.get("executed_native_steps") or 0) > 0:
            arms = self.episode.state.arms
            released = []
            for t in targets or ():
                if isinstance(t, dict) and t.get("arm") in arms:
                    arm_name = t["arm"]
                    pre = pre_arms.get(arm_name)
                    pre_cmd = getattr(pre, "gripper_command", None) if pre is not None else None
                    pre_gap = _gap(pre) if pre is not None else None
                    min_m = (models.get(arm_name) or {}).get("min_opening_m")
                    if not (isinstance(min_m, (int, float)) and not isinstance(min_m, bool)):
                        min_m = 0.0008
                    confirmed_empty_closed = (
                        arm_name not in twin_held_arms
                        and pre is not None
                        and not bool(_pressed(pre))
                        and pre_gap is not None
                        and pre_gap <= float(min_m) + TRUE_EMPTY_MARGIN_M
                    )
                    was_closed_or_holding = (
                        not confirmed_empty_closed
                        and (
                            arm_name in twin_held_arms
                            or (pre is not None and isinstance(pre_cmd, (int, float)) and not isinstance(pre_cmd, bool) and pre_cmd < 0.5)
                            or (pre is not None and bool(_pressed(pre)))
                        )
                    )
                    if was_closed_or_holding:
                        self._recently_released_arms[arm_name] = {
                            "pos": list(arms[arm_name].control_pose.position),
                            "step": int(self.episode.state.native_steps),
                        }
                        released.append(arm_name)
            self._prune_move_stagnation(self.episode.state, cleared_lift_arms=released)
        return out

    def hold(self, steps=1):
        cameras = [camera.name for camera in self.episode.description.environment.cameras if camera.role == "scene"]
        request = HoldRequest(steps=steps)
        return self._run_motion_program(request, "hold", cameras=cameras[:1] or None)

    def press(self, arm, entry_pose=None, target_pose=None, axis=None,
              max_travel_m=None, retract_m=None, mode="press", search_radius_m=0.0):
        import math as _math
        for pname, pval in (("entry_pose", entry_pose), ("target_pose", target_pose)):
            if isinstance(pval, (list, tuple)) and len(pval) == 6:
                if any(isinstance(a, (int, float)) and not isinstance(a, bool) and _math.isfinite(a) and abs(float(a)) > 2 * _math.pi + 1e-4 for a in pval[3:]):
                    raise RequestRejected(
                        f"{pname}[3:] orientation must be Euler XYZ in RADIANS (within [-2*pi, 2*pi] plus 1e-4 rounding allowance, "
                        "e.g. 1.5708 for 90 deg; read control_pose.rpy_xyz_rad), not degrees."
                    )
        req_data = {
            "arm": arm,
            "entry_pose": entry_pose,
            "target_pose": target_pose,
            "max_travel_m": max_travel_m,
            "retract_m": retract_m,
            "mode": mode,
            "search_radius_m": search_radius_m,
        }
        if axis is not None:
            req_data["axis"] = axis
        request = PressRequest(**req_data)
        cameras = self._action_cameras([request.arm])
        bottom_state_box: dict = {"images": [], "calibration": {}, "meta": None, "error": None}

        def capture_bottom(bottom_state):
            if cameras == [] or not self.episode.description.environment.cameras:
                return
            # A failed capture on a later insertion attempt must not reuse an earlier image.
            bottom_state_box.update(images=[], calibration={}, meta=None, error=None)
            try:
                snap = self.episode.observation(cameras, fresh=False)
                if snap is None:
                    return
                raw_imgs = snapshot_images(self.episode.env, snap, cameras, mirror=self.episode.artifact_mirror)
                prefixed = [
                    ImageAttachment(im.data, mime_type=im.mime_type, name=f"press_bottom_{im.name}")
                    for im in raw_imgs
                ]
                meta = snapshot_metadata(snap, [im.name for im in raw_imgs], mirror=self.episode.artifact_mirror)
                cal = {f"press_bottom_{k}": v for k, v in meta.get("camera_calibration", {}).items()}
                native_cams = [im.name for im in raw_imgs]
                bottom_sid = snap["snapshot_id"]
                bottom_state_box["images"] = prefixed
                bottom_state_box["calibration"] = cal
                bottom_state_box["meta"] = {
                    "phase": "press_bottom",
                    "snapshot_id": bottom_sid,
                    "state_version": snap["state_version"],
                    "native_steps": bottom_state.native_steps,
                    "observation_path": meta.get("observation_path"),
                    "captured_at": snap.get("captured_at"),
                    "image_cameras": [im.name for im in prefixed],
                    "native_cameras": native_cams,
                    "query_cameras": {
                        f"press_bottom_{c}": {"phase": "press_bottom", "snapshot_id": bottom_sid, "camera": c}
                        for c in native_cams
                    },
                }
            except Exception as error:  # noqa: BLE001 - capture failure must not abort retract
                bottom_state_box["error"] = f"{type(error).__name__}: {error}"

        def extra_output():
            extra_fields = {}
            if bottom_state_box["meta"] is not None:
                extra_fields["press_bottom_snapshot"] = bottom_state_box["meta"]
            if bottom_state_box["error"] is not None:
                extra_fields["press_bottom_artifact_error"] = bottom_state_box["error"]
            return {
                "prefix_images": bottom_state_box["images"],
                "prefix_calibration": bottom_state_box["calibration"],
                "extra_fields": extra_fields or None,
            }

        out = self._run_motion_program(
            request,
            "press",
            cameras=cameras,
            extra_kwargs={"on_bottom": capture_bottom},
            extra_output=extra_output,
        )
        fb = out.extra.get("feedback") if isinstance(out.extra, dict) else None
        if isinstance(out.extra, dict):
            from twin_rua.tools.scene.press_aliases import record_press_snapshots
            bmeta = bottom_state_box["meta"]
            post_sid = out.extra.get("snapshot_id")
            post_cams = [c for c in (out.extra.get("image_cameras") or ()) if not str(c).startswith("press_bottom_")]
            exec_steps = int((fb or {}).get("executed_native_steps", 0) or 0) if isinstance(fb, dict) else 0
            if bmeta is not None or exec_steps > 0:
                record_press_snapshots(self.episode, bmeta, post_sid, post_cams)
            image_sources = {}
            if isinstance(bmeta, dict):
                image_sources.update(bmeta.get("query_cameras") or {})
            if post_sid is not None:
                for c in post_cams:
                    image_sources[c] = {"phase": "post_lift", "snapshot_id": post_sid, "camera": c}
            if image_sources:
                out.extra["image_sources"] = image_sources
        if isinstance(fb, dict):
            if fb.get("stop_reason") == "in_hand_slip":
                fb["visual_confirmation_note"] = (
                    "The jaws narrowed while holding the object. Insertion stopped in place because the object "
                    "may have slipped in the grip. Inspect wrist/head RGB and remeasure the object's pose "
                    "relative to the jaws before retrying."
                )
            if bottom_state_box["meta"] is not None:
                fb["bottom_observation"] = bottom_state_box["meta"]
            if int(fb.get("executed_native_steps", 0) or 0) > 0:
                self._recently_released_arms.pop(request.arm, None)
        return out
