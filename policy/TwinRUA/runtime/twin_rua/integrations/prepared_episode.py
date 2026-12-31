"""Lifecycle and acknowledged state for a prepared environment episode."""
from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

from pydantic import ValidationError

from twin_rua.artifacts.run import write_json_atomic
from twin_rua.integrations.base import EpisodeOutcome
from twin_rua.integrations.composition import assemble_tools
from twin_rua.services.environment.client import EnvironmentClient, EnvironmentRequestError
from twin_rua.services.environment.contracts import CaptureRequest, FinishRequest, RequestRejected
from twin_rua.services.environment.device_contracts import DeviceEpisodeInfo, parse_state, parse_reply
from twin_rua.services.twin.contracts import ActionEvidence
from twin_rua.services.twin.features import enabled, features
from twin_rua.telemetry.logging import get_logger
from twin_rua.tools.toolkit import ToolOutput

logger = get_logger("episode")
_SLIP = ("For rigid slip or a large unexpected jaw-gap drop, stop compression and carry, verify or regrasp, "
         "and remeasure displaced targets and receptacles before release. A thin or deformable pinch can have "
         "a tiny measured gap while visibly held in RGB.")
_release_arms = ContextVar("release_arms", default=())

@dataclass(frozen=True)
class _ReleaseEvidence(ActionEvidence):
    arms: dict[str, dict]
    arm: str | None
    action: str = "release"

def _dedup_twin_query_receipt(block: dict, extra: dict) -> dict:
    """Drop duplicated twin_query payload keys already present at top-level extra (ISS-E29)."""
    if not isinstance(block, dict) or not isinstance(extra, dict):
        return block
    shared = set(extra)
    if "objects" in shared:
        shared.update(("selected", "selection"))
    dropped = [k for k in ("objects", "geometry", "found", "selected", "selection") if k in block and k in shared]
    out = {k:v for k,v in block.items() if k not in dropped}
    if dropped:
        out["deduped_from_top_level"] = dropped
    return out


def _thin_grasp_candidates(twin, position, deadband_max):
    """None rules out a review. An empty list permits an as-yet unfitted target."""
    from twin_rua.services.twin.attachment import _thin_at_deadband

    cv = getattr(twin, "cv", None)
    if cv is not None and not cv.acquire(timeout=.25):
        return None
    try:
        rows = [(uid, row.get("label") or "", row.get("xyz_m"), row.get("size_m"))
                for uid, row in getattr(twin, "rows", {}).items()
                if not row.get("merged_into") and (row.get("admission") or {}).get("state") != "rejected"]
    finally:
        if cv is not None:
            cv.release()

    nearby_size = thick_at_pads = nearby_thin = False
    candidates = []
    for uid, label, xyz, size in rows:
        distance = math.dist(position, xyz) if xyz is not None else math.inf
        thickness = min(size) if size is not None and len(size) == 3 else None
        if distance <= .12 and thickness is not None:
            nearby_size = True
        candidate = dict(uid=uid, label=label, xyz_m=xyz, size_m=size)
        if thickness is None or _thin_at_deadband(candidate, deadband_max):
            nearby_thin |= distance <= .12
            candidates.append((distance, candidate))
        elif distance <= .04 and thickness > .008:
            thick_at_pads = True
    if nearby_size and not nearby_thin and (thick_at_pads or not candidates):
        return None
    return [row for _, row in sorted(candidates, key=lambda item: item[0])[:6]]


class _SameStateRetries:
    """Detect >=5 consecutive zero-step rejections at an unchanged state (ISS-E17)."""

    def __init__(self):
        self.step, self.count, self.reasons = None, 0, []

    def record(self, before_step, after_step, tool, output, arguments):
        extra = output.extra if isinstance(output.extra, dict) else {}
        fb = extra.get("feedback") if isinstance(extra.get("feedback"), dict) else {}
        unreachable = tool == "twin_query" and arguments.get("kind") == "kinematics" and extra.get("reachable") is False
        advanced = after_step > before_step
        if not advanced and output.success and not fb.get("rejected") and not unreachable:
            return
        if advanced or self.step != after_step:
            self.step, self.count, self.reasons = after_step, 0, []
        if advanced:
            return
        self.count += 1
        reason = extra.get("error") or extra.get("reason") or fb.get("reason") or (
            output.error if isinstance(output.error, str) and output.error else tool)
        self.reasons = [*self.reasons[-4:], f"{tool}:{str(reason)[:60]}"]
        if self.count >= 5:
            return dict(consecutive_rejections=self.count, native_steps=after_step, recent=self.reasons,
                        advice=f"{self.count} consecutive zero-step rejections at step {after_step}; "
                               "stop retrying the same target—retract/rebranch, switch arm, or re-measure before moving.")

class Episode:
    """One projection of service receipts, shared by all episode tools."""

    def __init__(self, env, description, output, *, artifacts):
        self.twin = None
        self.visual_critic = None
        self._pending_thin_grasps = {}
        self.env, self.description, self.output = env, description, Path(output)
        self.artifacts = artifacts
        # Mirror service snapshots once for local image consumers.
        self.artifact_mirror = env.attach_artifact_store(self.artifacts)
        self.task_requirements = ""
        self.latest_snapshot = env.record(0)
        self.initial_snapshot = self.latest_snapshot
        self.state = parse_state(self.latest_snapshot["state"], description)
        self.initial_arms = {k: arm.model_copy(deep=True) for k, arm in getattr(self.state, "arms", {}).items()}
        self.latest_feedback = None
        self.recent_observations = []
        self._finish_review, self._compact_epoch = None, 0
        self._tool_events, self._finish_attempts = [], []
        self.finished, self.outcome, self.finish_request = False, None, None
        self.storage_errors = {}
        self.instruction = description.metadata.get("instruction", description.task)

    @cached_property
    def reach_tools(self):
        from twin_rua.tools.gripper.provider import GripperTools
        return GripperTools(self)

    @property
    def remaining_steps(self):
        if isinstance(self.description, DeviceEpisodeInfo):
            return None
        return max(0, self.description.environment.max_episode_steps - self.state.native_steps)

    @property
    def task_success(self):
        return None if self.outcome is None else self.outcome["task_success"]

    def require_active(self):
        if self.finished or self.env.uncertain or self.state.ended:
            raise RequestRejected("The episode is not available for a new physical action")

    def invoke(self, handler, **arguments):
        name = handler.__name__
        skip_twin = enabled("RD_CODEX_RECEIPT_GUARD") and name == "read_skill"
        attach_twin = self.twin is not None and not skip_twin
        is_action = attach_twin and name in {"move", "grasp", "release", "hold", "press"}
        track_effect = is_action and getattr(self.twin, 'effects', None) is not None
        before = (self.latest_snapshot or {}).get("snapshot_id") if track_effect else None
        sync_needed = attach_twin and not is_action
        if sync_needed and enabled("RD_BATCH12_SYNC_BYPASS"):
            sync_needed = self._needs_twin_sync(name, arguments)
        sync = self.twin.sync() if sync_needed else {}
        start_version = self.twin.version if attach_twin else None
        held = self._held_by_arm() if is_action else {}
        start_state = self.state if held or (is_action and name == "move") else None
        ctx_guard = enabled("RD_TWIN_CONTEXT_GUARD")
        raw_before_step = getattr(getattr(self, "state", None), "native_steps", 0)
        before_step = raw_before_step if ctx_guard or is_action else 0
        # Primitive acknowledgements arrive before the aggregate tool feedback.
        targets = (arguments.get("targets") or ()) if is_action and name == "release" else ()
        token = _release_arms.set(tuple(t["arm"] for t in targets if isinstance(t, dict) and t.get("arm")))
        try:
            output = self._invoke(handler, arguments)
        finally:
            _release_arms.reset(token)
        if name != "finish":
            extra_d = output.extra if isinstance(output.extra, dict) else {}
            fb_d = extra_d.get("feedback") if isinstance(extra_d.get("feedback"), dict) else {}
            after_step = getattr(getattr(self, "state", None), "native_steps", raw_before_step)
            exec_steps = int(fb_d.get("total_executed_native_steps") or fb_d.get("executed_native_steps") or 0)
            policy_disallow = (
                name == "grasp"
                and (extra_d.get("policy") == "disallow" or (isinstance(arguments, dict) and arguments.get("policy") == "disallow"))
            )
            did_actuate = (
                not extra_d.get("no_execution")
                and not fb_d.get("no_execution")
                and (
                    (isinstance(after_step, int) and isinstance(raw_before_step, int) and after_step > raw_before_step)
                    or exec_steps > 0
                    or bool(extra_d.get("partial_motion"))
                    or bool(extra_d.get("execution_uncertain"))
                )
            )
        if is_action:
            self._motion_progress(output, before_step)
        if ctx_guard and name in {"move", "grasp", "release", "hold", "press", "check_reach", "twin_query"}:
            tracker = self.__dict__.setdefault("_same_state_retries", _SameStateRetries())
            warn = tracker.record(before_step, self.state.native_steps, name, output, arguments)
            if warn is not None:
                output.extra["same_state_retry_warning"] = warn
        if enabled("RD_EMPTY_GRASP_GUARD", "1") and name in {"grasp", "move", "hold"}:
            self._track_empty_grasp(name, output)
        if enabled("RD_BATCH11_RECOVERY") and name == "move":
            self._attach_zero_step_capacity_recovery(arguments, output)
        if attach_twin:
            from twin_rua.tools.presentation import round_physical
            selection=output.extra if name=="twin_query" and output.success else None
            sid = output.extra.get('snapshot_id')
            latest = getattr(self, 'latest_snapshot', None) or {}
            live = getattr(self.state, 'state_version', None)
            superseded = bool(sid and latest.get('snapshot_id') not in (None, sid) and latest.get('state_version') == live)
            source = dict(snapshot_id=sid, live_state=live, superseded=superseded,
                          unavailable=not sid and (not output.success or is_action or name in ('locate', 'view_env_state')),
                          **{k:output.extra[k] for k in ('state_version','captured_at','native_steps','snapshots_used') if k in output.extra})
            reach={}
            if name in {"locate","twin_query"} and output.success:
                objects=selection.get("objects",[]) if selection is not None else [output.extra]
                if len(objects) == 1 and (uid := objects[0].get("uid")):
                    obj = objects[0]
                    from twin_rua.services.twin.reach import summaries
                    sid=output.extra["snapshot_id"]
                    if (sid and not superseded and sid == self.twin.snapshot_id
                            and self.twin.state_version == live and not source.get('snapshots_used')):
                        try:
                            summaries(self, objects)
                            if 'reach' in obj:
                                output.extra['reach_solver'] = 'native_path_preview'
                        except EnvironmentRequestError:
                            obj.pop('reach', None)  # The service may have advanced.
                    if 'reach' in obj:
                        reach[uid] = obj['reach'] = round_physical(obj['reach'])
            if track_effect:
                after = output.extra.get('snapshot_id')
                if after is None and self.state.native_steps > before_step:
                    after = (self.latest_snapshot or {}).get('snapshot_id')
                output.extra['action_effect'] = round_physical(self.twin.action_effect(
                    before, after, before_step, self.state.native_steps,
                    uncertain=bool(output.extra.get('execution_uncertain'))))
            if name == "release" and did_actuate and (not track_effect or not after
                    or getattr(self.twin, "snapshot_id", after) != after):
                sync = self.twin.sync(force=True)
            if is_action and isinstance(fb := output.extra.get("feedback"), dict):
                if name == "move" and fb.get("total_executed_native_steps", fb.get("executed_native_steps")):
                    self._report_drift(fb, start_state)
                if fb.get('grip_gap_drift_warnings') or fb.get('grasp_slip_warning') or fb.get('slip_detected_arms'):
                    fb['contact_check'] = _SLIP
                elif (output.images and not getattr(self.state, "ended", False) and enabled("RD_TWIN_QUERY_CROPS")
                        and (name in {"grasp", "release"} or fb.get("targets_reached") is False
                             or (fb.get("profile") == "precision" and fb.get("executed_native_steps") == 1))):
                    fb.setdefault("contact_check", "Check measured displacement, residual and jaw gap against clearance. "
                                  "Inspect clean wrist and scene RGB for slip or tilt. Correct measured offsets while clear.")
            if held:
                self._report_holds(output, held, start_state, action_name=name)
            block = self.twin.block(self.state.model_dump()["arms"],name,selection,output.extra.get("uid"),
                                    start_version if is_action else None,
                                    source=source,reach=reach,locate_meta=output.extra.pop("_locate_meta",None),
                                    estimate=output.extra if name=="locate" and output.extra.get("quality")=="inferred" else None)
            if 'twin_scope' in block:
                if sid and (block.get('captured_at') is None or block.get('native_steps') is None):
                    if latest.get('snapshot_id') == sid:
                        m = latest
                    elif is_action:
                        m = {}
                    else:
                        try:
                            m = self.env.snapshot(sid)
                        except EnvironmentRequestError:
                            m = {}
                    if m.get('snapshot_id') == sid:
                        block.update(state_version=m.get('state_version'), captured_at=m.get('captured_at'),
                                     native_steps=m.get('state', {}).get('native_steps'))
                if reach:
                    obj.pop('reach', None)
                    output.extra.pop('reach_solver', None)
                output.extra.pop('twin_sync', None)
                output.extra.update({k:v for k,v in block.items() if k != 'version' or selection is not None})
                if name == 'locate':
                    output.extra['twin_version'] = block.get('version')
                sync = {}
            twin_payload = _dedup_twin_query_receipt(block, output.extra) if (ctx_guard and selection is not None) else block
            output.extra["twin"] = twin_payload if "historical" in block else round_physical(twin_payload)
            if track_effect:
                self._reconcile_holds(output.extra, self.twin)
                effect = output.extra['action_effect']
                warnings = [f"{arm} contact_conflict={h['contact_conflict']}" if h.get('contact_conflict') else f"{arm} unknown"
                            for arm, h in effect.get('holding', {}).items()
                            if isinstance(h, dict) and (h.get('contact_conflict') or h.get('state') == 'unknown')
                            and not (name == "release" and h.get('contact_conflict') == 'open_without_pressure')]
                if effect.get('status') == 'unknown' or not effect.get('complete'):
                    warnings.append(f"unknown ({effect.get('reason')})")
                warnings.extend(f"contact_conflict {e.get('reason')}" for e in effect.get('events', [])
                                if e.get('kind') == 'contact_conflict'
                                and not (name == "release" and e.get('reason') == 'open_without_pressure'))
                note = f"Recent effect/hold {', '.join(warnings)}. " if warnings else ''
                self._effect_warnings = [*getattr(self, '_effect_warnings', [])[-2:], note]
            if is_action and self.state.native_steps > before_step and output.extra.get('feedback'):
                self._arm_results(name, output.extra, held)
            if 'twin_scope' not in block and features(self.twin).history and name in {"move","grasp","hold"}:
                self._recap_first_hold(output)
            if features(self.twin).geometry and name in {'locate', 'twin_query', 'check_reach'}:
                from twin_rua.services.twin.answers import annotate_answer
                annotate_answer(name, output.extra, block, self.state.native_steps)
                output.extra = dict(geometry_evidence=output.extra.pop('geometry_evidence'), **output.extra)
            if sync:
                output.extra.setdefault("twin_sync",sync)
            import json
            expected={"view_env_state":{"record_index","snapshot_id","image_cameras","state","state_version"},
                      "capture_scene":{"cameras","snapshot_id","image_cameras","state","state_version"},
                      "locate":{"found","geometry","snapshot_id","quality","xyz_m","size_m","uid"},
                      "twin_query":{"found","objects","geometry","snapshot_id","version"}}
            for movement in ("move","grasp","release","hold","press"):
                expected[movement]={"state","feedback","snapshot_id","image_cameras"}
            if name == "locate" and "rejection" in output.extra:
                expected[name] = {"found", "geometry", "reason", "snapshot_id", "rejection"}
            if name=="locate" and output.extra.get("quality")=="search_region":
                expected[name]={"found","reason","candidates","checked_cameras","search_region","snapshot_id","geometry"}
            complete=expected.get(name,set())<=output.extra.keys()
            if "image_cameras" in output.extra:
                complete &= output.extra["image_cameras"]==[im.name for im in output.images]
            self.twin.log("receipt",tool=name,bytes=len(json.dumps(output.extra["twin"]).encode()),
                          fields_ok=complete if output.success else None,lag=block.get("lag"),success=output.success)
            if not output.success: self.twin.log("tool_error",tool=name)
        if name != "finish":
            if name in {"release", "grasp", "press"} and not policy_disallow and did_actuate:
                from twin_rua.services.twin.reach import clear_held_target_contexts
                fb_arms = list((fb_d.get("arms") or {}).keys()) if isinstance(fb_d.get("arms"), dict) else []
                if not fb_arms and isinstance(arguments, dict):
                    if isinstance(arguments.get("arm"), str):
                        fb_arms = [arguments["arm"]]
                    elif isinstance(arguments.get("arms"), (list, tuple)):
                        fb_arms = [a for a in arguments["arms"] if isinstance(a, str)]
                    elif isinstance(arguments.get("targets"), (list, tuple)):
                        fb_arms = [t["arm"] for t in arguments["targets"] if isinstance(t, dict) and isinstance(t.get("arm"), str)]
                clear_held_target_contexts(self, fb_arms or None)
            elif name == "move" and did_actuate:
                from twin_rua.services.twin.reach import retire_translated_held_targets
                retire_translated_held_targets(self, start_state, getattr(self, "state", None))
            if (did_actuate and not policy_disallow and name in {"grasp", "release", "move"}
                    and getattr(self, "visual_critic", None) is not None):
                try:
                    self._track_thin_grasps(name, output, fb_arms if name != "move" else (), after_step)
                except Exception as exc:
                    # An optional review must never turn an acknowledged action into a tool failure.
                    logger.warning("Thin grasp review unavailable (%s)", type(exc).__name__)
            events = self.__dict__.setdefault("_tool_events", [])
            events.append({
                "seq": len(events) + 1,
                "tool": name,
                "step_before": raw_before_step,
                "step_after": after_step,
                "success": bool(output.success),
            })
        return output

    def _track_thin_grasps(self, name, output, targeted, step):
        from twin_rua.services.visual_critic import CriticResult, visual_critic_enabled
        from twin_rua.tools.scene.perception import snapshot_images, snapshot_metadata

        pending = self.__dict__.setdefault("_pending_thin_grasps", {})
        for arm in targeted:
            pending.pop(arm, None)
        if not enabled("RD_THIN_GRASP_CRITIC", "1") or not visual_critic_enabled():
            pending.clear()
            return
        if name == "grasp":
            feedback = output.extra.get("feedback") or {}
            for arm, report in (feedback.get("arms") or {}).items():
                closure = report.get("closure") or {}
                if closure.get("outcome") != "thin_gap_retained" or closure.get("in_close_deadband") is not True:
                    continue
                state = self.state.arms[arm]
                position = list(state.control_pose.position)
                maximum = float(closure.get("deadband_max_gap_m") or state.metadata.get("gripper_deadband_max_m") or .0024)
                candidates = _thin_grasp_candidates(self.twin, position, maximum)
                if candidates is not None:
                    pending[arm] = dict(snapshot=self.latest_snapshot, pose_xyz=position, step=step,
                                        deadband_max_m=maximum, moves_seen=0, candidates=candidates)
            return
        if name != "move" or not pending:
            return

        def frames(snapshot, arm):
            cameras = (snapshot or {}).get("cameras") or {}
            names = [c for c in ("head", f"{arm}_wrist") if (cameras.get(c) or {}).get("rgb") is not None]
            if not names:
                return {}, {}
            images = snapshot_images(self.env, snapshot, names, mirror=self.artifact_mirror)
            meta = snapshot_metadata(snapshot, names, mirror=self.artifact_mirror)
            return {im.name: (im.data, im.mime_type) for im in images}, meta["camera_calibration"]

        for arm, entry in list(pending.items()):
            state = self.state.arms.get(arm)
            if (state is None or state.gripper_command > .05
                    or (state.metadata or {}).get("gripper_in_close_deadband") is not True):
                pending.pop(arm)
                continue
            position = list(state.control_pose.position)
            dz = position[2] - entry["pose_xyz"][2]
            dist = math.dist(position, entry["pose_xyz"])
            if dz < .012 and dist < .018:
                entry["moves_seen"] += 1
                if entry["moves_seen"] >= 2:
                    pending.pop(arm)
                continue
            pending.pop(arm)
            before, after = entry["snapshot"], self.latest_snapshot
            try:
                before_images, before_cal = frames(before, arm)
                after_images, after_cal = frames(after, arm)
                review = self.visual_critic.thin_grasp_audit(
                    arm=arm, before_images=before_images, after_images=after_images,
                    before_calibration=before_cal, after_calibration=after_cal,
                    before_pose_xyz=entry["pose_xyz"], after_pose_xyz=position,
                    deadband_max_m=entry["deadband_max_m"], candidate_summary=entry["candidates"],
                )
            except Exception as exc:
                review = CriticResult(False, "thin_grasp_audit", error=type(exc).__name__)
            output.extra.setdefault("thin_grasp_critic", {})[arm] = {
                **review.to_payload(), "before_snapshot_id": (before or {}).get("snapshot_id"),
                "after_snapshot_id": (after or {}).get("snapshot_id"),
                "lift_dz_m": round(dz, 4), "displacement_m": round(dist, 4),
            }
            if review.available and isinstance(review.result, dict):
                result = review.result
                evidence = " ".join(result["visual_evidence"].split())[:300]
                feedback = output.extra.setdefault("feedback", {})
                feedback.setdefault("thin_grasp_critic_summary", {})[arm] = (
                    f"verdict={result['verdict']} (conf={result['confidence']}): {evidence}")

    def _motion_progress(self, output, before):
        extra = output.extra
        fb = extra.get('feedback') or {}
        steps = max(self.state.native_steps - before, fb.get('total_executed_native_steps') or 0,
                    fb.get('executed_native_steps') or 0)
        if not steps:
            return
        if (not output.success or fb.get('no_execution') or fb.get('rejected') or
                fb.get('stop_reason') in ('planning_rejected', 'tracking_interrupted', 'operator_recovery_required', 'reachable_prefix', 'unsafe_motion')):
            extra.update(no_execution=False, acknowledged_native_steps=steps, partial_motion=True,
                         recovery='Motion already occurred. Recheck the endpoint and grip before replanning. Do not replay.')
            if not output.success:
                from twin_rua.tools.presentation import state_for_model
                extra.setdefault('state', state_for_model(self.state.model_dump(), twin=True))
                latest = getattr(self, 'latest_snapshot', None) or {}
                if latest.get('state_version') == self.state.state_version:
                    extra.setdefault('snapshot_id', latest.get('snapshot_id'))
            if extra.get('execution_status') == 'not_started':
                extra['execution_status'] = 'partial'
            if fb:
                fb.update(no_execution=False, total_executed_native_steps=steps)
            if output.action and output.action.executed == 'none':
                output.action = replace(output.action, executed='some', complete=False)

    def _attach_zero_step_capacity_recovery(self, arguments, output: ToolOutput) -> None:
        fb = output.extra.get("feedback") if isinstance(output.extra, dict) else None
        if (output.extra.get("partial_motion") or output.extra.get("execution_uncertain") or not isinstance(fb, dict)
                or fb.get("total_executed_native_steps") or fb.get("stop_reason") != "planning_rejected" or fb.get("executed_native_steps", 0) != 0
                or not isinstance(fb.get("plan"), dict) or fb["plan"].get("reason") != "step_limit"):
            return
        req_max = (arguments or {}).get("max_steps")
        if req_max is None:
            req_max = fb.get("requested_max_steps")
        try:
            req_max_i = int(req_max) if req_max is not None else 24
        except (TypeError, ValueError):
            req_max_i = 24
        profile = (arguments or {}).get("profile") or fb.get("profile") or "standard"
        output.extra["capacity_recovery"] = (
            f"Zero-step capacity reject (max_steps={req_max_i} < 24, profile={profile}). "
            "Raise max_steps to 24 (or switch free-space transit to profile='standard') and preview before moving."
            if req_max_i < 24 else f"Zero-step capacity reject at max_steps={req_max_i} (profile={profile}). "
            "Split into a nearer intermediate waypoint from actual_pose (or use profile='standard' in free space).")

    def _track_empty_grasp(self, name: str, output: ToolOutput) -> None:
        """Track consecutive empty closures separately from nearby pose retries."""
        if output.success and name == "grasp" and isinstance(output.extra, dict) and output.extra.get("policy") == "disallow":
            self._grasp_disallowed = True
            self.__dict__.pop("_empty_transit_streaks", None)
            return
        fb = output.extra.get("feedback") if output.success and isinstance(output.extra, dict) else None
        if not isinstance(fb, dict) or not isinstance(arms_fb := fb.get("arms", {}), dict):
            return
        streaks = self.__dict__.setdefault("_empty_grasps", {})
        jaws = fb.get("jaw_state") if isinstance(fb.get("jaw_state"), dict) else {}
        for arm in sorted(arms_fb or jaws) if name == "grasp" else ():
            report = arms_fb.get(arm, {})
            if not isinstance(report, dict):
                continue
            closure = report.get("closure")
            outcome = closure.get("outcome") if isinstance(closure, dict) else None
            deadband = outcome == "thin_gap_retained" and closure.get("in_close_deadband") is True
            if not deadband:
                self.__dict__.get("_deadband_grasps", {}).pop(arm, None)
            if report.get("closed_empty") or (jaws.get(arm) or {}).get("closed_empty"):
                outcome = "closed_empty"
            if not outcome:
                continue
            if not deadband and outcome != "closed_empty":
                streaks.pop(arm, None)
                continue
            count, near, last = streaks.get(arm, (0, 0, None))
            state = ((output.extra.get("state") or {}).get("arms") or {}).get(arm) or {}
            pos = (state.get("control_pose") or (state.get("metadata") or {}).get("control_pose") or {}).get("position")
            if not (isinstance(pos, (list, tuple)) and len(pos) == 3 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in pos)):
                pos = None
            if deadband:
                streaks.pop(arm, None)
                poses = self.__dict__.setdefault("_deadband_grasps", {})
                last = poses.pop(arm, None)
                if pos:
                    poses[arm] = tuple(pos)
                    if last and math.dist(pos, last) <= .030:
                        output.extra.setdefault("empty_grasp_guidance", {})[arm] = (
                            "Repeated <= 2.4 mm close deadband near this pose. Either empty closure or a thin item. "
                            "Verify wrist RGB co-motion with a small lift or adjust XY/Z/yaw. Do not repeat the identical grasp pose.")
                continue
            near = near + 1 if pos and last and math.dist(pos, last) <= .030 else 1
            streaks[arm] = count + 1, near, tuple(pos) if pos else None
            prefix = f"STOP after {count+1} consecutive minimum-gap closures. " if count else ""
            output.extra.setdefault("empty_grasp_guidance", {})[arm] = (
                f"{prefix}Jaws reached minimum gap (closed_empty). For thin or compliant material, verify with "
                "wrist RGB and a small lift before reopening. Inspect raw wrist and head images now (capture_scene or twin_query(crops=...) zoomed on jaws and target). "
                "Use the visible offset to fine-tune approach XY/Z/yaw. Do not loop locate/triangulate or repeat the pose.")
            if near > 1:
                output.extra.setdefault("empty_grasp_warning", []).append(f"Arm {arm} reached minimum gap {near} times near {list(pos)}.")
        if name in {"move", "hold"} and (fb.get("executed_native_steps") or 0) > 0 and not getattr(self, "_grasp_disallowed", False):
            prior = getattr(self, "_empty_transit_streaks", {})
            held = self._held_by_arm() if self.twin is not None else {}
            self._empty_transit_streaks = {arm:prior.get(arm, 0)+1 for arm,jaw in jaws.items()
                                           if isinstance(jaw, dict) and jaw.get("closed_empty") is True and arm not in held}
            for arm, count in sorted(self._empty_transit_streaks.items()):
                if count >= 2:
                    output.extra.setdefault("empty_transit_warning", []).append(
                        f"Arm {arm} jaws reached minimum gap (closed_empty) for {count} consecutive {name}/transit actions "
                        "with no confirmed load. Pause transport. For thin or compliant material, verify with wrist RGB "
                        "and a small lift before reopening.")

    @staticmethod
    def _reconcile_holds(extra, twin=None):
        """Aggregate jaw diagnostics arrive after the primitive exposure."""
        feedback = extra.get('feedback') or {}
        effect = extra['action_effect']
        holding = effect.get('holding', {})
        for arm, hold in holding.items():
            if not isinstance(hold, dict):
                continue
            report = (feedback.get('arms') or {}).get(arm) or {}
            check = extra.get('held_check', {}).get(arm, {})
            reason = hold.get('contact_conflict')
            if (report.get('closed_empty') or (feedback.get('jaw_state') or {}).get(arm, {}).get('closed_empty') or
                    (report.get('closure') or {}).get('outcome') == 'closed_empty' or check.get('status') == 'collapsed_to_minimum'):
                reason = 'closed_empty'
            elif report.get('wedged_zero_travel'):
                reason = 'wedged_zero_travel'
            elif check.get('status') in ('opened', 'not_pressing') and check.get('end_pressed') is False:
                reason = 'open_without_pressure'
            elif report.get('slip_detected') or any(arm in feedback.get(k, {}) for k in ('grip_gap_drift_warnings','grasp_slip_warning','slip_detected_arms')):
                reason = 'possible_slip'
            if reason and (hold.get('state') == 'confirmed' or hold.get('contact_conflict')):
                if hold.get('uid') and hasattr(twin, 'dispute_hold'):
                    twin.dispute_hold(effect.get('after_snapshot'), hold['uid'], arm, reason)
                holding[arm] = dict(state='unknown', contact_conflict=reason)
                for event in effect.get('events', []):
                    if event.get('uid') == hold.get('uid') and 'hold_confirmed' in (event.get('kind'), event.get('effect')):
                        event.pop('effect', None)
                        event.update(kind='contact_conflict', reason=reason)
                for obj in extra['twin'].get('objects', []):
                    if obj.get('held_by') == arm:
                        obj.pop('held_by')
                        obj.setdefault('attachment', {}).update(state='unverified', contact_conflict=reason)

    def _arm_results(self, name, extra, prior):
        """Keep arrival and possession independent, including the passive hand."""
        feedback, effect = extra['feedback'], extra.get('action_effect', {})
        reports, checks = feedback.get('arms', {}), extra.get('held_check', {})
        misses = self.__dict__.setdefault('_arrival_misses', {})
        complete = (extra.get('snapshot_id') and effect.get('complete') and effect.get('after_snapshot') == extra['snapshot_id']
                    and effect.get('covered_snapshot') == extra.get('snapshot_id'))
        results = {}
        participants = {arm for arm, hold in effect.get('holding', {}).items()
                        if isinstance(hold, dict) and (hold.get('uid') or hold.get('contact_conflict'))}
        warned = {arm for key in ('slip_detected_arms', 'grip_gap_drift_warnings', 'grasp_slip_warning')
                  if isinstance(items := feedback.get(key), (dict, list, tuple, set))
                  for arm in items if isinstance(arm, str) and arm}
        for arm in sorted(reports.keys() | prior.keys() | checks.keys() | participants | warned):
            report, check = reports.get(arm, {}), checks.get(arm, {})
            hold = effect.get('holding', {}).get(arm, {}) if complete else {}
            uid = hold.get('uid') if hold.get('state') == 'confirmed' else None
            measured = getattr(self.state, 'arms', {}).get(arm)
            gap = getattr(measured, 'metadata', {}).get('gripper_opening_m', report.get('actual_opening_m'))
            reached, reasons = report.get('pose_reached'), []
            if reached is False:
                misses[arm] = report.get('position_error_m')
                reasons.append('arrival_miss')
            elif reached is True or name == 'release' and arm in reports:
                misses.pop(arm, None)
            elif name == 'grasp' and arm in reports and arm in misses:
                reasons.append('prior_arrival_miss')
            loss = arm in warned or hold.get('contact_conflict') or check.get('status') in ('collapsed_to_minimum','not_pressing')
            closure_outcome = (report.get('closure') or {}).get('outcome') if isinstance(report.get('closure'), dict) else None
            stationary_grasp_candidate = (
                name == 'grasp' and arm in reports and not uid
                and (closure_outcome in ('stopped_on_obstruction', 'obstructed', 'thin_gap_retained')
                     or hold.get('state') == 'candidate')
            )
            if name != 'release' or arm not in reports:
                if loss or report.get('slip_detected') or report.get('closed_empty'):
                    uid = None
                    reasons.append('grip_loss_or_conflict')
                elif (arm in prior and uid not in prior[arm]) or (name == 'grasp' and arm in reports and not uid and not stationary_grasp_candidate):
                    reasons.append('held_identity_unverified')
            result = dict(pose_reached=reached, gap_m=gap, held_uid=uid, hold_state='confirmed' if uid else 'unknown')
            if reasons:
                result.update(invalidates_dependent_grasp_or_carry=reasons, arrival_error_m=misses.get(arm),
                              advice='Verify this arm before relying on arrival or possession.')
            results[arm] = result
        if results:
            feedback['arm_reconciliation'] = results

    def _recap_first_hold(self, output):
        """First receipt in which the Twin holds a row: one neutral line of its history (RD_TWIN_HISTORY)."""
        from twin_rua.services.twin.history import recap
        with self.twin.cv:
            if self.twin.snapshot_id != output.extra.get('snapshot_id'):
                return
            done, lines = self.twin.__dict__.setdefault("history_recapped", set()), []
            for uid, row in sorted(self.twin.rows.items()):
                if row.get("held_by") and not row.get('attachment', {}).get('contact_conflict') and not row.get("merged_into") and uid not in done and (line := recap(self.twin, uid)):
                    done.add(uid)
                    lines.append(line)
        if lines:
            output.extra["twin_history"] = lines

    def _held_by_arm(self):
        """Objects the Twin lists as held, by arm, when RD_HELD_CHECK is on."""
        from twin_rua.tools.gripper.opening import held_check_enabled
        if not held_check_enabled():
            return {}
        held = {}
        with self.twin.cv:
            for uid, row in sorted(self.twin.rows.items()):
                if row.get("held_by") and not row.get("merged_into"):
                    held.setdefault(row["held_by"], []).append(uid)
        return held

    def _report_drift(self, feedback, start):
        """Use only measured corrections, including delayed publications on an early carry."""
        twin = getattr(self, 'twin', None)
        if twin is None:
            return
        from twin_rua.services.twin.attachment import coarse_single_view_constant_grip, excessive_drift, validated_drift
        seen = self.__dict__.setdefault('_drift_warned', {})
        if hasattr(twin, 'cv'):
            with twin.cv:
                rows_snapshot = list(getattr(twin, 'rows', {}).items())
        else:
            rows_snapshot = list(getattr(twin, 'rows', {}).items())
        for uid, row in rows_snapshot:
            binding = row.get('attachment') or {}
            arm = binding.get('arm')
            drift = validated_drift(binding.get('measured_drift'))
            if (not drift or row.get('merged_into') or (not row.get('pose_valid', True) and binding.get('contact_conflict') != 'relative_pose_drift')
                    or binding.get('state') not in ('confirmed', 'candidate')
                    or (binding['state'] == 'candidate' and not binding.get('contact_observed'))
                    or binding.get('release_requested') or arm not in start.arms or arm not in self.state.arms):
                continue
            cmd = start.arms[arm].gripper_command
            if cmd >= .15 or self.state.arms[arm].gripper_command != cmd:
                continue
            key = (uid, binding.get('start_snapshot'))
            gap = feedback.get('grip_gap_drift_warnings', {}).get(arm)
            shifted = excessive_drift(drift)
            if gap is None and (seen.get(arm) == key or not shifted):
                continue
            if gap is None:
                measured = self.state.arms[arm]
                metadata = getattr(measured, 'metadata', None) or {}
                current = getattr(measured, 'gripper_opening_m', None)
                if current is None:
                    current = metadata.get('gripper_opening_m')
                env = getattr(getattr(self, 'description', None), 'environment', None)
                models = (getattr(env, 'metadata', None) or {}).get('gripper_opening_models', {})
                grip = {**metadata, **models.get(arm, {}), **(feedback.get('arms') or {}).get(arm, {}),
                        'gripper_opening_m': current}
                if coarse_single_view_constant_grip(row, grip):
                    continue
            if shifted:
                seen[arm] = key
            notice = gap if gap is not None else feedback.setdefault('grasp_slip_warning', {}).setdefault(arm, {})
            notice.update(uid=uid, **drift, advice=_SLIP)

    def _report_holds(self, output, held, start_state, *, action_name: str = ""):
        """Add measured hold support for Twin-held objects; a warning line only, never a block."""
        from twin_rua.tools.gripper.opening import hold_check
        from twin_rua.tools.presentation import round_physical
        if output.extra.get("feedback") is None or start_state is None:
            return
        models = self.description.environment.metadata.get("gripper_opening_models", {})
        checks, warnings, slip_diag = {}, [], []
        transit_guard = enabled("RD_TWIN_TRANSIT_GUARD")
        for arm, uids in held.items():
            if arm not in start_state.arms or arm not in self.state.arms:
                continue
            checks[arm], warning = hold_check(arm, uids, start_state.arms[arm], self.state.arms[arm],
                                              models.get(arm))
            if warning:
                warnings.append(warning)
            if (transit_guard and action_name != "release"
                    and checks[arm].get("status") == "collapsed_to_minimum"
                    and checks[arm].get("start_pressed") is True):
                def xyz(state):
                    obj = state.arms[arm]
                    pos = ((obj.get("control_pose") or {}).get("position") if isinstance(obj, dict)
                           else getattr(getattr(obj, "control_pose", None), "position", None))
                    return [round(float(v), 4) for v in pos] if pos is not None else None
                first, last = xyz(start_state), xyz(self.state)
                slip_diag.append(dict(arm=arm, uids=list(uids), status=checks[arm]["status"],
                    corridor_start_xyz_m=first, corridor_end_xyz_m=last,
                    action=f"Held object(s) {', '.join(uids)} lost jaw support during {action_name or 'transit'} "
                           f"between {first} and {last}. Stop transporting to destination; re-observe along this corridor."))
        if checks:
            output.extra["held_check"] = round_physical(checks)
        if slip_diag:
            output.extra["transit_slip_diagnosis"] = slip_diag
        if warnings:
            output.extra["warnings"] = output.extra.get("warnings", []) + warnings

    def _invoke(self, handler, arguments):
        try:
            return handler(**arguments)
        except Exception as error:
            if isinstance(error, EnvironmentRequestError):
                status = error.error.execution_status
                return ToolOutput(success=False, error=str(error), extra={
                    **(error.error.details if isinstance(self.description, DeviceEpisodeInfo) else {}),
                    "no_execution": status == "not_started", "execution_uncertain": status == "unknown",
                    "execution_status": status})
            if isinstance(error, (RequestRejected, ValidationError)):
                extra_rej: dict[str, Any] = {"no_execution": True}
                details = getattr(error, "details", None) if isinstance(error, RequestRejected) else None
                if isinstance(details, dict) and details:
                    import json
                    from twin_rua.tools.presentation import round_physical
                    rounded = round_physical(details)
                    if isinstance(rounded, dict):
                        try:
                            json.dumps(rounded, allow_nan=False)
                        except (TypeError, ValueError):
                            pass
                        else:
                            extra_rej = {**rounded, "no_execution": True}
                return ToolOutput(success=False, error=str(error), extra=extra_rej)
            logger.exception("Tool %s failed", handler.__name__)
            return ToolOutput(success=False, error="Tool execution failed",
                              extra={"execution_uncertain": self.env.uncertain})

    def publish(self, reply):
        self.state = reply.state_after
        self.latest_feedback = reply.feedback
        # Failed image publication cannot replace an acknowledged state with a stale one.
        self.latest_snapshot = reply.snapshot
        if self.twin:
            self._offer_twin_reply(reply)
        self.recent_observations.append({**({"command_index": self.state.completed_commands} if isinstance(self.description, DeviceEpisodeInfo)
                   else {"step_id": self.state.native_steps}),
            "state": self.state.model_dump(mode="json"), "feedback": reply.feedback,
            "snapshot_id": None if reply.snapshot is None else reply.snapshot["snapshot_id"]})
        self.recent_observations = self.recent_observations[-6:]
        return reply

    def _needs_twin_sync(self, name: str, arguments: dict) -> bool:
        """Bypass HostTwin.sync() for pure snapshot-immutable RGB/calibration/proprioceptive twin_query calls."""
        if name in {"move", "grasp", "release", "hold", "press", "read_skill", "list_skills", "wrist_view_orientation", "visual_audit"}:
            return False
        if name == "wrist_align":
            return bool(isinstance(arguments, dict) and arguments.get("uid") is not None)
        if name != "twin_query":
            return True
        coords = arguments.get("coordinates")
        points = coords.get("points", [coords]) if isinstance(coords, dict) else coords
        if isinstance(points, (list, tuple)) and any(isinstance(p, dict) and "uid" in p for p in points):
            return True
        if any(arguments.get(k) is not None for k in (
                "uid", "label", "term", "plan_grasp_place", "deformable_sheet", "camera", "point", "box")):
            return True
        kine = arguments.get("kinematics")
        if isinstance(kine, dict):
            tx = kine.get("transform")
            if isinstance(tx, dict) and not tx.get("held_uid") and not tx.get("uid") and ("arm" in tx or "xyz_m" in tx):
                if not any(k in kine for k in ("uid", "push", "look_at", "transfer")):
                    return False
            mode = kine.get("mode")
            if mode in ("fk_sites", "pose_math", "pivot_arc"):
                return False
            if mode == "tip_trim" or set(kine) == {"tip_trim"}:
                payload = kine.get("tip_trim", kine)
                return not isinstance(payload, dict) or any(
                    k in src for src in (payload, kine) for k in ("uid", "target_uid")
                )
            return True
        return not any(arguments.get(k) is not None for k in (
            "diff_snapshot_id", "crops", "color_regions", "coordinates", "triangulate"))

    def accept_primitive(self, reply, *, offer_twin: bool = True):
        """Keep acknowledged progress visible if a later step loses its ACK."""
        self.state = reply.state_after.model_copy(deep=True)
        self.latest_feedback = reply.feedback
        if reply.snapshot is not None:
            self.latest_snapshot = reply.snapshot
        if offer_twin and self.twin:
            self._offer_twin_reply(reply)

    def _offer_twin_reply(self, reply):
        # Device-only integrations do not promise scalar-gripper feedback.
        if isinstance(self.description, DeviceEpisodeInfo):
            self.twin.offer(reply.snapshot)
        else:
            evidence = ActionEvidence.from_reply(reply)
            if arms := _release_arms.get():
                evidence = _ReleaseEvidence(**evidence.to_dict(), arms={a: {} for a in arms}, arm=arms[0] if len(arms) == 1 else None)
            self.twin.offer(reply.snapshot, action=evidence)

    def observation(self, cameras=None, *, fresh=False):
        """Resolve current RGB and calibration. A fresh review bypasses the cache and waits for Twin."""
        descriptors = {camera.name: camera for camera in self.description.environment.cameras}
        names = list(descriptors) if cameras is None else cameras
        if not names or not set(names) <= descriptors.keys():
            raise ValueError("Observation requires available cameras")

        def complete(snapshot, state):
            if snapshot is None or snapshot["state_version"] != state.state_version:
                return False
            return all((frame := snapshot["cameras"].get(name)) is not None and frame.get("rgb") is not None
                       and (not descriptors[name].has_calibration or all(frame.get(k) is not None
                            for k in ("intrinsic_K", "T_world_from_optical"))) for name in names)

        snapshot = self.latest_snapshot
        if fresh or not complete(snapshot, self.state):
            snapshot = self.env.capture(CaptureRequest(cameras=names))
            state = parse_state(snapshot["state"], self.description) if fresh else self.state
            if state.state_version < self.state.state_version or not complete(snapshot, state):
                raise ValueError("Captured observation lacks current RGB or declared camera calibration")
            if fresh:
                self.state = state
            self.latest_snapshot = snapshot
            if self.twin:
                if fresh:
                    self.twin.observe_snapshot(snapshot)
                else:
                    self.twin.offer(snapshot)
            if self.recent_observations and self.recent_observations[-1]["state"]["state_version"] == self.state.state_version:
                self.recent_observations[-1]["snapshot_id"] = snapshot["snapshot_id"]
        self.artifact_mirror.mirror_ref(snapshot["manifest"])
        return snapshot

    def reset_finish_confirmation(self):
        self._compact_epoch += 1
        self._finish_review = None

    def finalize(self, *, reason, status=None, summary=""):
        if not self.finished:
            if not self.env.uncertain:
                self.finish_request = {"reason": reason, "status": status, "summary": summary}
            result = self.env.finish(FinishRequest(reason=reason, status=status))
            self._record_finish(result)
        return self.outcome

    def _record_finish(self, result):
        # A local write failure cannot undo the service's confirmed outcome.
        self.outcome = result["outcome"]
        self.finished = True
        for name, value in (("finish_request.json", self.finish_request),
                            ("native_outcome.json", self.outcome)):
            try:
                write_json_atomic(self.output / name, value, ensure_ascii=True,
                                  allow_nan=False, trailing_newline=True)
            except Exception as error:
                self.storage_errors[name] = f"{type(error).__name__}: {error}"
                logger.warning("Could not persist %s: %s", name, error)

    def robot_resources(self):
        """Resolve declared robot references through the shared verified mirror."""
        return [{"name": item["name"], "description": item["description"],
                 "path": str(self.artifact_mirror.local_path(item["artifact"])),
                 "media_type": item["artifact"]["media_type"], "sha256": item["artifact"]["sha256"]}
                for item in self.description.environment.metadata.get("robot_resources", [])]

    def image_paths(self, manifest):
        return {camera: str(self.artifact_mirror.local_path(item["rgb"]))
                for camera, item in manifest["cameras"].items()}

    def close(self):
        self.env.close()

class PreparedEpisodeSession:
    """Own connections and assemble explicitly supplied tool providers."""

    def __init__(self, context, *, binding_factory=None, requirements_loader=None, validate_episode=None):
        self.context, self.args = context, context.args
        self.binding_factory, self.validate_episode = binding_factory, validate_episode
        self.requirements_loader = requirements_loader
        self.episode = self.result = self.tool_assembly = None
        self.tool_providers = ()
        self.action_model_name = None
        self._resources = []
        self.closed = False

    def own(self, resource):
        self._resources.append(resource)
        return resource

    def start(self):
        args = self.args
        env = EnvironmentClient(args.env_url, tracer=self.context.tracer)
        try:
            info = env.connect()
            if args.tool_profile == "clean" and any(camera.has_depth for camera in info.environment.cameras):
                raise ValueError("clean supports calibrated RGB or RGB-only; start the environment service with depth disabled")
            args._episode_identity = info.model_dump(mode="json")
            args.camera_depth_enabled = {camera.name: camera.has_depth
                                         for camera in info.environment.cameras}
            for key, actual in (("run_id", info.episode_id), ("task", info.metadata.get("task_id", info.metadata.get("task", info.task))),
                                ("suite", info.metadata.get("suite")), ("seed", info.metadata.get("seed"))):
                expected = getattr(args, key, None)
                if expected is not None and str(expected) != str(actual):
                    raise ValueError(f"Episode {key} does not match the expected configuration value")
            self.episode = Episode(env, info, self.context.session_dir, artifacts=self.context.artifacts)
            if getattr(args, "instruction", None) is not None:
                self.episode.instruction = args.instruction
            if self.requirements_loader is not None:
                self.episode.task_requirements = self.requirements_loader(info.task)
            if self.validate_episode is not None:
                self.validate_episode(self)
            self.tool_assembly = assemble_tools(self, self.context.tool_modules)
            self.tool_providers = self.tool_assembly.providers
        except BaseException:
            self.close()
            if self.episode is None:
                env.close()
            raise

    def task_succeeded(self):
        return self.episode.task_success

    def finalize(self, *, agent_result, error):
        if self.result is None:
            episode = self.episode
            error = error or getattr(agent_result, "error", None)
            if episode.env.uncertain:
                try:
                    receipt = episode.env.reconcile()
                    if receipt and receipt.get("status") == "completed":
                        result = receipt["result"]
                        if "state_after" in result:
                            episode.publish(parse_reply(result, episode.description))
                        elif "outcome" in result:
                            episode._record_finish(result)
                except Exception:
                    logger.exception("Could not reconcile the pending episode request")
            if episode.env.uncertain:
                self.result = EpisodeOutcome(success=None, accepted=False, retryable=True,
                    failure_category="execution_uncertain", metadata={"execution_uncertain": True})
            else:
                native_ended = bool(getattr(getattr(episode, "state", None), "ended", False))
                reason = (
                    "agent_error" if error
                    else getattr(agent_result, "stop_reason", None)
                    or ("native_end" if native_ended else ("session_finished" if agent_result is None else "agent_stopped_early"))
                )
                outcome = episode.finalize(reason=reason)
                metadata = dict(outcome)
                if episode.storage_errors:
                    metadata["storage_errors"] = dict(episode.storage_errors)
                self.result = EpisodeOutcome(success=episode.task_success, accepted=True,
                    failure_category=None if episode.task_success else reason, metadata=metadata)
        return self.result

    def close(self):
        if not self.closed:
            self.closed = True
            for resource in reversed(self._resources):
                try:
                    resource.close()
                except Exception:
                    logger.exception("Could not close prepared session resource")
            if self.episode is not None:
                self.episode.close()
