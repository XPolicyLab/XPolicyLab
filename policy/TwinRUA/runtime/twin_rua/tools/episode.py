"""Review or submit a completion claim through the shared episode lifecycle."""
import math
import os
from contextlib import nullcontext

from twin_rua.execution.scheduler import ToolExecutionPolicy
from twin_rua.services.environment.contracts import RequestRejected
from twin_rua.services.twin.features import enabled
from twin_rua.tools.gripper.pose import quaternion_distance
from twin_rua.tools.scene.perception import snapshot_images
from twin_rua.tools.toolkit import ToolOutput, ToolProvider, ToolSpec, bind_tools, schema

NAMES = ("finish",)
FINISH_REASONS = {"success": "completion_claimed", "failure": "task_failed", "give_up": "task_abandoned"}
SUCCESS_ONLY = ("success",)


def tool_policies():
    return {"finish": ToolExecutionPolicy(concurrency="exclusive", mutates_world=True, ends_episode=True)}


def finish_statuses(metadata) -> tuple[str, ...]:
    declared = tuple(metadata.get("finish_statuses", SUCCESS_ONLY))
    if not declared or len(set(declared)) != len(declared) or not set(declared) <= FINISH_REASONS.keys():
        raise ValueError(f"finish_statuses must be distinct values from {sorted(FINISH_REASONS)}")
    return declared


def _block_live_finish(statuses):
    return statuses == SUCCESS_ONLY and enabled("RD_BLOCK_LIVE_FINISH", "1")


def tool_specs(statuses=SUCCESS_ONLY):
    policy = ("success is blocked. Review fresh images from all cameras and continue until ended=true."
              if _block_live_finish(statuses) else "review fresh images from all cameras before repeating success to submit. "
              "Motion or compaction resets confirmation.")
    meanings = {"success": "After motion with cameras and ended=false, " + policy,
                "failure": "Use failure when the task cannot be completed.", "give_up": "Use give_up to stop trying."}
    description = " ".join(meanings[s] for s in statuses) + " Summarize the evidence. Ended episodes return their status only."
    fields = {"status": {"type": "string", "enum": list(statuses)}, "summary": {"type": "string", "minLength": 1}}
    return [ToolSpec("finish", description, schema(fields, ("status", "summary")))]


def _arm_return_status(ep):
    models = ep.description.environment.metadata.get("gripper_opening_models", {})
    result = {}
    for name, arm in ep.state.arms.items():
        start, now = ep.initial_arms[name].control_pose, arm.control_pose
        result[name] = dict(pos_delta_m=round(math.dist(start.position, now.position), 4),
                            rot_delta_deg=round(math.degrees(quaternion_distance(start.quaternion, now.quaternion)), 2),
                            opening_m=arm.metadata.get("gripper_opening_m"),
                            max_opening_m=models.get(name, {}).get("max_opening_m"))
    return result


def _twin_status(ep, snapshot):
    with getattr(ep.twin, "cv", nullcontext()):
        if ep.twin is not None and (getattr(ep.twin, 'snapshot_id', None) != snapshot['snapshot_id'] or
                getattr(ep.twin, 'state_version', None) != snapshot['state_version']):
            return dict(lost_or_unresolved_count=None, held_by={}, twin_scope='pending',
                        recent_warnings='No Twin publication for this exposure. Verify possession in fresh RGB.')
        rows = {uid: r for uid, r in getattr(ep.twin, "rows", {}).items() if not r.get("merged_into")}
        lost = sum(r.get("tracking") in ("lost", "unresolved") or r.get("identity_state") == "unresolved"
                   for r in rows.values())
        held = {uid: r["held_by"] for uid, r in rows.items() if r.get("held_by") and not r.get("attachment", {}).get("contact_conflict")}
    return dict(lost_or_unresolved_count=lost, held_by=held,
                recent_warnings="".join(dict.fromkeys(getattr(ep, "_effect_warnings", ()))).strip())


def _finite_pose_values(values, size):
    return (isinstance(values, (tuple, list)) and len(values) == size
            and all(isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v) for v in values))


def _quat_angle_deg(q1, q2):
    if not _finite_pose_values(q1, 4) or not _finite_pose_values(q2, 4):
        return None
    n1, n2 = math.hypot(*q1), math.hypot(*q2)
    if n1 <= 0 or n2 <= 0:
        return None
    dot = abs(sum((a / n1) * (b / n2) for a, b in zip(q1, q2)))
    return round(math.degrees(2.0 * math.acos(min(1.0, max(0.0, dot)))), 2)


def _snapshot_twin_rows(ep, snapshot_id):
    twin = getattr(ep, "twin", None)
    if twin is None:
        return {}
    from twin_rua.services.twin.attachment import has_slip_evidence

    out = {}
    with getattr(twin, "cv", nullcontext()):
        rows = getattr(twin, "rows", {}) or {}
        for uid, row in rows.items():
            if not isinstance(row, dict) or row.get("merged_into"):
                continue
            xyz = row.get("xyz_m")
            q = row.get("quaternion_wxyz")
            position = [round(float(v), 5) for v in xyz] if _finite_pose_values(xyz, 3) else None
            rotation = [round(float(v), 6) for v in q] if _finite_pose_values(q, 4) and any(q) else None
            out[uid] = {
                "label": row.get("label"),
                "tracking": row.get("tracking"),
                "quality": row.get("quality"),
                "pose_valid": bool(row.get("pose_valid", True) and position and rotation),
                "thickness_uncertain": bool(row.get("thickness_uncertain", False)),
                "held_by": row.get("held_by"),
                "xyz_m": position,
                "quaternion_wxyz": rotation,
                "visible_cameras": list(row.get("visible_cameras") or ()),
                "slip_evidence": has_slip_evidence(row.get("attachment") or {}),
                "measurement_snapshot": row.get("measurement_snapshot"),
                "measured_at_current_snapshot": row.get("measurement_snapshot") == snapshot_id,
            }
    return out


def _step_count(value) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _executed_motion(event) -> bool:
    before = _step_count(event.get("step_before"))
    after = _step_count(event.get("step_after"))
    if before is not None and after is not None:
        return after > before
    return (_step_count(event.get("executed_native_steps")) or 0) > 0


def _build_finish_review_ledger(ep, snapshot, summary, arm_status):
    sid = snapshot["snapshot_id"]
    rows = _snapshot_twin_rows(ep, sid)
    native_steps = _step_count((snapshot.get("state") or {}).get(
        "native_steps", getattr(getattr(ep, "state", None), "native_steps", None)))
    held_uids = sorted(u for u, r in rows.items() if r.get("held_by"))
    lost_or_occluded = sorted(
        u for u, r in rows.items()
        if r.get("tracking") in ("lost", "occluded", "uncertain") or not r.get("pose_valid", True)
    )
    weak_or_single_view = sorted(
        u for u, r in rows.items()
        if len(r["visible_cameras"]) == 1 or r.get("quality") in ("coarse", "weak") or r.get("thickness_uncertain")
    )
    arms_away = sorted(
        name for name, st in arm_status.items()
        if (st.get("pos_delta_m") or 0.0) > 0.02 or (st.get("rot_delta_deg") or 0.0) > 5.0
    )
    grippers_not_open = sorted(
        name for name, st in arm_status.items()
        if st.get("max_opening_m") and st.get("opening_m") is not None
        and st["opening_m"] < 0.85 * st["max_opening_m"]
    )
    weakest_evidence = {
        "held_uids": held_uids,
        "lost_or_occluded_uids": lost_or_occluded,
        "single_view_or_uncertain_depth_uids": weak_or_single_view,
        "arms_away_from_initial": arms_away,
        "grippers_not_fully_open": grippers_not_open,
    }
    attempts = getattr(ep, "_finish_attempts", None)
    if attempts is None:
        attempts = []
        ep._finish_attempts = attempts
    events_log = getattr(ep, "_tool_events", ())
    last_seq = events_log[-1]["seq"] if events_log else 0
    ledger = {
        "attempt": len(attempts) + 1,
        "claimed_summary": summary.strip()[:1000],
        "claim_vs_evidence_note": (
            "claimed_summary is unverified agent text; verify physical completion in fresh RGB/stereo "
            "before disturbing already-placed objects."
        ),
        "weakest_evidence": weakest_evidence,
        "non_destructive_check_first": (
            "Prefer non-contact inspection (twin_query crops/overlays or 2-view triangulate) on uncertain "
            "predicates—such as contained material state, axial engagement depth, or multi-step action history—"
            "before disturbing held or already-placed objects."
        ),
    }
    if attempts:
        prev = attempts[-1]
        previous_steps = _step_count(prev["native_steps"])
        elapsed = native_steps - previous_steps if native_steps is not None and previous_steps is not None else None
        since_events = [e for e in events_log if e.get("seq", 0) > prev["event_seq"] and e.get("tool") != "finish"]
        physical_actions = {
            k: sum(1 for e in since_events if e.get("tool") == k and _executed_motion(e))
            for k in ("move", "grasp", "release", "hold", "press")
        }
        observations = sum(
            1 for e in since_events if e.get("tool") in ("capture_scene", "locate", "twin_query", "view_env_state")
        )
        no_manipulation = (
            physical_actions["move"] + physical_actions["grasp"]
            + physical_actions["release"] + physical_actions["press"]
        ) == 0
        disturbed = []
        for uid, cur in sorted(rows.items()):
            old = prev["rows"].get(uid)
            if not old:
                continue
            reasons = []
            stationary_coarse_jitter = (
                no_manipulation and elapsed is not None and 0 <= elapsed <= 5
                and len(cur["visible_cameras"]) == 1
                and cur["visible_cameras"] == old["visible_cameras"]
                and all(r["quality"] == "coarse" and r["pose_valid"] and not r["held_by"]
                        and not r["slip_evidence"] and r["tracking"] in ("fitted", "tracked", "refitted")
                        for r in (old, cur))
            )
            if cur.get("xyz_m") and old.get("xyz_m"):
                d_xyz = math.dist(cur["xyz_m"], old["xyz_m"])
                if d_xyz > (0.030 if stationary_coarse_jitter else 0.005):
                    reasons.append(f"xyz_delta_m={round(d_xyz, 4)}")
            d_rot = _quat_angle_deg(cur.get("quaternion_wxyz"), old.get("quaternion_wxyz"))
            if d_rot is not None and d_rot > (30.0 if stationary_coarse_jitter else 4.0):
                reasons.append(f"rot_delta_deg={d_rot}")
            if cur.get("held_by") != old.get("held_by"):
                reasons.append(f"held_by:{old.get('held_by')}->{cur.get('held_by')}")
            if old["pose_valid"] and not cur["pose_valid"]:
                reasons.append("pose_invalid")
            if (old.get("tracking") in ("fitted", "tracked", "refitted")
                    and cur.get("tracking") in ("lost", "occluded", "uncertain")):
                reasons.append(f"tracking:{old.get('tracking')}->{cur.get('tracking')}")
            if reasons:
                disturbed.append({"uid": uid, "label": cur.get("label"), "changes": reasons})
        prev_weak = set(prev["weak_uids"])
        cur_weak = set(lost_or_occluded) | set(weak_or_single_view)
        unchanged_weak = sorted(
            u for u in (prev_weak & cur_weak)
            if rows[u].get("measurement_snapshot") == prev["rows"].get(u, {}).get("measurement_snapshot")
        )
        ledger["since_previous_attempt"] = {
            "previous_attempt": prev["attempt"],
            "previous_state_version": prev["state_version"],
            "native_steps_elapsed": elapsed,
            "physical_actions": physical_actions,
            "observations_or_queries": observations,
            "no_physical_manipulation_since_last_attempt": no_manipulation,
            "potentially_disturbed_objects": disturbed,
            "unchanged_weak_uids": unchanged_weak,
        }
    attempts.append({
        "attempt": ledger["attempt"],
        "state_version": snapshot["state_version"],
        "snapshot_id": sid,
        "native_steps": native_steps,
        "event_seq": last_seq,
        "rows": rows,
        "weak_uids": sorted(set(lost_or_occluded) | set(weak_or_single_view)),
    })
    return ledger


class EpisodeTools(ToolProvider):
    provider_id = "episode"

    def __init__(self, episode):
        self.episode = episode
        self.statuses = finish_statuses(episode.description.environment.metadata)

    def get_tools(self):
        return bind_tools(tool_specs(self.statuses), provider_id=self.provider_id,
                          handlers={"finish": self.finish}, invoke=self.episode.invoke)

    def finish(self, status, summary):
        if status not in self.statuses or not summary.strip():
            raise RequestRejected("finish requires success and the observed completion evidence" if self.statuses == SUCCESS_ONLY
                                  else "finish requires a declared status and the observed evidence")
        ep = self.episode
        state = getattr(ep, "state", None)
        if getattr(state, "ended", False) is True or getattr(ep, "finished", False) is True:
            return self._already_ended()
        if (status == "success" and (_step_count(getattr(state, "native_steps", None)) or 0) > 0
                and getattr(ep.description.environment, "cameras", None)):
            blocked = _block_live_finish(self.statuses)
            prior_confirmed = (ep._finish_review == (state.state_version, ep._compact_epoch))
            critic = getattr(ep, "visual_critic", None)
            from twin_rua.services.visual_critic import visual_critic_enabled
            critic_active = critic is not None and visual_critic_enabled()
            if blocked or not prior_confirmed or critic_active:
                review_out = self._review_success(
                    ep._compact_epoch, blocked, summary=summary,
                    prior_confirmed=prior_confirmed,
                )
                extra_out = review_out.extra if isinstance(review_out.extra, dict) else {}
                if extra_out.get("already_ended") or getattr(ep.state, "ended", False) is True:
                    return review_out
                if (not blocked and prior_confirmed and critic_active
                        and extra_out.get("state_version") == state.state_version
                        and ep._finish_review == (state.state_version, ep._compact_epoch)):
                    vc = extra_out.get("visual_critic") or {}
                    vc_verdict = (vc.get("result") or {}).get("verdict") if vc.get("available") else None
                    # Finalize on repeat confirmation only if fresh review kept confirmation valid
                    # (no twin_scope / epoch invalidation) AND fresh critic accepts or fails open.
                    if not vc.get("available") or vc_verdict == "accept":
                        ep.finalize(reason=FINISH_REASONS[status], status=status, summary=summary)
                        return ToolOutput(extra={"submitted": True, "visual_critic": vc})
                return review_out
        ep.finalize(reason=FINISH_REASONS[status], status=status, summary=summary)
        return ToolOutput(extra={"submitted": True})

    def _already_ended(self):
        return ToolOutput(extra={"submitted": False, "already_ended": True,
            "state_version": self.episode.state.state_version, "message": "The native episode already ended."})

    def _initial_critic_images(self, ep):
        init_snap = getattr(ep, "initial_snapshot", None)
        if not isinstance(init_snap, dict):
            return None
        try:
            init_imgs = snapshot_images(ep.env, init_snap, mirror=ep.artifact_mirror)
            return {im.name: (im.data, im.mime_type) for im in init_imgs if getattr(im, "data", None)}
        except Exception:
            return None

    def _review_success(self, epoch, blocked, *, summary="", prior_confirmed=False):
        ep = self.episode
        snapshot = ep.observation(fresh=True)
        if ep.state.ended:
            return self._already_ended()
        images = snapshot_images(ep.env, snapshot, mirror=ep.artifact_mirror)
        version = snapshot["state_version"]
        arm_status = _arm_return_status(ep)
        twin_status = _twin_status(ep, snapshot)
        ledger = _build_finish_review_ledger(ep, snapshot, summary, arm_status)
        extra = dict(submitted=False, ended=False, state_version=version, snapshot_id=snapshot["snapshot_id"],
                     image_cameras=[im.name for im in images], task_instruction=ep.instruction,
                     arm_return_status=arm_status, twin_status=twin_status, finish_review_ledger=ledger)
        # Fresh independent zero-history completion critic: receives ONLY raw multi-view photos +
        # pure-RGB initial-vs-live magnified diff crops + official task instruction (no Twin state/overlays).
        critic = getattr(ep, "visual_critic", None)
        from twin_rua.services.visual_critic import visual_critic_enabled
        critic_prefix = ""
        prev_delta = ledger.get("since_previous_attempt") or {}
        if blocked and prev_delta.get("no_physical_manipulation_since_last_attempt"):
            critic_prefix = (
                "No move/grasp/release occurred since the last blocked finish. Skipped redundant visual review. "
                "Take corrective physical action before calling finish again. Repeating hold will not resolve this. "
            )
        elif critic is not None and visual_critic_enabled():
            live_tuples = [(im.name, im.data, im.mime_type) for im in images if getattr(im, "data", None)]
            init_map = self._initial_critic_images(ep)
            live_cal = snapshot.get("cameras") if isinstance(snapshot, dict) and isinstance(snapshot.get("cameras"), dict) else None
            init_snap = getattr(ep, "initial_snapshot", None)
            init_cal = init_snap.get("cameras") if isinstance(init_snap, dict) and isinstance(init_snap.get("cameras"), dict) else None
            vc_res = critic.completion(
                instruction=ep.instruction,
                live_images=live_tuples,
                initial_images=init_map,
                live_calibration=live_cal,
                initial_calibration=init_cal,
            )
            extra["visual_critic"] = vc_res.to_payload()
            if vc_res.available and isinstance(vc_res.result, dict):
                verdict = vc_res.result.get("verdict")
                if blocked and verdict == "accept":
                    critic_prefix = (
                        "Authoritative override — ended=false supersedes the visual critic's accept verdict. "
                        "Monocular RGB cannot certify tight lift height, seating depth or hidden contacts. "
                        "Increase the physical margin before calling finish again. Lift higher, relax wrist pitch "
                        "if IK caps Z, re-grasp deeper or re-seat as appropriate. Do not repeat finish or hold. "
                    )
                elif verdict in ("reject", "uncertain"):
                    ev = vc_res.result.get("visual_evidence") or ""
                    fp = vc_res.result.get("fix_plan") or ""
                    critic_prefix = (
                        f"[INDEPENDENT VISUAL CRITIC VERDICT={verdict.upper()}] "
                        f"Evidence: {ev} "
                        + (f"Suggested fix: {fp} " if fp else "")
                    )
        if blocked:
            extra.update(early_finish_blocked=True, message=(
                critic_prefix
                + "Submission is blocked while ended=false. Check fresh raw RGB against every physical requirement "
                "in task_instruction. Look for wrong, missing or disturbed objects, placement or orientation errors, "
                "and incomplete or out-of-order contact, engagement or actuation. Check arm_return_status for "
                "initial poses and grippers fully open if required. UID bookkeeping cannot change native completion. "
                "Allow at most one brief settle check and do not repeat hold loops or historical replays. "
                "Use twin_status to identify uncertainty. Test a physical hypothesis, correct discrepancies and continue until ended=true."
            ))
            if ep.twin is not None and os.getenv("RD_TWIN_QUERY_CROPS") == "1":
                extra["message"] += (
                    " For a fixed calibrated camera, use twin_query on this snapshot_id with crops and "
                    "stats.compare_snapshot_id set to the initial or reference snapshot. Verify diff.comparable and check changes "
                    "against a second calibrated view before inferring displacement."
                )
        else:
            extra.update(confirmation_required=True, message=critic_prefix + 'Not submitted (ended=false). Check every requirement in the fresh '
                'images from all cameras, including disturbed, slipped, occluded or lost objects. Only call finish again '
                'if verified. Motion or compaction resets confirmation.')
        extra['message'] += ' If the decisive surface is hidden, seek a clear angle or preserve uncertainty.'
        if blocked and prev_delta.get("potentially_disturbed_objects"):
            extra["message"] += (
                " Re-verify potentially_disturbed_objects in fresh RGB to ensure remediation did not tip or shift previously completed items."
            )
        vc_block_confirm = (
            isinstance(extra.get("visual_critic"), dict)
            and extra["visual_critic"].get("available") is True
            and (extra["visual_critic"].get("result") or {}).get("verdict") != "accept"
        )
        ep._finish_review = (
            (version, epoch)
            if not blocked and not vc_block_confirm and ep._compact_epoch == epoch
            and not extra['twin_status'].get('twin_scope')
            else None
        )
        return ToolOutput(images=images, extra=extra)
