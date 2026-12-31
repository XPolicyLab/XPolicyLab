"""Evaluator-side XPolicyLab entry. RoboDojo owns layout, horizon and scoring."""

from contextlib import suppress
import json
from operator import index
import os
from pathlib import Path
from uuid import UUID


def _control_values(values, suffixes):
    return {
        key: [float(value) for value in values[key]]
        for side in ("left", "right")
        for suffix in suffixes
        if (key := f"{side}_{suffix}") in values
    }


def _write_receipt(path, reply, env, actions):
    # Layout identity is for offline reconciliation with _result.json only.
    # Nothing about the layout or scoring is sent to the policy or Actor.
    session_id = UUID(hex=reply["session_id"]).hex
    path.mkdir(parents=True, exist_ok=True)
    # RoboDojo assigns this index to the next scored episode. A retry after a
    # crash may replace the unscored receipt for that same index.
    ordinal = index(env.success_nums) + index(env.fail_nums)
    temp = path / f"{session_id}.tmp"
    with temp.open("x", encoding="utf-8") as stream:
        json.dump({"session_id": session_id, "layout_id": index(env.env_seeds[0]),
                   "step_limit": index(env.step_lim), "actions": actions},
                  stream, allow_nan=False, separators=(",", ":"))
    temp.replace(path / f"{ordinal:07d}.json")


def _hold_position(obs):
    """Hold measured joints and the current gripper commands without IK."""
    state = obs["state"]
    commands = {**state, **obs.get("action", {})}
    action = {}
    for side in ("left", "right"):
        arm = f"{side}_arm_joint_state"
        gripper = f"{side}_ee_joint_state"
        action[arm] = [float(value) for value in state[arm]]
        action[gripper] = [float(value) for value in commands[gripper]]
    return action


def eval_one_episode(TASK_ENV, model_client):
    audit_dir = os.getenv("DISPROOF_RUA_ROBODOJO_AUDIT")
    if TASK_ENV.num_envs != 1:
        raise ValueError("Disproof RUA RoboDojo runs one environment per policy server")
    actions_taken = []

    def policy_call(**request):
        try:
            return model_client.call(**request)
        except Exception as exc:
            if audit_dir:
                # The native evaluator can move on after an ordinary exception.
                # Stop this local launch on a policy fault without scoring the episode.
                raise SystemExit(f"Disproof RUA policy unavailable: {exc}") from exc
            raise

    policy_call(func_name="reset")
    hold = None
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            # Read-only control metadata. RoboDojo still owns the native horizon.
            budget = {"used": index(TASK_ENV.take_action_cnt[0]), "limit": index(TASK_ENV.step_lim)}
            if hold is None:
                obs = {**obs, "additional_info": {**obs.get("additional_info", {}), "budget": budget}}
                policy_call(func_name="update_obs", obs=obs)
                actions = policy_call(func_name="get_action")
                # Poll the same observation without stepping while the Actor thinks.
                while actions is None:
                    actions = policy_call(func_name="get_action")
                if actions == []:
                    hold = action = _hold_position(obs)
                else:
                    (action,) = actions
            else:
                action = hold
            TASK_ENV.take_action(action)
            if audit_dir and index(TASK_ENV.take_action_cnt[0]) > budget["used"]:
                actions_taken.append({
                    "step": index(TASK_ENV.take_action_cnt[0]), "origin": "hold" if hold is not None else "agent",
                    "action": _control_values(action, ("arm_joint_state", "ee_joint_state", "ee_pose")),
                    "before": _control_values(obs["state"], ("arm_joint_state", "ee_pose")),
                })
    except BaseException:
        with suppress(Exception):
            model_client.call(func_name="trial_end", obs={})
        raise
    else:
        receipt = policy_call(func_name="trial_end", obs={})
        if audit_dir:
            try:
                _write_receipt(Path(audit_dir), receipt, TASK_ENV, actions_taken)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise SystemExit(f"Cannot archive the native RoboDojo episode: {exc}") from exc
