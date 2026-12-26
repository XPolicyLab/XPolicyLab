"""X5 IK candidate selection, per-arm guard and gripper closing compensation."""

from copy import deepcopy
from dataclasses import dataclass
import math

import numpy as np

from .control import native_action

ARM_NAMES = tuple(f"joint{i}" for i in range(1, 7))
ELBOW = "joint3"
ELBOW_MAX_DEG = 168.0


def choose_joint_solution(current, joint_names, candidate_rows, successful, *, max_delta=0.5):
    """Never clip a target: select one whole admissible candidate or return None.

    Apply only a positive upper bound to raw joint3 on both arms.
    No extra absolute joint2 limit; retain the original per-joint delta check.
    Compare the inclusive upper bound in the solver's floating-point dtype.
    """
    names = tuple(joint_names)
    if len(set(names)) != len(names) or not all(n in names for n in ARM_NAMES):
        raise ValueError(f"Cannot resolve all X5 active joints in {names!r}")
    idx = [names.index(n) for n in ARM_NAMES]
    current = np.asarray(current, dtype=float)
    raw_rows = np.asarray(candidate_rows)
    angle_dtype = raw_rows.dtype if np.issubdtype(raw_rows.dtype, np.floating) else float
    q3_max = np.asarray(math.radians(ELBOW_MAX_DEG), dtype=angle_dtype)
    rows = np.asarray(raw_rows, dtype=float)
    good = np.asarray(successful, dtype=bool).reshape(-1)
    if current.shape != (6,) or not np.isfinite(current).all():
        raise ValueError("Expected six finite measured X5 joints")
    if rows.ndim < 2 or rows.shape[-1] != len(names):
        raise ValueError("IK rows do not match named DOFs")
    rows = rows.reshape(-1, len(names))[:, idx]
    if len(rows) != len(good):
        raise ValueError("IK success mask does not match candidates")
    finite = np.isfinite(rows).all(axis=1)
    elbow = rows[:, ARM_NAMES.index(ELBOW)]
    in_window = elbow <= q3_max
    delta = np.abs(rows - current)
    near = (delta <= max_delta).all(axis=1)
    allowed = np.flatnonzero(good & finite & in_window & near)
    if not len(allowed):
        return None
    cost = np.sum(delta[allowed] ** 2, axis=1)
    return rows[allowed[int(np.argmin(cost))]].copy()


def solve_forward_x5_ik(robot_manager, robot, current, target_pose, *, max_delta=0.5, interpolation_count):
    """Use exactly the SDK world->tool target transform and original IK solver."""
    from utils.transformer import calculate_target_pose

    planner = robot_manager.ik_solver[robot.robot_name]
    if tuple(planner.active_joints_name) != ARM_NAMES:
        raise ValueError("X5 branch constraint requires the pinned joint1..joint6 order")
    world_target = calculate_target_pose(
        deepcopy(robot.entity_origin_pose), planner.robot_origin_pose, deepcopy(target_pose)
    )
    target_p, target_q = planner._trans_from_world_to_base(
        np.asarray(planner.robot_origin_pose, dtype=np.float32), np.asarray(world_target, dtype=np.float32)
    )
    target_p = target_p + np.asarray(planner.frame_bias, dtype=target_p.dtype)
    solver = planner.ik_solver
    goal = planner._build_goal_pose(target_p, target_q)
    start = planner._build_joint_state(current)
    result = solver.solve_pose(goal_tool_poses=goal, current_state=start, return_seeds=32)
    if result.success is None or result.js_solution is None:
        return {"status": "Fail", "joint_names": list(ARM_NAMES), "branch_reason": "no_solver_candidates"}
    state = result.js_solution
    if not state.joint_names:
        raise ValueError("X5 branch selection requires named IK candidate joints")
    selected = choose_joint_solution(
        current,
        state.joint_names,
        state.position.detach().cpu().numpy(),
        result.success.detach().cpu().numpy(),
        max_delta=max_delta,
    )
    if selected is None:
        raw = state.position.detach().cpu().numpy()
        rows = raw.reshape(-1, len(state.joint_names))[:, [state.joint_names.index(n) for n in ARM_NAMES]]
        good = result.success.detach().cpu().numpy()
        if good.any():
            from pathlib import Path
            import json, os

            directory = os.environ.get("ROBODOJO_IK_WRAP_LOG_DIR")
            audit = None
            if directory:
                directory = Path(directory)
                directory.mkdir(parents=True, exist_ok=True)
                audit = directory / (os.environ["ROBODOJO_RUN_ID"] + ".jsonl")
            if tuple(solver.joint_names) != ARM_NAMES:
                raise ValueError("Unexpected X5 solver joint order during wrap validation")
            limits = solver.kinematics.get_joint_limits().position.detach().cpu().numpy()
            options = equivalent_candidates(
                current,
                rows,
                good,
                limits,
                float(np.asarray(math.radians(ELBOW_MAX_DEG), dtype=raw.dtype)),
                max_delta,
            )
            seen = set()
            for idx, q, turns in options:
                q = q.astype(raw.dtype).astype(np.float64)
                if (
                    abs(q - np.asarray(current)).max() > max_delta
                    or q[2] > float(np.asarray(math.radians(ELBOW_MAX_DEG), dtype=raw.dtype))
                    or np.any(q < limits[0])
                    or np.any(q > limits[1])
                ):
                    continue
                key = tuple(q)
                if key in seen:
                    continue
                seen.add(key)
                accepted = check_trajectory(
                    solver, goal, start, np.asarray(current, dtype=np.float64), q, interpolation_count
                )
                if audit:
                    with audit.open("a") as f:
                        f.write(
                            json.dumps(
                                dict(
                                    arm=robot.arm_name,
                                    row=idx,
                                    turns=turns.tolist(),
                                    current_deg=np.degrees(current).tolist(),
                                    target_deg=np.degrees(q).tolist(),
                                    accepted=accepted,
                                ),
                                allow_nan=False,
                            )
                            + "\n"
                        )
                if accepted:
                    return {
                        "status": "Success",
                        "joint_names": list(ARM_NAMES),
                        "joint_value": q,
                        "branch_reason": "wrap_168_native_revalidated",
                    }
        return {
            "status": "Fail",
            "joint_names": list(ARM_NAMES),
            "branch_reason": "no_elbow_cap_candidate_within_guard",
        }
    return {"status": "Success", "joint_names": list(ARM_NAMES), "joint_value": selected}


def equivalent_candidates(current, rows, successful, limits, cap, delta):
    current = np.asarray(current, dtype=np.float64)
    rows = np.asarray(rows, dtype=np.float64)
    limits = np.asarray(limits, dtype=np.float64)
    if limits.shape != (2, 6) or not np.isfinite(limits).all() or not (limits[0] <= limits[1]).all():
        raise ValueError("Invalid X5 active-joint limits")
    # With 0.5 rad < pi, at most one wrap per joint can satisfy continuity.
    if not 0 < delta < math.pi:
        raise ValueError("Wrap requires a single-valued continuity window")
    out = []
    for idx in np.flatnonzero(np.asarray(successful, dtype=bool).reshape(-1) & np.isfinite(rows).all(axis=1)):
        row = rows[idx]
        turns = np.rint((current - row) / math.tau)
        candidate = row + turns * math.tau
        if not turns.any() or candidate[2] > cap:
            continue
        if (
            np.any(candidate < limits[0])
            or np.any(candidate > limits[1])
            or np.any(abs(candidate - current) > delta)
        ):
            continue
        out.append((int(idx), candidate, turns.astype(int)))
    return sorted(out, key=lambda x: float(np.sum((x[1] - current) ** 2)))


def check_trajectory(solver, goal, state, current, target, interpolation_count):
    """Reevaluate exact points with native constraint metrics, without reoptimizing."""
    import torch

    count = max(0, int(math.floor(interpolation_count * 0.8)))
    alpha = np.arange(1, count + 2, dtype=np.float64) / (count + 1)
    path = current[None, :] + alpha[:, None] * (target - current)[None, :]
    seeds_n = int(solver.config.num_seeds)
    if not 1 <= len(path) <= seeds_n:
        return False
    # Supply all seeds; prevents the checker from consuming random seeds.
    # The IK solver sorts them. Every row must be constraint-feasible, and one
    # exact endpoint row must also pass the native pose-tolerance/success mask.
    packed = np.concatenate([path, np.repeat(path[-1:], seeds_n - len(path), axis=0)])
    seeds = torch.as_tensor(packed, device=state.position.device, dtype=state.position.dtype).unsqueeze(0)
    checked = solver.solve_pose(
        goal_tool_poses=goal,
        current_state=state,
        seed_config=seeds,
        return_seeds=seeds_n,
        run_optimizer=False,
    )
    if checked.solution is None or checked.feasible is None or checked.success is None:
        return False
    ordered = checked.solution.detach().cpu().numpy().reshape(-1, 6)
    sent = seeds.detach().cpu().numpy().reshape(-1, 6)
    native_ok = checked.feasible.detach().cpu().numpy().reshape(-1)
    success = checked.success.detach().cpu().numpy().reshape(-1)
    if len(ordered) != seeds_n or len(native_ok) != seeds_n or len(success) != seeds_n:
        return False
    if not native_ok.all() or sorted(map(tuple, ordered)) != sorted(map(tuple, sent)):
        return False
    # A check of what will be sent, not merely the original wrapped angle.
    is_endpoint = np.all(ordered == sent[-1], axis=1)
    return bool(is_endpoint.any() and success[is_endpoint].all())


class IKGuard:
    """Reject an entire arm target, rather than clipping individual joints."""

    def __init__(self, max_joint_delta_rad=0.5):
        self.max_joint_delta_rad = float(max_joint_delta_rad)
        if not math.isfinite(self.max_joint_delta_rad) or self.max_joint_delta_rad <= 0:
            raise ValueError("ik_max_joint_delta_rad must be finite and strictly positive")

        self._grip = ClosingOffset(0.05)
        self._down_states = {}

    def correct_command(self, env_idx, episode, step, action):
        """Apply grip compensation and a closed-arm Z bias of up to 2 mm."""
        raw = np.asarray([
            value for arm in ("left", "right") for key in ("ee_pose", "ee_joint_state")
            for value in action[f"{arm}_{key}"]
        ], dtype=np.float32)
        previous = self._down_states.get(env_idx)
        hands = previous[2] if previous and previous[:2] == (episode, step - 1) else (_DownState(), _DownState())
        self._down_states[env_idx] = episode, step, hands
        out = self._grip.apply(env_idx, episode, raw).copy()
        for base, hand in zip((0, 8), hands):
            opening, z = float(raw[base + 7]), float(raw[base + 2])
            if not math.isfinite(z) or not 0 <= opening <= 1:
                raise ValueError("Expected finite native Z and raw opening in [0,1]")
            if opening >= 0.08 - 1e-8:
                hand.closed = False
                hand.count = 0
            elif not hand.closed:
                hand.count = hand.count + 1 if opening <= 0.01 + 1e-8 else 0
                hand.closed = hand.count >= 3
            hand.depth_mm = min(2., hand.depth_mm + 0.5) if hand.closed else max(0., hand.depth_mm - 0.5)
            if hand.depth_mm:
                depth = hand.depth_mm / 1000
                biased = out.dtype.type(z - depth)
                if z - float(biased) > depth:
                    biased = np.nextafter(biased, out.dtype.type(z))
                out[base + 2] = biased
        return native_action(out)

    def filter_result(self, current_position, ik_result):
        """Return (safe position, rejection reason); None means accepted.

        Differences are intentionally not wrapped modulo 2*pi: the downstream
        controller interpolates raw joint coordinates and would execute a full
        turn even when the endpoints describe the same orientation.
        """
        current = np.asarray(current_position, dtype=np.float64)
        if current.ndim != 1 or current.size == 0 or not np.isfinite(current).all():
            raise ValueError("Cannot hold arm: measured joint positions are invalid")

        if not isinstance(ik_result, dict) or ik_result.get("status") != "Success":
            return current.copy(), "IK solver did not return Success"
        try:
            target = np.asarray(ik_result.get("joint_value"), dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return current.copy(), "IK joint values are not numeric"
        if target.shape != current.shape:
            return current.copy(), f"IK joint shape {target.shape} != measured shape {current.shape}"
        if not np.isfinite(target).all():
            return current.copy(), "IK joint values contain NaN or Inf"

        # Subtraction can overflow for finite but corrupt extreme values.
        with np.errstate(over="ignore", invalid="ignore"):
            delta = np.abs(target - current)
        joint_idx = int(np.argmax(delta))
        if delta[joint_idx] > self.max_joint_delta_rad:
            return current.copy(), (
                f"joint[{joint_idx}] delta={delta[joint_idx]:.6g} rad "
                f"> {self.max_joint_delta_rad:.6g} rad "
                f"(current={current[joint_idx]:.6g}, target={target[joint_idx]:.6g})"
            )
        return target, None


@dataclass
class _Hand:
    high: float
    low: float
    closed: bool = False


class ClosingOffset:
    def __init__(self, max_offset=0.05):
        if not 0 <= max_offset <= 1:
            raise ValueError("Gripper offset must be an opening fraction in [0,1]")
        self.max_offset = max_offset
        self._states = {}

    def reset(self):
        self._states.clear()

    def apply(self, env_idx, episode_id, commands):
        if not self.max_offset:
            return commands
        if len(commands) != 16:
            raise ValueError("Gripper compensation requires a native EE16 command")
        columns = (7, 15)
        raw = [float(commands[col]) for col in columns]
        if not all(0 <= g <= 1 for g in raw):
            raise ValueError("Expected finite decoded opening fractions in [0,1]")
        entry = self._states.get(env_idx)
        if entry is None or entry[0] != episode_id:
            self._states[env_idx] = episode_id, [_Hand(g, g) for g in raw]
            return commands
        output = commands.copy()
        for col, opening, hand in zip(columns, raw, entry[1]):
            if opening - hand.low > 0.03 + 1e-8:
                hand.high = hand.low = opening
                hand.closed = False
            else:
                if not hand.closed:
                    hand.high = max(hand.high, opening)
                hand.low = min(hand.low, opening)
                if hand.high - hand.low > 0.03 + 1e-8:
                    hand.closed = True
            if hand.closed:
                output[col] = max(0.0, opening - self.max_offset)
        return output


@dataclass
class _DownState:
    count: int = 0
    closed: bool = False
    depth_mm: float = 0.0
