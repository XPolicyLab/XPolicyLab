"""Validate X5 cuRobo IK targets before dispatch."""
from pathlib import Path
import subprocess

NATIVE_COMMIT = "87c83151bcd040c9d22dfeb81873321b60e4f477"
# This per-call target-span guard is not a hardware limit or collision-free guarantee.
MAX_IK_JOINT_DELTA_RAD = 1.0


def plan_eef_step(state, action, *, solve, ik_joint_delta_guard=False, joint_holds=None):
    """Validate native IK targets, optionally rejecting large joint deltas before physics."""
    import numpy as np

    commands, diagnostics = {}, {}
    joint_holds = joint_holds or {}
    for arm, reading in state.arms.items():
        if arm in joint_holds:
            commands[arm] = joint_holds[arm]
            diagnostics[arm] = {"held_joints": True}
            continue
        current = np.asarray(reading.joints, dtype=float)
        result = solve(arm, action[f"{arm}_ee_pose"], current)
        diagnostics[arm] = {"ik_status": result["status"], "current_joints": current.tolist(),
                            "ik_joint_delta_guard": ik_joint_delta_guard}
        if "recovery" in result:
            diagnostics[arm]["recovery"] = result["recovery"]
        if result["status"] != "Success":
            return {"accepted": False, "reason": result.get("reason", "ik_failed"), "arm": arm, "arms": diagnostics}
        target = np.asarray(result["joint_value"], dtype=float)
        if target.shape != current.shape or not np.isfinite(target).all():
            return {"accepted": False, "reason": "invalid_joint_target", "arm": arm, "arms": diagnostics}
        # Native interpolation uses raw joint angles; wrapping or clipping must not hide commanded spans.
        delta = target - current
        diagnostics[arm].update(
            target_joints=target.tolist(), joint_delta_rad=delta.tolist(),
            max_joint_delta_rad=float(np.max(np.abs(delta))),
            joint_delta_limit_rad=MAX_IK_JOINT_DELTA_RAD,
        )
        exceeded = np.flatnonzero(np.abs(delta) > MAX_IK_JOINT_DELTA_RAD)
        diagnostics[arm]["exceeded_joint_indices"] = exceeded.tolist()
        if ik_joint_delta_guard and exceeded.size:
            return {"accepted": False, "reason": "joint_jump_rejected", "arm": arm, "arms": diagnostics}
        commands[arm] = {"joints": target.tolist(), "gripper": float(action[f"{arm}_ee_joint_state"][0])}
    # Preserve native dual-arm solve order; execute only if both succeed, never reuse stale targets.
    return {"accepted": True, "commands": commands, "arms": diagnostics}


def resolve_native_root(root):
    """Accept only the pinned, unmodified official checkout and its submodules."""
    if root is None:
        raise ValueError("--native-root must point to the official RoboDojo checkout")
    root = Path(root).expanduser().resolve()
    command = ["git", "-c", f"safe.directory={root}", "--no-optional-locks", "-C", str(root)]

    def git(*args, strip=True):
        result = subprocess.run([*command, *args], capture_output=True, text=True)
        if result.returncode:
            raise ValueError(f"Cannot verify official RoboDojo checkout: {' '.join(args)}")
        return result.stdout.strip() if strip else result.stdout

    if Path(git("rev-parse", "--show-toplevel")).resolve() != root:
        raise ValueError("--native-root must be the RoboDojo Git checkout root")
    if git("rev-parse", "HEAD") != NATIVE_COMMIT:
        raise ValueError(f"Official RoboDojo requires commit {NATIVE_COMMIT}")
    git("diff", "--quiet", "HEAD", "--ignore-submodules=none")
    if git("ls-files", "--others", "--exclude-standard", "--", "*.py"):
        raise ValueError("Official RoboDojo contains untracked Python sources")
    modules = git("submodule", "status", "--recursive", strip=False)
    if any(line and line[0] != " " for line in modules.splitlines()):
        raise ValueError("Initialize the pinned RoboDojo submodules with git submodule update --init --recursive")
    if not (root / "env_cfg/arx_x5.yml").is_file():
        raise ValueError("RoboDojo env_cfg/arx_x5.yml is missing")
    return root
