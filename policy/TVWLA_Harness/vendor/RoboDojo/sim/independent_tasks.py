"""Independent 4-dimension Dual ARX X5A manipulation benchmark suite (non-RoboDojo layouts).

Covers all four Agent Track capability dimensions (Generalization, Precision, Long-Horizon, Memory)
under strictly independent scenes/objects/layouts so development & verification never touch any
RoboDojo benchmark layouts (100% compliant with RoboDojo Agent Track Section 3).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from tvwla.robodojo.kinematics_and_cameras import HOME_Q, TABLE_Z

from .dual_x5a_env import DomainRandParams, DualX5AMuJoCoEnv, SimObjectSpec, SimZoneSpec


def _arms_home_and_open(env: DualX5AMuJoCoEnv, joint_tol: float = 0.22, grip_min: float = 0.75) -> bool:
    for side in ("left", "right"):
        if float(np.max(np.abs(env.get_arm_joints(side) - HOME_Q))) > joint_tol:
            return False
        if float(env._prev_gripper_norm[side]) < grip_min:
            return False
    return True


def make_indep_generalization(seed: int = 0, dr: Optional[DomainRandParams] = None) -> DualX5AMuJoCoEnv:
    """Dimension: Generalization — pick randomized red block and place onto blue target pad, then return home."""
    rng = np.random.default_rng(1000 + seed)
    bx = float(rng.uniform(-0.24, -0.10)) if seed % 2 == 0 else float(rng.uniform(0.10, 0.24))
    by = float(rng.uniform(-0.16, -0.02))
    zx = float(rng.uniform(0.08, 0.22)) if bx < 0 else float(rng.uniform(-0.22, -0.08))
    zy = float(rng.uniform(-0.14, 0.00))

    objs = [
        SimObjectSpec(
            name="red_block",
            shape="box",
            size=(0.021, 0.021, 0.021),
            pos=(bx, by, TABLE_Z + 0.023),
            rgba=(0.88, 0.16, 0.16, 1.0),
            mass=0.055,
        ),
        # Distractor green cylinder
        SimObjectSpec(
            name="green_distractor",
            shape="cylinder",
            size=(0.018, 0.024, 0.0),
            pos=(0.0, 0.08, TABLE_Z + 0.026),
            rgba=(0.16, 0.72, 0.24, 1.0),
            mass=0.06,
        ),
    ]
    zones = [
        SimZoneSpec(
            name="blue_pad",
            pos=(zx, zy, TABLE_Z + 0.003),
            size=(0.055, 0.055, 0.003),
            rgba=(0.16, 0.36, 0.88, 1.0),
        )
    ]

    def reward_fn(env: DualX5AMuJoCoEnv) -> Tuple[bool, float]:
        p = env.get_object_pos("red_block")
        dist_xy = float(np.hypot(p[0] - zx, p[1] - zy))
        resting = p[2] <= TABLE_Z + 0.045 and p[2] >= TABLE_Z + 0.012
        on_pad = dist_xy <= 0.055 and resting
        home_ok = _arms_home_and_open(env)
        score = 0.0
        if on_pad:
            score = 80.0 + (20.0 if home_ok else 0.0)
        elif dist_xy < 0.12:
            score = 30.0
        return bool(on_pad and home_ok), score

    return DualX5AMuJoCoEnv(
        objects=objs,
        zones=zones,
        instruction="Pick up the red block and place it onto the blue pad, then open both grippers and return both arms home.",
        detailed_instruction=(
            "## Description\n\n"
            "Pick up the red cube on the table (ignoring the green cylinder) and place it stably onto the flat blue pad. "
            "Confirm the red cube rests cleanly inside the blue pad after releasing. "
            "Fully open both grippers and return both arms to their initial poses.\n\n"
            "## Scoring\n"
            "- Red cube placed on blue pad: 80\n"
            "- Both grippers fully open and both arms returned to initial poses: 100\n"
        ),
        step_lim=500,
        dr=dr,
        reward_fn=reward_fn,
    )


def make_indep_precision(seed: int = 0, dr: Optional[DomainRandParams] = None) -> DualX5AMuJoCoEnv:
    """Dimension: Precision — grasp slender orange cylinder and seat upright inside narrow walled socket, return home."""
    rng = np.random.default_rng(2000 + seed)
    px = float(rng.uniform(0.14, 0.24))
    py = float(rng.uniform(-0.16, -0.05))
    sx = float(rng.uniform(-0.04, 0.05))
    sy = float(rng.uniform(-0.10, 0.00))

    objs = [
        SimObjectSpec(
            name="orange_peg",
            shape="cylinder",
            size=(0.014, 0.036, 0.0),
            pos=(px, py, TABLE_Z + 0.038),
            rgba=(0.95, 0.45, 0.08, 1.0),
            mass=0.05,
        ),
    ]
    zones = [
        SimZoneSpec(
            name="purple_socket",
            pos=(sx, sy, TABLE_Z + 0.003),
            size=(0.036, 0.036, 0.003),
            rgba=(0.55, 0.20, 0.78, 1.0),
            ring_walls=True,
            wall_height=0.026,
            wall_thickness=0.007,
        )
    ]

    def reward_fn(env: DualX5AMuJoCoEnv) -> Tuple[bool, float]:
        p = env.get_object_pos("orange_peg")
        R = env.get_object_rot("orange_peg")
        upright_cos = abs(float(R[2, 2]))
        dist_xy = float(np.hypot(p[0] - sx, p[1] - sy))
        seated = dist_xy <= 0.026 and p[2] <= TABLE_Z + 0.055 and upright_cos >= math.cos(math.radians(22.0))
        home_ok = _arms_home_and_open(env)
        score = 0.0
        if seated:
            score = 80.0 + (20.0 if home_ok else 0.0)
        elif dist_xy <= 0.05:
            score = 35.0
        return bool(seated and home_ok), score

    return DualX5AMuJoCoEnv(
        objects=objs,
        zones=zones,
        instruction="Insert the upright orange peg into the purple walled socket, then open both grippers and return home.",
        detailed_instruction=(
            "## Description\n\n"
            "Grasp the upright orange cylindrical peg and precisely insert it vertically into the center of the small purple walled socket "
            "so that it stands upright and fully seated inside the socket walls without tipping or resting on the rim. "
            "Use close-up visual alignment above the socket before descending. "
            "Release cleanly, fully open both grippers, and return both arms to their initial poses.\n\n"
            "## Scoring\n"
            "- Peg seated upright inside the purple socket: 80\n"
            "- Both grippers open and arms returned home: 100\n"
        ),
        step_lim=550,
        dr=dr,
        reward_fn=reward_fn,
    )


def make_indep_long_horizon(seed: int = 0, dr: Optional[DomainRandParams] = None) -> DualX5AMuJoCoEnv:
    """Dimension: Long-Horizon — bimanually place 2 blocks (left yellow + right red) into central tray, return home."""
    rng = np.random.default_rng(3000 + seed)
    lx, ly = float(rng.uniform(-0.26, -0.17)), float(rng.uniform(-0.15, -0.05))
    rx, ry = float(rng.uniform(0.17, 0.26)), float(rng.uniform(-0.15, -0.05))
    tx, ty = 0.0, -0.06

    objs = [
        SimObjectSpec(
            name="yellow_block",
            shape="box",
            size=(0.020, 0.020, 0.020),
            pos=(lx, ly, TABLE_Z + 0.022),
            rgba=(0.94, 0.80, 0.10, 1.0),
            mass=0.05,
        ),
        SimObjectSpec(
            name="red_block",
            shape="box",
            size=(0.020, 0.020, 0.020),
            pos=(rx, ry, TABLE_Z + 0.022),
            rgba=(0.88, 0.16, 0.16, 1.0),
            mass=0.05,
        ),
    ]
    zones = [
        SimZoneSpec(
            name="green_tray",
            pos=(tx, ty, TABLE_Z + 0.003),
            size=(0.090, 0.065, 0.003),
            rgba=(0.18, 0.65, 0.30, 1.0),
            ring_walls=True,
            wall_height=0.018,
            wall_thickness=0.007,
        )
    ]

    def reward_fn(env: DualX5AMuJoCoEnv) -> Tuple[bool, float]:
        in_tray = 0
        for name in ("yellow_block", "red_block"):
            p = env.get_object_pos(name)
            if abs(p[0] - tx) <= 0.082 and abs(p[1] - ty) <= 0.058 and p[2] <= TABLE_Z + 0.055:
                in_tray += 1
        home_ok = _arms_home_and_open(env)
        if in_tray == 2:
            score = 80.0 + (20.0 if home_ok else 0.0)
        elif in_tray == 1:
            score = 40.0
        else:
            score = 0.0
        return bool(in_tray == 2 and home_ok), score

    return DualX5AMuJoCoEnv(
        objects=objs,
        zones=zones,
        instruction="Place both the yellow block and the red block into the central green tray, then return both arms home.",
        detailed_instruction=(
            "## Description\n\n"
            "Transfer both the yellow block (on the left side) and the red block (on the right side) into the central green walled tray "
            "without knocking the first block out of the tray when placing the second one (leave room inside the tray for both). "
            "After both blocks rest stably inside the green tray, fully open both grippers and return both arms to their initial poses.\n\n"
            "## Scoring\n"
            "- One block stably inside the green tray: 40\n"
            "- Both blocks stably inside the green tray: 80\n"
            "- Both grippers fully open and arms returned home: 100\n"
        ),
        step_lim=750,
        dr=dr,
        reward_fn=reward_fn,
    )


def make_indep_memory(seed: int = 0, dr: Optional[DomainRandParams] = None) -> DualX5AMuJoCoEnv:
    """Dimension: Memory — observe a temporary colored cue during steps 0..25 while staying still, then pick matching block."""
    rng = np.random.default_rng(4000 + seed)
    target_color = "red" if seed % 2 == 0 else "yellow"
    cue_rgba = (0.90, 0.14, 0.14, 1.0) if target_color == "red" else (0.95, 0.82, 0.10, 1.0)

    objs = [
        SimObjectSpec(
            name="red_block",
            shape="box",
            size=(0.021, 0.021, 0.021),
            pos=(-0.18, -0.10, TABLE_Z + 0.023),
            rgba=(0.90, 0.14, 0.14, 1.0),
            mass=0.055,
        ),
        SimObjectSpec(
            name="yellow_block",
            shape="box",
            size=(0.021, 0.021, 0.021),
            pos=(0.18, -0.10, TABLE_Z + 0.023),
            rgba=(0.95, 0.82, 0.10, 1.0),
            mass=0.055,
        ),
    ]
    zones = [
        SimZoneSpec(
            name="blue_pad",
            pos=(0.0, -0.10, TABLE_Z + 0.003),
            size=(0.060, 0.060, 0.003),
            rgba=(0.16, 0.36, 0.88, 1.0),
        )
    ]
    # Temporary cue box in upper center of table — hidden after step 25!
    cue_boxes = [("signal", (0.0, 0.18, TABLE_Z + 0.045), cue_rgba)]
    state = {"moved_early": False, "cue_hidden": False}

    def on_step(env: DualX5AMuJoCoEnv, step_idx: int) -> None:
        if step_idx <= 20:
            for side in ("left", "right"):
                if float(np.max(np.abs(env.get_arm_joints(side) - HOME_Q))) > 0.08:
                    state["moved_early"] = True
        if step_idx >= 25 and not state["cue_hidden"]:
            gid = env.model.geom("cue_geom_signal").id
            env.model.geom_rgba[gid] = np.array([0.5, 0.5, 0.5, 0.0])
            state["cue_hidden"] = True

    def reward_fn(env: DualX5AMuJoCoEnv) -> Tuple[bool, float]:
        if state["moved_early"]:
            return False, 0.0
        target_name = f"{target_color}_block"
        other_name = "yellow_block" if target_color == "red" else "red_block"
        pt = env.get_object_pos(target_name)
        po = env.get_object_pos(other_name)
        on_pad = float(np.hypot(pt[0] - 0.0, pt[1] + 0.10)) <= 0.060 and pt[2] <= TABLE_Z + 0.045
        other_not_on_pad = float(np.hypot(po[0] - 0.0, po[1] + 0.10)) > 0.085
        home_ok = _arms_home_and_open(env)
        if on_pad and other_not_on_pad:
            return bool(home_ok), 80.0 + (20.0 if home_ok else 0.0)
        return False, 0.0

    return DualX5AMuJoCoEnv(
        objects=objs,
        zones=zones,
        cue_boxes=cue_boxes,
        instruction="Watch the signal cube at the top center without moving until it disappears, then place the matching color block onto the blue pad and return home.",
        detailed_instruction=(
            "## Description\n\n"
            "At the start of the episode, a colored signal cube appears near the far center of the table (y ≈ +0.18). "
            "Observe and remember its color (red or yellow) in your episode memory notes. "
            "Remain completely motionless for ~1 second (at least 25 steps) until the signal cube disappears; moving early results in a score of 0. "
            "After the signal cube disappears, recall its color and place ONLY the matching colored block onto the center blue pad. "
            "Fully open both grippers and return both arms to their initial poses.\n\n"
            "## Scoring\n"
            "- Moving before the signal cube disappears: 0\n"
            "- Matching block placed on blue pad (wrong block untouched): 80\n"
            "- Both grippers open and arms returned home: 100\n"
        ),
        step_lim=550,
        dr=dr,
        reward_fn=reward_fn,
        on_step_hook=on_step,
    )


INDEPENDENT_SUITE: Dict[str, Tuple[str, Callable[..., DualX5AMuJoCoEnv]]] = {
    "indep_gen_pick_place": ("generalization", make_indep_generalization),
    "indep_prec_peg_in_slot": ("precision", make_indep_precision),
    "indep_long_bimanual_pack": ("long-horizon", make_indep_long_horizon),
    "indep_mem_cue_recall": ("memory", make_indep_memory),
}
