"""Store the laptop and headphones using coordinated grasp, hang, and insertion actions."""
import math
import traceback

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from coap.motion import ARMS, CONTROL_DT, _joint_action, down_quat, interpolate_pose, link_to_tcp, tcp_to_link
from coap.tasks.headphone_stand_survey import locate_headphone_stand
from coap.tasks.open_motion import enable
from coap.tasks.toolbox_f import ToolboxCurveContext

REVISION = 'merge2+pivot4-t2+tempo4-t2+hold4-t3+grip5-t2+hs5-t2'

TABLE_Z = 0.765
STAND_TOP_Z = 0.844
STAND_HALF_X = 0.1535
LAPTOP_HALF_W = 0.090
LAPTOP_DEPTH = 0.1236
HINGE_Z = 0.860
RACK_Z = 0.79
HEADSET_Z = 0.795
HS_GRASP_Z = .779           # Band pinch TCP height.
HS_SIDE = .015              # Grasp offset along the band from the apex, compensated at the hang.
HS_RELEASE_CLEARANCE = .021  # clearance for the band and lower finger above the observed support
HS_ABOVE = .035
HS_PICK_ABOVE = ((.12,), (.20, .16, .12))  # Pre-grasp heights for near and far headsets, in preference order.
HS_FAR_X = .06
HS_BAND_Y = .010            # band centre this far beyond the support_cradle along stand +y (withdraw drag margin)
HS_WITHDRAW_STEPS = 3       # Withdrawal duration after releasing the headband.
HS_WITHDRAW = .07           # horizontal withdrawal along -fingers after release (lower jaw is under the band)
HS_TILTS = (15., 30., 45.)  # left pick tilt variants (larger tilt reaches headsets at larger x)
HS_RELAY = (-.08, -.13)           # Relay drop point clear of the pushed laptop.
HS5_REV = 't2'
HS_ROI = (.09, .05, -.09, .04)  # half widths and height offsets around the observed support
HS_DIFF_LEVEL = 35          # per-pixel max-channel change vs the step-0 head image
HS_HUNG_FRAC = .06          # Minimum changed-pixel fraction in the cradle region.
HS_RETRY_X = (-.45, -.03)   # retry pick window (headset centre / grasp x clear of the pushed laptop)
HS_RETRY_Y = (-.35, .03)
HS_RETRY_AFTER = ('pinch', 'done')  # left re-hang starts once pinch_and_store runs (left arm is free)
HS_RETRY_LATEST = 600
HS_DEV_FAIL = False
HS9_REV = 't1'
HS_AXIS_HALF = 40.          # Mirror-axis search range around the centre-to-top direction (degrees).
HS_AXIS_STEP = 2.
HS_AXIS_MIN = .85           # Minimum mask overlap for selecting the mirror axis.
HS_AXIS_SHIFT = .06         # Maximum displacement of the mirror-axis apex from the top-rows bridge.
HS_AXIS_RANDOM = False      # Enable mirror-axis selection in the random task; the candidate is also logged.
HS_RETRY_SCORE = .3         # Minimum SAM score for a retry proposal.
HS10_REV = 't3'
HS10_BACK = .06
HS10_DROP = .03
HS10_OPEN_AT = 770          # Command both jaws open from this step onward.
HS12_REV = 't2'
HS12_FLIP = .6              # Maximum allowed IK joint step before replanning on a continuous branch (rad).
HS12_FLIP_TOL = .01         # ... then re-plan with continuous_joint_path if it ends this close, else the toolbox prefix
HS12_RELAYS = ((-.08, -.21), (-.20, -.13))  # Alternative drop points for a cluttered relay footprint.
HS12_EDGE_MAX = .05         # step-0 canny edge density in the default relay footprint above this = clutter there
HS12_TABLE_Z = .77
HS12_CARRY = .08            # Carry height above HS_GRASP_Z when diverting to an alternate relay.
HS13_REV = 't4'
HS13_LOOK = False           # Move the left gripper aside to re-measure far-left headsets when enabled.
HS13_LOOK_X = -.17          # Initial x threshold for a headset occluded by the home left gripper.
HS13_LOOK_J1 = .8           # left base-joint swing (rad; sign by FK: TCP toward -x, out of every headset sightline)
HS13_LOOK_STEPS = 8         # swing frames (MAX_JOINT_RATE .12 rad/frame)
HS13_LOOK_HOLD = 1          # settle frames before the image
HS13_LOOK_NEAR = .10        # the re-measured centre must lie this close to the step-0 one
HS13_LOOK_ABOVE = 20        # Frames to reach the above-headset pose from the look pose.
HS13_DEFER = False          # Defer the far-left hang until the pinch phase when enabled.
HS13_DEFER_HOME = 10        # Frames to return home from the look pose.
HS13_MISS_SAME = .02        # Bridge displacement below which a retry treats the headset as unmoved.
HS13_MISS_BACK = .03        # Distance to shift the retry grasp back along the band.
HS13_KNOCK_DX = .19         # Defer the hang if the push passes this close in x to the supported headset.

PRIOR = dict(stand_x=0.065, laptop_front_y=-0.04, laptop_yaw=0.0, rack=(0.325, -0.10), rack_yaw=math.pi/2)

PINCH_R = 0.070
ARC_START_DEG = 105.
ARC_END_DEG = 9.
LID_INSET = 0.025
PUSH_OVERHANG = 0.060
GRASP_INSET = 0.030
GRASP_BACK = 0.028
CLAMSHELL_Z = 0.858

ROT_POINT = (0.26, -0.12, 1.03)
MEASURE_SPAN = 0.045        # measure pose: TCP this far along +slot from the rack centre
MEASURE_Z = 1.03            # Keep the low corner above the rack panels during the sideways approach.
FRONT_Z = 0.778             # front-edge centre target when the laptop is level (slot floor 0.772)
LEVEL_TILT_DEG = 8.
PIVOT_SPAN = 0.058          # low corner touches the slot floor this far from the rack centre (slot +-0.0685)
PRIOR_SPAN = 0.045          # Span for prior or lowest-point outlines.
PIVOT_Z = 0.774             # corner height at touch (slot floor 0.772)
LEVEL_STEPS = 8
LEVEL_FRAMES = 5
PRESS0 = 0.002
PRESS1 = 0.004
CAGE_HOLD = 14
# Lid release and carry.
RELEASE_STEPS = 5           # lid release: open in steps while raising the TCP along the lid normal
RELEASE_HALF_GAP = 0.044
RELEASE_LIFT = 0.004        # extra lift of the lower finger (raises the lid tip a few mm off the keyboard)
RELEASE_WITHDRAW = 0.10     # withdraw along -tool x (finger axis)
YAW_DEG_PER_FRAME = 1.35    # Angular speed limit for yawing the held laptop.
RELEASE_PART_GRIP = 0.34
RELEASE_PART_RISE = 0.0035
RELEASE_SETTLE = 4
PITCH_SETTLE = 6            # hold after the pitch so the in-plane swing dies out before the yaw
MEASURE_FRAMES = 34         # Frames for carrying the hanging laptop to the measurement pose.
HIGH_TILT_DEG = 55.
HIGH_PRESS0 = 0.008
HIGH_PRESS1 = 0.004
HIGH_LEVEL_STEPS = 12
HIGH_LEVEL_FRAMES = 4
AFTER_PUSH_FIT_PX = 8.      # accept the after-push outline fit below this mean error
FRONT7_REV = 't3'
FRONT_R = 0.105
FRONT_INSET = 0.070         # pinch distance from the lid's +x side edge (palm off the rack after the push)
FRONT_END_DZ = 0.016        # arc end: TCP this far above hinge_z (lower finger just above the base, ~0.871)
# Each variant maps lid angle theta to finger yaw alpha within the lid plane.
FRONT_VARIANTS = (
    ('e45a0', ((10., 45.), (22., 45.), (30., 30.), (36., 15.), (70., 15.), (85., 0.), (115., 0.))),
    ('e38a0', ((10., 38.), (20., 38.), (28., 25.), (34., 15.), (70., 15.), (85., 0.), (115., 0.))),
    ('e30a0', ((10., 30.), (18., 15.), (60., 15.), (80., 0.), (115., 0.))),
    ('e45a15', ((10., 45.), (22., 45.), (30., 30.), (36., 15.), (115., 15.))),
    ('e38a15', ((10., 38.), (20., 38.), (28., 25.), (34., 15.), (115., 15.))),
    ('e30a15', ((10., 30.), (18., 15.), (115., 15.))),
)
FRONT_J5_MIN = 0.25
FRONT_ARC_STEP = 11.            # max lid-angle step between arc waypoints (deg)
FRONT_ARC_FRAMES = 5
FRONT_PRE = 0.09
FRONT_PRE_UP = 0.0
FRONT_OPEN_GRIP = 0.34
FRONT_OPEN_RISE = 0.008     # ... the TCP rises along the lid normal by the lower-jaw travel (lower jaw stays put)
FRONT_OPEN_FRAMES = 6
FRONT_WITHDRAW = 0.075
FRONT_WITHDRAW_FRAMES = 12
APPROACH_OUT = 0.07         # Outboard descent point along the positive edge axis.
REGRASP_WIDTH = 0.015       # jaw echo below this after a close = empty jaws
PINCH_SETTLE = 4
STAND_CLEAR = 0.006         # keep the pinch TCP at least this far outboard of the stand +x edge
PULL_BELOW = 0.042          # measured overhang at the pinch below this -> pinch the overhang, pull it out, re-pinch
PULL_TO = 0.062             # overhang at the pinch after the pull
PULL_MAX = 0.050            # longest pull along +edge
AFTER_PUSH_SHORT_MAX = 0.065
AFTER_PUSH_BACK_MAX = 0.010  # largest accepted backward (+fwd) hinge correction of the after-push fit
AFTER_PUSH_ROI = (0.13, 0.10, 0.095)  # After-push mask window in x and on the front and hinge sides.
AFTER_PUSH_OPEN = 5         # morphological opening (px) of the bright mask: cuts bridges to white clutter / arm
INHAND_S = (-0.06, 0.11)    # Held-laptop mask centroid window along the slot relative to the TCP.
INHAND_H = (-0.16, -0.025)  # ... and height wrt TCP
PRIOR_TILT_DEG = 58.        # In-hand tilt prior when the outline does not resolve the angle.
PRIOR_DH = -0.024
INHAND_SIZE = (0.205, 0.128)
INHAND_LONG = (0.15, 0.27)    # Accepted long-side range for the projected laptop outline.
INHAND_SHORT = (0.085, 0.165)
INHAND_LOW_H = (-0.28, -0.15)  # Accepted lowest outline height below the TCP.
INHAND_BIG_LONG = 0.235     # longer outlines include finger / shadow: anchor the low corner on the lowest point
LOW_TILT_DEG = 44.          # Switch to the loaded pivot below this measured tilt.
OVERSHOOT_DEG = 10.         # Continue past level, then return to the level pose.
OVERSHOOT_STEPS = 2
OVERSHOOT_FRAMES = 3
STEP_LIMIT = 800

# Insertion retry and step budget.
PAR_FAR_TRIGGER = ('headset_upright', 'headset_cradle_above', 'headset_cradle', 'headset_release',
                   'headset_settle', 'headset_withdraw', 'headset_retreat', 'headset_home')
RETRY_LATEST = 640          # start the retry only up to this step (lift+measure+pivot+release ~ 130 steps)
RETRY_LIFT_FRAMES = 32      # post-pivot TCP: straight up, then across to the measure pose (16+16)
RETRY_SETTLE = 6            # swing settle before the re-measure (same as the first measure)
SEAT_TILT_DEG = 10.         # seat check: visible outline long edge within this of level ...
SEAT_TOP_Z = (0.86, 0.935)
HELD_GAP = 0.09             # (logged only) laptop top this close below the TCP
HELD_GRIP = 0.02            # right gripper width reading above this => laptop still in the jaws (empty = 0.0)

MAX_JOINT_RATE = 3.0
PATH_STEP_M = 0.008
PATH_STEP_RAD = 0.04
PATH_JOINT_STEP = 0.15


# ----------------------------------------------------------------------------- executors
def continuous_joint_path(kinematics, joints, targets, tcp=True):
    """Short Cartesian waypoints solved with a per-joint continuity bound (no branch flips)."""
    current = {arm: np.asarray(value, float).copy() for arm, value in joints.items()}
    starts = {arm: kinematics.forward(arm, current[arm]) for arm in targets}
    if tcp:
        starts = {arm: np.r_[link_to_tcp(pose), pose[3:]] for arm, pose in starts.items()}
    count = 1
    for arm, goal in targets.items():
        distance = float(np.linalg.norm(np.asarray(goal[:3])-starts[arm][:3]))
        angle = 2.*math.acos(float(np.clip(abs(np.dot(goal[3:], starts[arm][3:])), 0., 1.)))
        count = max(count, int(math.ceil(distance/PATH_STEP_M)), int(math.ceil(angle/PATH_STEP_RAD)))
    path = [np.concatenate([current[arm] for arm in ARMS])]
    diagnostics = []
    for index in range(1, count+1):
        fraction = index/count
        for arm, goal in targets.items():
            waypoint = interpolate_pose(starts[arm], goal, fraction)
            pose = tcp_to_link(waypoint[:3], waypoint[3:]) if tcp else waypoint
            result = kinematics.solve(arm, pose, current_joints=current[arm], position_tol=.002,
                                      rotation_tol=.02, max_starts=3, max_nfev=120, max_joint_step=PATH_JOINT_STEP)
            if result['status'] != 'Success':
                loose = kinematics.solve(arm, pose, current_joints=current[arm], position_tol=.002,
                                         rotation_tol=.02, max_starts=12, max_nfev=160,
                                         max_joint_step=3.*PATH_JOINT_STEP)
                if loose['status'] == 'Success':
                    result = loose
            current[arm] = np.asarray(result['joint_value'], float)
            if result['status'] != 'Success':
                diagnostics.append(dict(arm=arm, fraction=round(fraction, 3), status=result['status'],
                                        position_error_m=float(result['position_error'])))
        path.append(np.concatenate([current[arm] for arm in ARMS]))
    return np.asarray(path), diagnostics


class CageContext(ToolboxCurveContext):
    """Fixed-duration execution of continuity-bounded Cartesian joint paths; exact-initial home."""

    def _move_targets(self, targets, duration, tcp=True, motion_profile=None):
        starts = {arm: np.asarray(self.state[arm+'_arm_joint_state'], float).copy() for arm in ARMS}
        self.joint_targets = {arm: value.copy() for arm, value in starts.items()}
        path, diagnostics = continuous_joint_path(self.kinematics, starts, targets, tcp)
        travel = float(np.abs(np.diff(path, axis=0)).sum(axis=0).max()) if len(path) > 1 else 0.
        frames = max(int(duration), int(math.ceil(travel/(MAX_JOINT_RATE*CONTROL_DT))))
        yield from self._emit_path(path, tuple(targets), frames, 2.,
                                   {arm: np.asarray(goal).tolist() for arm, goal in targets.items()})
        self.motion_plan['cartesian_ik_diagnostics'] = diagnostics
        self.motion_plan['frames'] = frames

    def home(self, arm=None, duration=35, grip=1.0, motion_profile=None):
        arms = ARMS if arm is None else (arm,)
        start = np.concatenate([np.asarray(self.state[a+'_arm_joint_state'], float) for a in ARMS])
        end = start.copy()
        for i, side in enumerate(ARMS):
            if side in arms:
                end[i*6:(i+1)*6] = np.asarray(self.initial_state[side+'_arm_joint_state'], float)
                self.gripper_targets[side] = float(grip)
        yield from self._emit_path(np.stack([start, end]), arms, duration, 2., {})
        yield from self.hold(3)


class HookContext(ToolboxCurveContext):
    """Execute headset Cartesian waypoints and return to the initial joints."""

    def home(self, arm=None, duration=35, grip=1., motion_profile=None):
        arms = ARMS if arm is None else (arm,)
        start = np.concatenate([np.asarray(self.state[a+'_arm_joint_state'], float) for a in ARMS])
        end = start.copy()
        for i, a in enumerate(ARMS):
            if a in arms:
                end[6*i:6*i+6] = np.asarray(self.initial_state[a+'_arm_joint_state'], float)
                self.gripper_targets[a] = float(grip)
        yield from self._emit_path(np.stack([start, end]), arms, duration, 2.)
        yield from self.hold(3)


def use_executor(ctx, cls):
    try:
        if ctx.memory.get('enabled'):
            ctx.__class__ = cls
    except Exception as error:
        record_error(ctx, 'executor', error)


def record_error(ctx, stage, error):
    ctx.memory.setdefault('errors', []).append(dict(stage=str(stage), error=repr(error)[:300],
                                                    trace=traceback.format_exc()[-600:]))


def mark(ctx, name):
    ctx.memory.setdefault('step_log', []).append([str(name), int(ctx.steps)])


def guarded(ctx, stage, actions):
    ctx.stage = stage
    try:
        yield from actions
    except Exception as error:
        record_error(ctx, stage, error)


def branch_plan(ctx, arm, poses):
    """Solve the last pose freely, then walk backwards with continuity; returns joints for poses[0]."""
    kin = ctx.kinematics
    current = np.asarray(ctx.state[arm+'_arm_joint_state'], float)
    last_p, last_q = poses[-1]
    result = kin.solve(arm, tcp_to_link(last_p, last_q), current_joints=current, position_tol=.002,
                       rotation_tol=.02, max_starts=12, max_nfev=160)
    ok = result['status'] == 'Success'
    failures = 0 if ok else 1
    joints = np.asarray(result['joint_value'], float)
    for index in range(len(poses)-1, 0, -1):
        pb, qb = poses[index]
        pa, qa = poses[index-1]
        start = np.r_[np.asarray(pb, float), np.asarray(qb, float)]
        goal = np.r_[np.asarray(pa, float), np.asarray(qa, float)]
        distance = float(np.linalg.norm(goal[:3]-start[:3]))
        angle = 2.*math.acos(float(np.clip(abs(np.dot(goal[3:], start[3:])), 0., 1.)))
        count = max(1, int(math.ceil(distance/PATH_STEP_M)), int(math.ceil(angle/PATH_STEP_RAD)))
        for k in range(1, count+1):
            wp = interpolate_pose(start, goal, k/count)
            r = kin.solve(arm, tcp_to_link(wp[:3], wp[3:]), current_joints=joints, position_tol=.002,
                          rotation_tol=.02, max_starts=3, max_nfev=120, max_joint_step=PATH_JOINT_STEP)
            if r['status'] != 'Success':
                r2 = kin.solve(arm, tcp_to_link(wp[:3], wp[3:]), current_joints=joints, position_tol=.002,
                               rotation_tol=.02, max_starts=12, max_nfev=160, max_joint_step=3.*PATH_JOINT_STEP)
                if r2['status'] == 'Success':
                    r = r2
                else:
                    ok = False
                    failures += 1
            joints = np.asarray(r['joint_value'], float)
    return joints, ok, failures


def joint_move(ctx, arm, joints, grip, duration):
    if grip is not None:
        ctx.gripper_targets[arm] = float(grip)
    start = np.concatenate([np.asarray(ctx.state[a+'_arm_joint_state'], float) for a in ARMS])
    ctx.joint_targets = {a: start[i*6:(i+1)*6].copy() for i, a in enumerate(ARMS)}
    end = start.copy()
    i = ARMS.index(arm)
    end[i*6:(i+1)*6] = np.asarray(joints, float)
    travel = float(np.abs(end-start).max())
    frames = max(int(duration), int(math.ceil(travel/(MAX_JOINT_RATE*CONTROL_DT))))
    ctx.report_motion(dict(mode='cagelevel_joint_move', frames=frames, arm=arm))
    yield from ctx._emit_path(np.stack([start, end]), (arm,), frames, 2., {})


def best_branch(ctx, arm, variants):
    """variants: list of (label, poses). Return (label, poses, joints0, ok) preferring full success."""
    best = None
    for label, poses in variants:
        try:
            joints, ok, failures = branch_plan(ctx, arm, poses)
        except Exception as error:
            ctx.memory.setdefault('branch_errors', []).append(str(label)+': '+repr(error)[:200])
            continue
        if ok:
            return label, poses, joints, True
        if best is None or failures < best[4]:
            best = (label, poses, joints, False, failures)
    if best is None:
        label, poses = variants[0]
        return label, poses, None, False
    return best[:4]


# ----------------------------------------------------------------------------- geometry helpers
def quat_from_axes(x_axis, y_axis):
    x = np.asarray(x_axis, float)
    x = x/np.linalg.norm(x)
    y = np.asarray(y_axis, float)
    y = y-np.dot(y, x)*x
    y = y/np.linalg.norm(y)
    z = np.cross(x, y)
    q = Rotation.from_matrix(np.column_stack([x, y, z])).as_quat()
    return np.r_[q[3], q[:3]]


frame = quat_from_axes


def rot_z(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])


rz = rot_z


def solve(ctx, arm, p, q, seed=None):
    seed = np.asarray(ctx.state[arm+'_arm_joint_state'], float) if seed is None else seed
    return ctx.kinematics.solve(arm, tcp_to_link(p, q), current_joints=seed,
                                position_tol=.002, rotation_tol=.02, max_starts=12, max_nfev=160)


def reachable(ctx, arm, position, quat):
    try:
        result = ctx.kinematics.solve(arm, tcp_to_link(position, quat),
                                      current_joints=np.asarray(ctx.state[arm+'_arm_joint_state'], float),
                                      position_tol=.003, rotation_tol=.03, max_starts=12, max_nfev=160)
        return result['status'] == 'Success'
    except Exception:
        return False


def chain_cost(ctx, arm, poses):
    seed = np.asarray(ctx.state[arm+'_arm_joint_state'], float)
    fails, residual = [], 0.
    for i, (p, q) in enumerate(poses):
        try:
            result = solve(ctx, arm, p, q, seed)
            seed = np.asarray(result['joint_value'], float)
            residual += float(result['position_error'])+.03*float(result['rotation_error'])
            if result['status'] != 'Success':
                fails.append(i)
        except Exception as error:
            record_error(ctx, 'ik', error)
            fails.append(i)
            residual += 1.
    return len(fails), residual, fails


def choose(ctx, arm, variants, name):
    best = None
    for label, poses in variants:
        cost = chain_cost(ctx, arm, poses)
        if best is None or cost[:2] < best[0][:2]:
            best = cost, label, poses
        if not cost[0]:
            break
    cost, label, poses = best
    ctx.memory[name] = dict(variant=label, failed_waypoints=cost[2], residual=cost[1])
    return label, poses


def hmove(ctx, stage, arm, p, q, grip, duration):
    ctx.stage = stage
    try:
        if HS12_FLIP and isinstance(ctx, HookContext):
            yield from hs12_move(ctx, arm, p, q, grip, duration)
        else:
            yield from ctx.move(arm, p, q, grip, duration)
    except Exception as error:
        record_error(ctx, stage, error)


def hs12_move(ctx, arm, p, q, grip, duration):
    try:
        from coap.tasks.toolbox_f import cartesian_joint_path
        q = np.asarray(q, float)/np.linalg.norm(q)
        goal = np.r_[np.asarray(p, float), q]
        starts = {a: np.asarray(ctx.state[a+'_arm_joint_state'], float).copy() for a in ARMS}
        path, diag = cartesian_joint_path(ctx.kinematics, starts, {arm: goal}, True)
        o = 6*ARMS.index(arm)
        steps = np.abs(np.diff(path[:, o:o+6], axis=0)).max(axis=1) if len(path) > 1 else np.zeros(1)
        if steps.max() > HS12_FLIP:
            info = dict(stage=str(ctx.stage), step=int(ctx.steps), jump=round(float(steps.max()), 3))
            try:
                alt, _ = continuous_joint_path(ctx.kinematics, starts, {arm: goal}, True)
                end = link_to_tcp(ctx.kinematics.forward(arm, alt[-1, o:o+6]))
                err = float(np.linalg.norm(np.asarray(end[:3])-goal[:3]))
                ajump = float(np.abs(np.diff(alt[:, o:o+6], axis=0)).max()) if len(alt) > 1 else 0.
                info.update(cont_err=round(err, 4), cont_jump=round(ajump, 3))
                if err < HS12_FLIP_TOL and ajump <= HS12_FLIP:
                    path, info['use'] = alt, 'continuous'
            except Exception as error:
                record_error(ctx, 'hs12_flip', error)
            if 'use' not in info:
                k = int(np.argmax(steps > HS12_FLIP))
                path = path[:k+1] if k > 0 else path[:1]
                info['use'] = 'prefix%d' % k
            ctx.memory.setdefault('hs12_flips', []).append(info)
        if len(path) < 2:
            path = np.stack([path[0], path[0]])
    except Exception as error:
        record_error(ctx, 'hs12_move', error)
        yield from ctx.move(arm, p, q, grip, duration)
        return
    if grip is not None:
        ctx.gripper_targets[arm] = float(grip)
    ctx.joint_targets = {a: v.copy() for a, v in starts.items()}
    yield from ctx._emit_path(path, (arm,), duration, 2., {arm: goal.tolist()})
    try:
        ctx.motion_plan['cartesian_ik_diagnostics'] = diag
    except Exception:
        pass


# ----------------------------------------------------------------------------- perception
def head_image(ctx):
    return np.ascontiguousarray(np.asarray(ctx.vision['cam_head']['color'], np.uint8)[..., :3])


def sam3(ctx, prompt, camera='cam_head'):
    try:
        from coap.tasks.hang_axis_r31_joint_model import proposer
        rgb = np.ascontiguousarray(np.asarray(ctx.vision[camera]['color'], np.uint8)[..., :3])
        result = proposer().detect(rgb, prompt=prompt)
        ctx.memory.setdefault('sam3_calls', []).append(dict(prompt=prompt, camera=camera, count=len(result['proposals']),
                                                            step=int(ctx.steps)))
        return result['proposals']
    except Exception as error:
        ctx.memory.setdefault('sam3_errors', []).append(prompt+': '+repr(error)[:200])
        return []


def project(ctx, u, v, z):
    return np.asarray(ctx.project((float(u), float(v)), z=z, camera='cam_head'), float)


def mask_world_centroid(ctx, mask, z):
    vs, us = np.nonzero(mask)
    return project(ctx, us.mean(), vs.mean(), z)


def rows_extent(mask, row_lo, row_hi):
    sub = mask[row_lo:row_hi+1]
    vs, us = np.nonzero(sub)
    return us.min(), us.max(), vs.mean()+row_lo


def mask_point(ctx, mask, z, mode='center'):
    vs, us = np.nonzero(mask)
    if mode == 'top':
        row = np.percentile(vs, 1.)
        selected = vs <= row+3
    elif mode == 'bottom':
        row = np.percentile(vs, 99.)
        selected = vs >= row-3
    else:
        selected = np.ones(len(vs), bool)
    return project(ctx, np.mean(us[selected]), np.mean(vs[selected]), z)


def pick_proposal(ctx, proposals, z, x_range, y_range, min_pixels, max_pixels=10**7, prefer=None):
    best = (None, None, None)
    for item in proposals:
        if not (min_pixels <= item['pixels'] <= max_pixels):
            continue
        try:
            c = mask_world_centroid(ctx, item['mask'], z)
        except Exception:
            continue
        if not (x_range[0] <= c[0] <= x_range[1] and y_range[0] <= c[1] <= y_range[1]):
            continue
        if prefer is None:
            return item, c
        cost = float(np.hypot(c[0]-prefer[0], c[1]-prefer[1]))-0.02*item['sam3_score']
        if best[0] is None or cost < best[2]:
            best = (item, c, cost)
    return best[0], best[1]


def largest_component(mask):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return None
    index = 1+int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == index


def roi_mask(ctx, z, x_range, y_range, shape=(480, 640), stride=6):
    """Pixels whose plane(z) projection lies inside the world rectangle."""
    rows = np.arange(0, shape[0], stride)
    cols = np.arange(0, shape[1], stride)
    ok = np.zeros((len(rows), len(cols)), bool)
    for i, v in enumerate(rows):
        for j, u in enumerate(cols):
            try:
                p = project(ctx, u, v, z)
            except Exception:
                continue
            ok[i, j] = x_range[0] <= p[0] <= x_range[1] and y_range[0] <= p[1] <= y_range[1]
    return cv2.resize(ok.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def measure_slab(ctx, image):
    """Black laptop stand: x centre (widest row), front edge y, yaw."""
    dark = image.max(axis=2) < 60
    roi = roi_mask(ctx, 0.80, (-0.22, 0.32), (-0.14, 0.16))
    blob = largest_component(dark & roi)
    if blob is None or blob.sum() < 1500:
        return None
    vs, us = np.nonzero(blob)
    v_max = int(np.percentile(vs, 99))
    widths = [(int(np.ptp(np.nonzero(blob[v])[0])) if blob[v].any() else 0) for v in range(vs.min(), v_max+1)]
    v_wide = vs.min()+int(np.argmax(widths))
    u_lo, u_hi, _ = rows_extent(blob, v_wide, v_wide)
    x_lo = project(ctx, u_lo, v_wide, 0.805)[0]
    x_hi = project(ctx, u_hi, v_wide, 0.805)[0]
    width = x_hi-x_lo
    u_lo_f, u_hi_f, _ = rows_extent(blob, max(vs.min(), v_max-3), v_max)
    front = project(ctx, 0.5*(u_lo_f+u_hi_f), v_max, TABLE_Z+0.001)
    pts = np.array([project(ctx, u, v, STAND_TOP_Z)[:2] for u, v in zip(us[::7], vs[::7])], np.float32)
    rect = cv2.minAreaRect(pts)
    angle = math.radians(rect[2])
    if rect[1][0] < rect[1][1]:
        angle += math.pi/2
    while angle > math.pi/4:
        angle -= math.pi/2
    while angle < -math.pi/4:
        angle += math.pi/2
    yaw = float(np.clip(angle, math.radians(-14.), math.radians(4.)))
    return dict(x=float(0.5*(x_lo+x_hi)), width=float(width), front_y=float(front[1]), yaw=yaw,
                pixels=int(blob.sum()))


def laptop_outline(ctx, params):
    x, y, yaw, angle, z = params
    R = rot_z(yaw)
    front = np.array([x, y, z])
    hinge = front+R @ np.array([0., LAPTOP_DEPTH, 0.])
    direction = R @ np.array([0., -math.cos(angle), math.sin(angle)])
    top = hinge+0.124*direction
    side = R @ np.array([LAPTOP_HALF_W, 0., 0.])
    points = [top-side, top+side, hinge+side, front+side, front-side, hinge-side]
    return np.array([ctx.perception.world_to_pixel(p, 'cam_head', ctx.state) for p in points])


def fit_laptop_mask(ctx, mask, prefer, flat_geo=None):
    from scipy.spatial import cKDTree
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    contour = contour[::max(1, len(contour)//240)]
    tree = cKDTree(contour)
    fractions = np.linspace(0., 1., 40, endpoint=False)

    def loss(params):
        corners = laptop_outline(ctx, params)
        samples = np.concatenate([a+(b-a)*fractions[:, None]
                                  for a, b in zip(corners, np.roll(corners, -1, axis=0))])
        forward = tree.query(samples)[0]
        backward = cKDTree(samples).query(contour)[0]
        return float(np.mean(np.minimum(forward, 20.)**2)+np.mean(np.minimum(backward, 20.)**2))

    start = [prefer[0], -0.055, -0.07, math.radians(103.), 0.854]
    bounds = [(-0.06, 0.18), (-0.11, 0.015), (math.radians(-15.), math.radians(5.)),
              (math.radians(90.), math.radians(115.)), (0.849, 0.863)]
    if flat_geo is not None:
        yaw = flat_geo['yaw']
        z = flat_geo.get('hinge_z', HINGE_Z)+0.006
        start = [flat_geo['x_c']+math.sin(yaw)*LAPTOP_DEPTH/2,
                 flat_geo['hinge_y']-math.cos(yaw)*LAPTOP_DEPTH, yaw, math.radians(2.), z]
        bounds = [(-0.05, 0.43), (-0.22, 0.12), (math.radians(-45.), math.radians(45.)),
                  (0., math.radians(40.)), (z-0.004, z+0.004)]
    result = minimize(loss, start, method='Powell', bounds=bounds,
                      options=dict(maxiter=55, xtol=0.00005, ftol=0.0001))
    x, y, yaw, angle, z = result.x
    R = rot_z(yaw)
    centre = np.array([x, y, z])+R @ np.array([0., LAPTOP_DEPTH/2, 0.])
    hinge = np.array([x, y, z])+R @ np.array([0., LAPTOP_DEPTH, 0.])
    return dict(x=float(centre[0]), front_x=float(x), front_y=float(y), hinge_y=float(hinge[1]),
                yaw=float(yaw), angle_deg=float(math.degrees(angle)), hinge_z=float(z+0.006),
                lid_width=0.18, fit_error_px=float(math.sqrt(result.fun/2)))


def measure_laptop(ctx, prefer):
    props = sam3(ctx, 'laptop')
    item, _ = pick_proposal(ctx, props, 0.90, (-0.25, 0.40), (-0.14, 0.24), 2500, prefer=prefer)
    if item is None:
        return None
    result = fit_laptop_mask(ctx, item['mask'], prefer)
    result.update(pixels=int(item['pixels']), score=float(item['sam3_score']))
    return result


def rack_pose(ctx, mask, initial):
    ys, xs = np.nonzero(mask)
    observed = cv2.convexHull(np.column_stack([xs, ys]).astype(np.float32)).reshape(-1, 2)
    observed = cv2.approxPolyDP(observed, .8, True).reshape(-1, 2).astype(float)
    corners = np.array([[x, y, -.0243] for x in (-.0684, .0684) for y in (-.0265, .0265)] +
                       [[x, y, .0243] for x in (-.048, .048) for y in (-.011, .011)])

    def sample(polygon):
        fraction = np.linspace(0., 1., 12, endpoint=False)
        return (polygon[:, None]+fraction[None, :, None] *
                (np.roll(polygon, -1, axis=0)-polygon)[:, None]).reshape(-1, 2)

    def distance(points, polygon):
        edge = np.roll(polygon, -1, axis=0)-polygon
        offset = points[:, None]-polygon
        fraction = np.clip((offset*edge).sum(-1)/(edge*edge).sum(-1), 0., 1.)
        return ((offset-fraction[..., None]*edge)**2).sum(-1).min(axis=1)

    observed_points = sample(observed)

    def objective(pose):
        world = corners @ rz(pose[2]).T+np.array([pose[0], pose[1], RACK_Z])
        pixels = np.array([ctx.perception.world_to_pixel(point, 'cam_head', ctx.state) for point in world])
        predicted = cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2).astype(float)
        return float(distance(observed_points, predicted).mean() +
                     distance(sample(predicted), observed).mean())

    bounds = ((.30, .35), (-.16, -.04), (math.radians(75.), math.radians(105.)))
    results = [minimize(objective, [np.clip(initial[0], .30, .35), np.clip(initial[1], -.16, -.04),
                                    math.radians(yaw)], method='Powell', bounds=bounds,
                        options=dict(xtol=1e-5, ftol=1e-5, maxiter=70)) for yaw in (76., 90., 104.)]
    best = min(results, key=lambda result: result.fun)
    return best.x, float(math.sqrt(best.fun/2.))


def measure_rack(ctx):
    info = dict(x=PRIOR['rack'][0], y=PRIOR['rack'][1], yaw=PRIOR['rack_yaw'], source='prior')
    try:
        props = sam3(ctx, 'wooden rack')
        item, c = pick_proposal(ctx, props, .80, (.22, .44), (-.24, .02), 120, 6000)
        if item is not None:
            pose, error = rack_pose(ctx, item['mask'], c[:2])
            info = dict(x=float(pose[0]), y=float(pose[1]), yaw=float(pose[2]), source='sam3_bbox_fit',
                        raw=c.tolist(), fit_pixels=error, pixels=int(item['pixels']),
                        score=float(item['sam3_score']))
    except Exception as error:
        info['error'] = repr(error)[:300]
    ctx.memory['rack_measure'] = info
    return info


def measure_headset(ctx):
    for prompt in ('headset', 'headphones'):
        props = sam3(ctx, prompt)
        for item in props:
            mask = np.asarray(item['mask'], bool)
            if mask.sum() < 300:
                continue
            try:
                p = mask_point(ctx, mask, HEADSET_Z)
            except Exception:
                continue
            if -.45 <= p[0] <= .42 and -.35 <= p[1] <= .01:
                bridge = mask_point(ctx, mask, HEADSET_Z, 'top')
                d = bridge[:2]-p[:2]
                d = d/np.linalg.norm(d) if np.linalg.norm(d) > .02 else np.array([0., 1.])
                out = dict(bridge=bridge[:2].tolist(), direction=d.tolist(), center=p.tolist(),
                           pixels=int(mask.sum()), prompt=prompt)
                return hs_axis_apply(ctx, mask, out)
    return None


def plane_grid(ctx, z, shape=(480, 640)):
    try:
        origin, rotation, fx, fy = ctx.perception.camera_geometry('cam_head')
        origin, rotation = np.asarray(origin, float), np.asarray(rotation, float)
    except Exception:
        a = math.radians(30.)
        origin = np.array([0., -0.41, 1.308])
        rotation = np.array([[1., 0., 0.], [0., math.cos(a), -math.sin(a)], [0., math.sin(a), math.cos(a)]])
        fx = fy = 288.1
    vs, us = np.indices(shape)
    rays = np.stack([(us-320)/fx, -(vs-240)/fy, -np.ones_like(us, dtype=float)], axis=-1) @ rotation.T
    return origin+((z-origin[2])/rays[..., 2])[..., None]*rays


def hs_axis(ctx, mask, prior):
    """Estimate the mirror-symmetry axis of the headset mask projected at HEADSET_Z."""
    vs, us = np.nonzero(mask)
    step = max(1, len(vs)//3000)
    vs, us = vs[::step], us[::step]
    pts = plane_grid(ctx, HEADSET_Z, mask.shape)[vs, us, :2]
    c = pts.mean(0)
    rel = pts-c
    cell = .004
    lo = rel.min(0)-3*cell
    idx = np.floor((rel-lo)/cell).astype(int)
    shape = tuple(int(v) for v in idx.max(0)+4)
    occ = np.zeros(shape, np.uint8)
    occ[idx[:, 0], idx[:, 1]] = 1
    occ = cv2.dilate(occ, np.ones((3, 3), np.uint8))
    base = math.atan2(prior[1], prior[0])
    ks = np.arange(-HS_AXIS_HALF, HS_AXIS_HALF+1e-6, HS_AXIS_STEP)
    s = np.zeros(len(ks))
    for n, k in enumerate(ks):
        a = base+math.radians(k)
        d = np.array([math.cos(a), math.sin(a)])
        j = np.floor((2.*np.outer(rel@d, d)-rel-lo)/cell).astype(int)
        ok = (j[:, 0] >= 0) & (j[:, 1] >= 0) & (j[:, 0] < shape[0]) & (j[:, 1] < shape[1])
        s[n] = occ[j[ok, 0], j[ok, 1]].sum()/float(len(j))
    i = int(np.argmax(s))
    k = float(ks[i])
    if 0 < i < len(s)-1 and s[i-1]-2*s[i]+s[i+1] < 0:
        k += HS_AXIS_STEP*.5*(s[i-1]-s[i+1])/(s[i-1]-2*s[i]+s[i+1])
    a = base+math.radians(k)
    d = np.array([math.cos(a), math.sin(a)])
    strip = np.abs(rel@np.array([d[1], -d[0]])) < .012
    proj = rel[strip]@d if strip.sum() > 20 else rel@d
    bridge = c+float(np.percentile(proj, 98.))*d
    return d, bridge, dict(score=round(float(s[i]), 3), offset=round(k, 1), edge=[bool(i == 0), bool(i == len(s)-1)])


def hs_axis_apply(ctx, mask, out):
    """Update the direction and bridge when the mirror axis is clear; log the axis estimate."""
    try:
        d, bridge, info = hs_axis(ctx, mask, out['direction'])
        shift = float(np.linalg.norm(bridge-np.asarray(out['bridge'], float)))
        use = bool(info['score'] >= HS_AXIS_MIN and shift <= HS_AXIS_SHIFT and not any(info['edge'])
                   and (HS_AXIS_RANDOM or not ctx.memory.get('hs8_random')))
        info.update(d=[round(float(v), 4) for v in d], bridge=[round(float(v), 4) for v in bridge],
                    shift=round(shift, 4), used=use, d_top=[round(float(v), 4) for v in out['direction']],
                    bridge_top=[round(float(v), 4) for v in out['bridge']])
        out['axis'] = info
        if use:
            out['direction'], out['bridge'] = [float(v) for v in d], [float(v) for v in bridge]
    except Exception as error:
        record_error(ctx, 'hs_axis', error)
    return out



def attempt(ctx, name, fn, *args):
    try:
        return fn(*args)
    except Exception as error:
        ctx.memory.setdefault('measure_errors', []).append(name+': '+repr(error)[:300])
        return None


def measure_scene(ctx):
    image = head_image(ctx)
    scene = {}
    stand = attempt(ctx, 'slab', measure_slab, ctx, image)
    scene['slab'] = stand
    stand_ok = stand is not None and 0.22 <= stand['width'] <= 0.40 and -0.12 <= stand['front_y'] <= 0.04
    if stand_ok:
        stand['front_y'] = float(np.clip(stand['front_y'], -0.065, -0.015))
    prefer = (stand['x'] if stand_ok else PRIOR['stand_x'], 0.05)
    laptop = attempt(ctx, 'laptop', measure_laptop, ctx, prefer)
    scene['laptop'] = laptop
    rack = measure_rack(ctx)
    headset = attempt(ctx, 'headset', measure_headset, ctx)
    geo = {}
    geo['stand_x'] = float(np.clip(stand['x'], 0.04, 0.09)) if stand_ok else PRIOR['stand_x']
    geo['yaw'] = float(stand['yaw']) if stand_ok else PRIOR['laptop_yaw']
    front_y = stand['front_y'] if stand_ok else PRIOR['laptop_front_y']
    if laptop is not None and abs(laptop['x']-geo['stand_x']) <= 0.09:
        geo['x_c'] = float(laptop['x'])
        geo['hinge_y'] = float(laptop['hinge_y'])
        geo['yaw'] = float(laptop['yaw'])
        geo['hinge_z'] = float(laptop['hinge_z'])
        geo['lid_angle'] = float(laptop['angle_deg'])
        geo['laptop_source'] = 'sam3_outline'
    else:
        geo['x_c'] = geo['stand_x']
        geo['hinge_y'] = float(front_y+LAPTOP_DEPTH)
        geo['laptop_source'] = 'stand_prior' if stand_ok else 'prior'
    geo['hinge_y'] = float(np.clip(geo['hinge_y'], 0.02, 0.14))
    geo['x_c'] = float(np.clip(geo['x_c'], -0.06, 0.19))
    geo['stand_x'] = float(np.clip(geo['stand_x'], geo['x_c']-0.07, geo['x_c']+0.07))
    geo['rack'] = [float(np.clip(rack['x'], 0.29, 0.36)), float(np.clip(rack['y'], -0.16, -0.04))]
    geo['rack_yaw'] = float(np.clip(rack['yaw'], math.radians(75.), math.radians(105.)))
    geo['headset'] = headset
    ctx.memory['scene'] = scene
    ctx.memory['geo'] = dict(geo)
    return geo


# ----------------------------------------------------------------------------- headset
def headset_arm_ok(ctx, geo):
    """Use the left arm when a pick tilt reaches the headset band; otherwise skip this pick."""
    hs = geo.get('headset')
    if hs is None or geo.get('cradle') is None:
        return False
    d = np.asarray(hs['direction'], float)
    side = np.array([d[1], -d[0]])
    p = np.r_[np.asarray(hs['bridge'])-.012*d+HS_SIDE*side, HS_GRASP_Z]
    if p[0] > HS_FAR_X:
        # Carry far headsets to the relay with the right arm.
        for _, poses in relay_variants(p, d, side):
            if not chain_cost(ctx, 'right', poses[:2])[0]:
                return True
    heights = HS_PICK_ABOVE[0] if p[0] <= HS_FAR_X else HS_PICK_ABOVE[1]
    for above in heights:
        for tilt_deg in HS_TILTS:
            tilt = math.radians(tilt_deg)
            for sign in (1., -1.):
                q = frame(np.r_[math.sin(tilt)*side, -math.cos(tilt)], sign*np.r_[d, 0.])
                if not chain_cost(ctx, 'left', [(p+[0., 0., above], q), (p, q)])[0]:
                    return True
    return False


def hs13_occluded(hs):
    """Check whether the home left gripper occludes the initial headset estimate."""
    return bool(hs is not None and HS13_LOOK and float(hs['center'][0]) < HS13_LOOK_X)


def hs13_measure_near(ctx, ref):
    """Measure the headset using sufficiently confident proposals near the reference position."""
    ref = np.asarray(ref, float)[:2]
    for prompt in ('headset', 'headphones'):
        for item in sam3(ctx, prompt):
            mask = np.asarray(item['mask'], bool)
            if mask.sum() < 300 or float(item.get('sam3_score', 1.)) < HS_RETRY_SCORE:
                continue
            try:
                p = mask_point(ctx, mask, HEADSET_Z)
                if np.linalg.norm(p[:2]-ref) > HS13_LOOK_NEAR:
                    continue
                bridge = mask_point(ctx, mask, HEADSET_Z, 'top')
            except Exception:
                continue
            d = bridge[:2]-p[:2]
            d = d/np.linalg.norm(d) if np.linalg.norm(d) > .02 else np.array([0., 1.])
            out = dict(bridge=bridge[:2].tolist(), direction=d.tolist(), center=p.tolist(), pixels=int(mask.sum()),
                       prompt=prompt, score=float(item.get('sam3_score', 0.)))
            out = hs_axis_apply(ctx, mask, out)
            out['hs13_look'] = True
            return out
    return None


def hs13_look(ctx, hs):
    """Move the left gripper aside and re-measure the headset; return None if no new estimate is available."""
    def brief(h):
        return dict(center=[round(float(v), 4) for v in h['center'][:2]],
                    direction=[round(float(v), 4) for v in h['direction']],
                    bridge=[round(float(v), 4) for v in h['bridge']], axis=(h.get('axis') or {}).get('used'))
    info = dict(step=int(ctx.steps), before=brief(hs))
    ctx.memory.setdefault('hs13_look', []).append(info)
    cur = np.asarray(ctx.state['left_arm_joint_state'], float)
    best = None
    for sign in (1., -1.):
        j = cur.copy()
        j[0] += sign*HS13_LOOK_J1
        try:
            t = np.asarray(link_to_tcp(ctx.kinematics.forward('left', j)), float)
        except Exception as error:
            record_error(ctx, 'hs13_look_fk', error)
            continue
        if best is None or t[0] < best[1][0]:
            best = (j, t, sign)
    if best is None:
        return None
    info.update(tcp=[round(float(v), 3) for v in best[1]], sign=best[2])
    ctx.stage = 'headset_look_out'
    yield from joint_move(ctx, 'left', best[0], 1., HS13_LOOK_STEPS)
    ctx.stage = 'headset_look'
    if HS13_LOOK_HOLD:
        yield from ctx.hold(HS13_LOOK_HOLD)
    again = attempt(ctx, 'hs13_measure', hs13_measure_near, ctx, hs['center'])
    info['end'] = int(ctx.steps)
    if again is not None:
        info['after'] = brief(again)
    return again


def hs13_knock_risk(ctx, geo):
    try:
        start = push_plans(ctx, geo)[0]['start']
        dx = float(start[0])-float(geo['cradle'][0])
        ctx.memory['hs13_knock'] = dict(dx=round(dx, 4), risk=bool(dx < HS13_KNOCK_DX))
        return bool(geo.get('headset') is not None and dx < HS13_KNOCK_DX)
    except Exception as error:
        record_error(ctx, 'hs13_knock_risk', error)
        return False


def hs13_defer_look(ctx, geo):
    """Look at an occluded headset and return home before the pinch-phase hang.
    If the new view is unclear and the push can pass safely, hang it immediately."""
    hs = geo.get('headset')
    if hs13_occluded(hs):
        again = yield from hs13_look(ctx, hs)
        if again is None and not ctx.memory.get('hs13_knock', {}).get('risk'):
            geo['headset'] = dict(hs, hs13_look=False)
            yield from headset(ctx, geo, 'left')
            return
        geo['headset'] = again if again is not None else hs
        ctx.memory['hs13_defer'] = int(ctx.steps)
        yield from guarded(ctx, 'headset_home', ctx.home('left', duration=HS13_DEFER_HOME, grip=1.))
        return
    ctx.memory['hs13_defer'] = int(ctx.steps)


def headset(ctx, geo, arm):
    hs = geo.get('headset')
    if hs is None or geo.get('cradle') is None:
        return
    looked = False
    back = float(hs.get('hs13_back', 0.))
    if arm == 'left' and 'hs13_look' not in hs and hs13_occluded(hs):
        again = yield from hs13_look(ctx, hs)
        looked = True
        if again is not None:
            hs = again
    d = np.asarray(hs['direction'], float)
    side = np.array([d[1], -d[0]])
    p = np.r_[np.asarray(hs['bridge'])-(.012+back)*d+HS_SIDE*side, HS_GRASP_Z]
    phi = geo['stand_yaw']
    sx, sy = rz(phi)[:, 0], rz(phi)[:, 1]
    hang = np.r_[np.asarray(geo['cradle'], float)+HS_SIDE*sx[:2]+HS_BAND_Y*sy[:2], geo['cradle_z'] + HS_RELEASE_CLEARANCE]
    if HS_DEV_FAIL and arm == 'left' and 'hs_first' not in ctx.memory:
        hang = hang+[0., -.07, 0.]
    swing = np.array([-.28, -.23, 1.00])
    far = p[0] > HS_FAR_X

    def left_variants(pick, dd, tilts, heights):
        sd = np.array([dd[1], -dd[0]])
        out = []
        for above in heights:
            for tilt_deg in tilts:
                tilt = math.radians(tilt_deg)
                forward = rz(phi-tilt)[:, 1]
                for sign in (1., -1.):
                    q_pick = frame(np.r_[math.sin(tilt)*sd, -math.cos(tilt)], sign*np.r_[dd, 0.])
                    q_final = frame(forward, sign*np.array([0., 0., 1.]))
                    out.append(([float(tilt_deg), float(sign), float(above)],
                                [(pick+[0., 0., above], q_pick), (pick, q_pick), (swing, q_pick), (swing, q_final),
                                 (hang+[0., 0., HS_ABOVE], q_final), (hang, q_final)]))
        return out

    label, poses = choose(ctx, 'left', left_variants(p, d, HS_TILTS, HS_PICK_ABOVE[1] if far else HS_PICK_ABOVE[0]),
                          'headset_plan')
    failed = ctx.memory.get('headset_plan', {}).get('failed_waypoints', [])
    relay = arm == 'right'
    ctx.memory['headset_arm'] = 'relay' if relay else 'left'
    if relay:
        tgt = np.r_[HS_RELAY, HS_GRASP_Z]
        rv = []
        for tilt_deg in (15., 30., 0.):
            tilt = math.radians(tilt_deg)
            for sign in (1., -1.):
                q = frame(np.r_[-math.sin(tilt)*side, -math.cos(tilt)], sign*np.r_[d, 0.])
                rv.append(([float(tilt_deg), float(sign)], [(p+[0., 0., .08], q), (p, q),
                                                             (tgt+[0., 0., .05], q), (tgt+[0., 0., .004], q)]))
        _, rposes = choose(ctx, 'right', rv, 'headset_relay_plan')
        q = rposes[0][1]
        yield from hmove(ctx, 'hs_relay_above', 'right', p+[0., 0., .08], q, 1., 14)
        yield from hmove(ctx, 'hs_relay_pick', 'right', p, q, 1., 9)
        yield from guarded(ctx, 'hs_relay_close', ctx.grip('right', 0., duration=10))
        yield from hmove(ctx, 'hs_relay_lift', 'right', p+[0., 0., .05], q, 0., 6)
        yield from hmove(ctx, 'hs_relay_carry', 'right', tgt+[0., 0., .05], q, 0., 16)
        yield from hmove(ctx, 'hs_relay_lower', 'right', tgt+[0., 0., .004], q, 0., 6)
        yield from guarded(ctx, 'hs_relay_release', ctx.grip('right', 1., duration=7))
        yield from hmove(ctx, 'hs_relay_up', 'right', tgt+[0., 0., .07], q, 1., 6)
        yield from guarded(ctx, 'hs_relay_home', ctx.home('right', duration=14, grip=1.))
        p = tgt
        try:
            again = measure_headset(ctx)
            if again is not None:
                d2 = np.asarray(again['direction'], float)
                p2 = np.r_[np.asarray(again['bridge'])-.012*d2+HS_SIDE*np.array([d2[1], -d2[0]]), HS_GRASP_Z]
                ctx.memory['headset_relay_measure'] = dict(again, grasp=p2.tolist())
                if np.linalg.norm(p2[:2]-tgt[:2]) < .06:
                    p, d = p2, d2
        except Exception as error:
            record_error(ctx, 'headset_relay_measure', error)
        far = False
        label, poses = choose(ctx, 'left', left_variants(p, d, HS_TILTS[:1], HS_PICK_ABOVE[0]),
                              'headset_plan_after_relay')
    forward = rz(phi-math.radians(label[0]))[:, 1]
    ctx.memory['headset_targets'] = dict(grasp=np.asarray(p).tolist(), hang=hang.tolist(), tilt=label[0], far=bool(far))
    yield from hmove(ctx, 'headset_above', 'left', poses[0][0], poses[0][1], 1.,
                     22 if far else (HS13_LOOK_ABOVE if looked else 18))
    if far:
        yield from guarded(ctx, 'headset_above_settle', ctx.hold(2))
    yield from hmove(ctx, 'headset_engage', 'left', poses[1][0], poses[1][1], 1., 14 if far else 12)
    yield from guarded(ctx, 'headset_pinch', ctx.grip('left', 0., duration=14))
    yield from guarded(ctx, 'headset_hold', ctx.hold(2))
    yield from hmove(ctx, 'headset_lift', 'left', p+[0., 0., .14], poses[1][1], 0., 16)
    for stage, (pt, quat), duration in zip(('headset_swing', 'headset_upright', 'headset_cradle_above',
                                            'headset_cradle'), poses[2:], (16, 20, 16, 13)):
        yield from hmove(ctx, stage, 'left', pt, quat, 0., duration)
    yield from guarded(ctx, 'headset_release', ctx.grip('left', 1., duration=10))
    yield from guarded(ctx, 'headset_settle', ctx.hold(2))
    back = hang-HS_WITHDRAW*forward+[0., 0., .004]
    yield from hmove(ctx, 'headset_withdraw', 'left', back, poses[-1][1], 1., HS_WITHDRAW_STEPS)
    yield from hmove(ctx, 'headset_retreat', 'left', back-HS10_BACK*forward-[0., 0., HS10_DROP], poses[-1][1], 1., 6)
    yield from guarded(ctx, 'headset_home', ctx.home('left', duration=16, grip=1.))


# ----------------------------------------------------------------------------- lid close (pinch-arc)
def wrap_near(ctx, arm, joints):
    "Never moves a joint further from zero than the planner did."
    if joints is None:
        return None
    try:
        cur = np.asarray(ctx.state[arm+'_arm_joint_state'], float)
        out = np.asarray(joints, float).copy()
        for i in range(len(out)):
            k = round(float(out[i]-cur[i])/(2.*math.pi))
            if k != 0:
                cand = out[i]-2.*math.pi*k
                if abs(cand) <= max(abs(out[i]), math.pi)+1e-9:
                    out[i] = cand
        return out
    except Exception as error:
        record_error(ctx, 'wrap_near', error)
        return joints


def lid_frame(geo, theta_deg, r=PINCH_R, inset=LID_INSET, alpha_deg=25.):
    r = FRONT_R if r is None else r
    inset = FRONT_INSET if inset is None else inset
    th = math.radians(theta_deg)
    al = math.radians(alpha_deg)
    R = rot_z(geo['yaw'])
    centre = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2, 0.])
    hinge_corner = centre+R @ np.array([LAPTOP_HALF_W-inset, LAPTOP_DEPTH/2, 0.])
    hinge_corner[2] = geo.get('hinge_z', HINGE_Z)
    d = R @ np.array([0., -math.cos(th), math.sin(th)])
    n = R @ np.array([0., math.sin(th), math.cos(th)])
    p = hinge_corner+r*d
    x_axis = R @ np.array([-math.cos(al), math.sin(al), 0.])
    q = quat_from_axes(x_axis, n)
    return p, q


def front_frame(geo, theta_deg, alpha_deg, r=None, inset=None):
    """Compute the pinch TCP, orientation, and finger axis at the given lid angle.
    Finger yaw is measured in the lid plane from the negative x direction toward the hinge."""
    r = FRONT_R if r is None else r
    inset = FRONT_INSET if inset is None else inset
    th = math.radians(theta_deg)
    al = math.radians(alpha_deg)
    R = rot_z(geo['yaw'])
    centre = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2, 0.])
    hinge_corner = centre+R @ np.array([LAPTOP_HALF_W-inset, LAPTOP_DEPTH/2, 0.])
    hinge_corner[2] = geo.get('hinge_z', HINGE_Z)
    d = R @ np.array([0., -math.cos(th), math.sin(th)])
    n = R @ np.array([0., math.sin(th), math.cos(th)])
    x_axis = -math.cos(al)*(R @ np.array([1., 0., 0.]))-math.sin(al)*d
    p = hinge_corner+r*d
    return p, quat_from_axes(x_axis, n), x_axis


def front_arc_end_deg(r=None):
    r = FRONT_R if r is None else r
    return math.degrees(math.asin(float(np.clip(FRONT_END_DZ/r, 0., 1.))))


def front_arc_angles(start_angle, knots=None):
    """Lid angles of the arc waypoints (start .. arc end, <= FRONT_ARC_STEP apart)."""
    end = front_arc_end_deg()
    n = max(2, int(math.ceil((float(start_angle)-end)/FRONT_ARC_STEP)))
    return [float(a) for a in np.linspace(float(start_angle), end, n+1)]


def front_alpha(theta, knots):
    ks = sorted(knots)
    return float(np.interp(theta, [t for t, _ in ks], [a for _, a in ks]))


def front_variants(geo, start_angle, variants=FRONT_VARIANTS):
    out = []
    for label, knots in variants:
        angles = front_arc_angles(start_angle, knots)
        p0, q0, x0 = front_frame(geo, angles[0], front_alpha(angles[0], knots))
        pre = p0-FRONT_PRE*x0
        poses = [(pre-0.03*x0+[0., 0., FRONT_PRE_UP], q0), (pre, q0), (p0, q0)]
        for theta in angles[1:]:
            p, q, _ = front_frame(geo, theta, front_alpha(theta, knots))
            poses.append((p, q))
        out.append((label, poses))
    return out


def front_select(ctx, arm, variants):
    """Find a continuous IK path through the arc waypoints and midpoints.
    Prefer the first path meeting the joint-5 margin, then the path with the largest margin."""
    kin = ctx.kinematics
    best = None
    rec = []
    for label, poses in variants:
        try:
            joints, ok, failures = branch_plan(ctx, arm, poses)
            q = np.asarray(joints, float)
            j5 = abs(float(q[4]))
            for (pa, qa), (pb, qb) in zip(poses[2:-1], poses[3:]):
                a = np.r_[np.asarray(pa, float), np.asarray(qa, float)]
                b = np.r_[np.asarray(pb, float), np.asarray(qb, float)]
                for f in (0.5, 1.0):
                    wp = interpolate_pose(a, b, f)
                    r = kin.solve(arm, tcp_to_link(wp[:3], wp[3:]), current_joints=q, position_tol=.002,
                                  rotation_tol=.02, max_starts=3, max_nfev=120, max_joint_step=3.*PATH_JOINT_STEP)
                    q = np.asarray(r['joint_value'], float)
                    j5 = min(j5, abs(float(q[4])))
        except Exception as error:
            ctx.memory.setdefault('branch_errors', []).append(str(label)+': '+repr(error)[:200])
            continue
        rec.append([label, round(j5, 3), int(failures)])
        if j5 >= FRONT_J5_MIN:
            best = (label, poses, joints, ok, j5)
            break
        if best is None or j5 > best[4]:
            best = (label, poses, joints, ok, j5)
    ctx.memory['front_select'] = rec
    if best is None:
        return best_branch(ctx, arm, variants)
    return best[:4]


def ramp_grip_move(ctx, arm, p, q, g_from, g_to, duration):
    """ctx.move with the gripper command ramped g_from -> g_to over the move (jaw opening tracks the TCP rise)."""
    k = 0
    g = float(g_from)
    for action in ctx.move(arm, p, q, g_to, duration):
        k += 1
        g = float(g_from+(g_to-g_from)*min(1., k/float(max(1, duration))))
        ctx.gripper_targets[arm] = g
        action = dict(action)
        action[arm+'_ee_joint_state'] = np.array([g])
        yield action
    ctx.gripper_targets[arm] = float(g_to)


def close_lid(ctx, geo):
    arm = 'right'
    start_angle = geo.get('lid_angle', ARC_START_DEG)
    variants = front_variants(geo, start_angle)
    alpha, poses, joints0, ok = front_select(ctx, arm, variants)
    ctx.memory['lid_plan'] = dict(alpha=alpha, branch_ok=ok, rev=FRONT7_REV, end_deg=round(front_arc_end_deg(), 2))
    ctx.stage = 'lid_approach'
    if joints0 is not None:
        yield from joint_move(ctx, arm, joints0, 1.0, 20)
    else:
        yield from ctx.move(arm, poses[0][0], poses[0][1], 1.0, 20)
    yield from ctx.move(arm, poses[1][0], poses[1][1], 1.0, 9)
    ctx.stage = 'lid_insert'
    yield from ctx.move(arm, poses[2][0], poses[2][1], 1.0, 12)
    ctx.stage = 'lid_close_jaws'
    yield from ctx.grip(arm, 0.0, duration=11)
    yield from ctx.hold(3)
    ctx.stage = 'lid_arc'
    for p, q in poses[3:]:
        try:
            yield from ctx.move(arm, p, q, 0.0, FRONT_ARC_FRAMES)
        except Exception as error:
            ctx.memory.setdefault('arc_errors', []).append(repr(error)[:200])
    yield from ctx.hold(4)
    ctx.stage = 'lid_hold_for_push'
    p_end, q_end = poses[-1]
    ctx.memory['lid_hold'] = dict(position=np.asarray(p_end).tolist(), quaternion=np.asarray(q_end).tolist())
    try:
        meas = np.asarray(ctx.tcp(arm), float)
        ctx.memory['lid_hold']['measured'] = meas.round(4).tolist()
        ctx.memory['lid_hold']['err_mm'] = ((meas-np.asarray(p_end, float))*1000.).round(1).tolist()
    except Exception as error:
        record_error(ctx, 'lid_hold_measure', error)


# ----------------------------------------------------------------------------- push (+x, left arm)
def push_plans(ctx, geo):
    R = rot_z(geo['yaw'])
    centre = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2, 0.])
    out = R @ np.array([1., 0., 0.])
    fwd = R @ np.array([0., 1., 0.])
    plans = []
    delta_x = (geo['stand_x']+STAND_HALF_X+PUSH_OVERHANG)-(geo['x_c']+LAPTOP_HALF_W)
    delta_x = float(np.clip(delta_x, 0.07, 0.17))
    start = centre+R @ np.array([-LAPTOP_HALF_W-0.030, 0., 0.])
    start[2] = 0.865
    end = start+(delta_x+0.030)*out
    radial = centre[:2]-np.array([-0.30, -0.45])
    radial /= np.linalg.norm(radial)
    for tilt in (45., 60., 35.):
        t = math.radians(tilt)
        q = quat_from_axes(np.r_[radial*math.cos(t), -math.sin(t)], np.r_[-radial[1], radial[0], 0.])
        inclined_start = start.copy()
        inclined_start[2] = 0.857
        inclined_end = end.copy()
        inclined_end[2] = 0.857
        plans.append(dict(mode='x', arm='left', tilt=tilt, q=q, start=inclined_start, end=inclined_end,
                          delta=delta_x, shift=(delta_x*out).tolist(), back=GRASP_BACK))
    for tilt in (0., 12., 25.):
        t = math.radians(tilt)
        x_axis = R @ np.array([math.cos(t), 0., -math.sin(t)])
        q = quat_from_axes(x_axis, fwd)
        plans.append(dict(mode='x', arm='left', tilt=tilt, q=q, start=start, end=end, delta=delta_x,
                          shift=(delta_x*out).tolist(), back=GRASP_BACK))
    return plans


def push_laptop(ctx, geo):
    plans = push_plans(ctx, geo)
    chosen = None
    for plan in plans:
        arm, q = plan['arm'], plan['q']
        if (reachable(ctx, arm, plan['start']+[0., 0., 0.08], q) and reachable(ctx, arm, plan['start'], q)
                and reachable(ctx, arm, plan['end'], q)):
            chosen = plan
            break
    prechecked = chosen is not None
    if chosen is None:
        chosen = plans[0]
    arm, q, start, end = chosen['arm'], chosen['q'], chosen['start'], chosen['end']
    geo['grasp_back'] = float(chosen['back'])
    ctx.memory['push'] = dict(arm=arm, mode=chosen['mode'], tilt=chosen['tilt'], delta=chosen['delta'],
                              start=start.tolist(), end=end.tolist(), prechecked=prechecked)
    grip = 0.0
    ctx.stage = 'push_approach_'+arm
    yield from ctx.grip(arm, grip, duration=4)
    label, poses, joints0, ok = best_branch(ctx, arm, [('push', [(start+[0., 0., 0.10], q), (start, q), (end, q)])])
    ctx.memory['push']['branch_ok'] = ok
    if joints0 is not None:
        yield from joint_move(ctx, arm, joints0, grip, 16)
    else:
        yield from ctx.move(arm, start+[0., 0., 0.10], q, grip, 16)
    yield from ctx.move(arm, start, q, grip, 10)
    yield from ctx.hold(2)
    ctx.stage = 'push_slide'
    lid_hold = ctx.memory.get('lid_hold')
    shift = np.asarray(chosen['shift'], float)
    for fraction in (0.33, 0.66, 1.0):
        pusher = start+(end-start)*fraction
        if lid_hold is not None:
            lid_p = np.asarray(lid_hold['position'])+shift*fraction
            yield from ctx.move_both(pusher, lid_p, q, lid_hold['quaternion'], 0.0, 0.0, 16)
        else:
            yield from ctx.move(arm, pusher, q, grip, 16)
        yield from ctx.hold(2)
    yield from ctx.hold(2)
    ctx.stage = 'push_retreat'
    # The left pusher holds the lid shut from before the right jaws open
    # until the side pinch clamps both plates.
    lp = None
    if lid_hold is not None:
        try:
            lp = lpress_plan(ctx, geo, chosen, start, end)
        except Exception as error:
            record_error(ctx, 'lpress_plan', error)
            lp = None
    if lp is None:
        yield from ctx.move(arm, end+[0., 0., 0.02]-(end-start)*0.18, q, grip, 8)
        yield from ctx.move(arm, end+[0., 0., 0.12], q, grip, 9)
        yield from ctx.home(arm, duration=16, grip=1.0)
    else:
        yield from lpress_approach(ctx, lp)
        still_snap(ctx, 'touch')
    geo['x_c'] = float(geo['x_c']+shift[0])
    geo['hinge_y'] = float(geo['hinge_y']+shift[1])
    ctx.memory['geo_after_push_cmd'] = dict(x_c=geo['x_c'], hinge_y=geo['hinge_y'])
    if lid_hold is not None:
        ctx.stage = 'lid_release_overhang'
        p = np.asarray(lid_hold['position'], float)+shift
        q_lid = np.asarray(lid_hold['quaternion'], float)
        axes = Rotation.from_quat([q_lid[1], q_lid[2], q_lid[3], q_lid[0]]).as_matrix()
        tool_x, normal = axes[:, 0], axes[:, 1]
        try:
            ctx.memory['lid_release_pre'] = dict(measured=np.asarray(ctx.tcp('right'), float).round(4).tolist(),
                                                 commanded=np.asarray(p, float).round(4).tolist())
        except Exception as error:
            record_error(ctx, 'lid_release_measure', error)
        base = p+FRONT_OPEN_RISE*normal
        yield from ramp_grip_move(ctx, 'right', base, q_lid, 0.0, FRONT_OPEN_GRIP, FRONT_OPEN_FRAMES)
        yield from ctx.hold(RELEASE_SETTLE)
        if STILL_MOTION:
            yield from still_release(ctx, base, q_lid, tool_x, normal)
            return
        ctx.stage = 'lid_release_withdraw'
        yield from still_staged(ctx, ctx.move('right', base-FRONT_WITHDRAW*tool_x, q_lid, FRONT_OPEN_GRIP,
                                              FRONT_WITHDRAW_FRAMES), FRONT_WITHDRAW_FRAMES//2, 'lid_release_withdraw_b')
        ctx.stage = 'lid_release_clear'
        lpress_down(ctx)
        yield from ctx.move('right', base-(FRONT_WITHDRAW+0.02)*tool_x+[0., 0., 0.08], q_lid, 1.0, 8)


def measure_after_push(ctx, geo):
    """SAM-free re-measure of the closed, pushed laptop (bright low-saturation blob + outline fit)."""
    image = head_image(ctx)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    bright = (hsv[..., 1] < 45) & (hsv[..., 2] > 145)
    cx = geo['x_c']
    cy = geo['hinge_y']-LAPTOP_DEPTH/2
    wx, wf, wh = AFTER_PUSH_ROI
    roi = roi_mask(ctx, 0.856, (cx-wx, cx+wx), (cy-wf, cy+wh))
    cand = bright & roi
    try:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (AFTER_PUSH_OPEN, AFTER_PUSH_OPEN))
        cand = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
    except Exception as error:
        record_error(ctx, 'after_push_open', error)
    mask = largest_component(cand)
    source = 'bright'
    if mask is None or mask.sum() < 1200:
        mask = None
        try:
            props = sam3(ctx, 'laptop')
            item, _ = pick_proposal(ctx, props, 0.856, (cx-wx, cx+wx), (cy-wf, cy+wh), 1200,
                                    max_pixels=40000, prefer=(cx, cy))
            if item is not None:
                mask = np.asarray(item['mask'], bool)
                source = 'sam'
        except Exception as error:
            record_error(ctx, 'after_push_sam', error)
    if mask is None:
        ctx.memory['after_push'] = dict(status='no_mask')
        return
    result = fit_laptop_mask(ctx, mask, (geo['x_c'], geo['hinge_y']), flat_geo=geo)
    result['pixels'] = int(mask.sum())
    result['source'] = source
    ok = (result['fit_error_px'] < AFTER_PUSH_FIT_PX and -AFTER_PUSH_SHORT_MAX < result['x']-geo['x_c'] < 0.04 and
          abs(result['hinge_y']-geo['hinge_y']) < 0.04 and abs(result['yaw']-geo['yaw']) < 0.30)
    result['accepted'] = bool(ok)
    ctx.memory['after_push'] = result
    if ok:
        geo['x_c'] = result['x']
        geo['hinge_y'] = min(result['hinge_y'], geo['hinge_y']+AFTER_PUSH_BACK_MAX)
        geo['yaw'] = result['yaw']


# ----------------------------------------------------------------------------- pinch, hinge-up, in-hand measure, insert
def plane_points(ctx, pixels, normal, offset):
    pts = []
    for u, v in pixels:
        try:
            a = project(ctx, u, v, 0.80)
            b = project(ctx, u, v, 1.10)
        except Exception:
            continue
        r = b-a
        den = float(np.dot(normal, r))
        if abs(den) < 1e-6:
            continue
        pts.append(a+(offset-float(np.dot(normal, a)))/den*r)
    return np.asarray(pts)


def inhand_fit(ctx, mask, normal, offset, tcp, slot):
    """Fit a minimum-area rectangle to the mask outline in the jaw plane (s, h)."""
    contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)[:, 0, :]
    contour = contour[::max(1, len(contour)//240)]
    pts = plane_points(ctx, contour, normal, offset)
    if len(pts) < 20:
        return None
    sh = np.column_stack([(pts-tcp) @ slot, pts[:, 2]-tcp[2]])
    low = sh[int(np.argmin(sh[:, 1]))]
    rect = cv2.minAreaRect((sh*1000.).astype(np.float32))
    box = cv2.boxPoints(rect)/1000.
    edges = []
    for i in range(4):
        a, b = box[i], box[(i+1) % 4]
        edges.append((float(np.linalg.norm(b-a)), a, b))
    edges.sort(key=lambda e: -e[0])
    short_len = edges[2][0]
    front = max(edges[:2], key=lambda e: float(np.linalg.norm(0.5*(e[1]+e[2]))))
    long_len = front[0]
    e1, e2 = front[1], front[2]
    lo, hi = (e1, e2) if e1[1] <= e2[1] else (e2, e1)
    tilt = math.degrees(math.atan2(float(hi[1]-lo[1]), max(1e-6, abs(float(hi[0]-lo[0])))))
    sigma = 1. if hi[0] >= lo[0] else -1.
    centre_rect = box.mean(axis=0)
    along = (hi-lo)/max(1e-6, float(np.linalg.norm(hi-lo)))
    inward = centre_rect-0.5*(e1+e2)
    inward = inward/max(1e-6, float(np.linalg.norm(inward)))
    if long_len > INHAND_BIG_LONG:
        # oversized outline (finger / shadow included): the lowest outline point is still the low corner
        lo_true = low+0.008*along+0.003*inward
        fc_true = lo_true+LAPTOP_HALF_W*along
        hi_true = lo_true+2.*LAPTOP_HALF_W*along
        anchor = 'lowest'
    else:
        # true-size rectangle (mask outline is inflated by the visible thickness): shrink about the rect centre
        fc_true = centre_rect-0.5*LAPTOP_DEPTH*inward
        lo_true = fc_true-LAPTOP_HALF_W*along
        hi_true = fc_true+LAPTOP_HALF_W*along
        anchor = 'rect'
    centre = 0.5*(e1+e2)
    size_err = abs(long_len-INHAND_SIZE[0])/0.02+abs(short_len-INHAND_SIZE[1])/0.012
    plausible = (INHAND_LONG[0] <= long_len <= INHAND_LONG[1] and INHAND_SHORT[0] <= short_len <= INHAND_SHORT[1] and
                 INHAND_LOW_H[0] <= low[1] <= INHAND_LOW_H[1] and -0.12 <= centre[0] <= 0.24 and 20. <= tilt <= 80.)
    return dict(rect_dims=[long_len, short_len], box=box.tolist(), low_corner_raw=lo.tolist(),
                high_corner=hi_true.tolist(), front_centre_raw=centre.tolist(), tilt_deg=tilt, sigma=sigma,
                low_corner=lo_true.tolist(), front_centre=fc_true.tolist(), rect_centre=centre_rect.tolist(),
                along=along.tolist(), lowest_point=low.tolist(), size_err=size_err, plausible=bool(plausible),
                anchor=anchor)


def inhand_measure(ctx, slot, commanded):
    """Measure the laptop outline in the jaw plane relative to the TCP.
    Fit the SAM proposals in the hanging window and choose the plausible fit closest to the laptop size."""
    up = np.array([0., 0., 1.])
    normal = np.cross(up, slot)
    normal /= np.linalg.norm(normal)
    tcp = np.asarray(ctx.tcp('right'), float)
    cam = np.array([0., -0.41, 1.308])
    face = 0.005 if float(np.dot(normal, cam-tcp)) > 0 else -0.005
    offset = float(np.dot(normal, tcp))+face
    info = dict(tcp=tcp.tolist(), commanded=np.asarray(commanded).tolist(), status='none')
    props = sam3(ctx, 'laptop')
    fits = []
    for index, item in enumerate(props[:60]):
        if not (500 <= item['pixels'] <= 60000):
            continue
        mask = np.asarray(item['mask'], bool)
        vs, us = np.nonzero(mask)
        c = plane_points(ctx, [(us.mean(), vs.mean())], normal, offset)
        if len(c) == 0:
            continue
        s = float(np.dot(c[0]-tcp, slot))
        h = float(c[0][2]-tcp[2])
        if not (INHAND_S[0] <= s <= INHAND_S[1] and INHAND_H[0] <= h <= INHAND_H[1]):
            continue
        try:
            fit = inhand_fit(ctx, mask, normal, offset, tcp, slot)
        except Exception as error:
            record_error(ctx, 'inhand_fit', error)
            fit = None
        if fit is None:
            continue
        fit.update(index=index, centroid_sh=[s, h], pixels=int(item['pixels']), score=float(item['sam3_score']))
        fits.append(fit)
    info['candidates'] = [[f['index'], f['pixels'], round(f['score'], 3), round(f['rect_dims'][0], 3),
                           round(f['rect_dims'][1], 3), round(f['tilt_deg'], 1), int(f['plausible'])] for f in fits]
    if not fits:
        info['status'] = 'no_mask'
        return info
    good = [f for f in fits if f['plausible']]
    if good:
        chosen = min(good, key=lambda f: f['size_err']-0.3*min(1., f['pixels']/2500.))
    else:
        chosen = max(fits, key=lambda f: f['score']*min(1., f['pixels']/2500.))
    info.update(dict((k, v) for k, v in chosen.items() if k != 'plausible'))
    info['status'] = 'ok' if chosen['plausible'] else 'implausible'
    return info


def pinch_and_store(ctx, geo):
    arm = 'right'
    R = rot_z(geo['yaw'])
    edge, fwd = R[:, 0], R[:, 1]
    up = np.array([0., 0., 1.])
    centre = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2, 0.])
    back = float(geo.get('grasp_back', GRASP_BACK))
    grasp = centre+R @ np.array([LAPTOP_HALF_W-GRASP_INSET, LAPTOP_DEPTH/2-back, 0.])
    grasp[2] = CLAMSHELL_Z
    stand_edge = pinch_slab_x(geo, grasp[1])
    lip = grasp+GRASP_INSET*edge
    overhang = float(lip[0]-pinch_slab_x(geo, lip[1]))
    grasp_nominal = grasp.copy()
    clamp = max(0., stand_edge+STAND_CLEAR-float(grasp[0]))/max(float(edge[0]), 0.5)
    grasp = grasp+clamp*edge
    ctx.memory['pinch_overhang'] = dict(overhang=round(overhang, 4), clamp=round(clamp, 4))
    slot = rot_z(geo['rack_yaw'])[:, 0]
    q_flat = frame(-edge, up)
    q_pitch = frame(-edge, -fwd)
    q_up = frame(slot, np.cross(up, slot))
    rot_point = np.asarray(ROT_POINT, float)
    rack = np.r_[np.asarray(geo['rack'], float), 0.]
    front_ds = LAPTOP_HALF_W-GRASP_INSET
    front_dz = LAPTOP_DEPTH-back
    measure_p = rack+MEASURE_SPAN*slot+[0., 0., MEASURE_Z]
    seat_nominal = rack-front_ds*slot+[0., 0., FRONT_Z+front_dz]
    chain = [(grasp+APPROACH_OUT*edge+[0., 0., 0.07], q_flat), (grasp+APPROACH_OUT*edge, q_flat), (grasp, q_flat),
             (grasp+[0., 0., 0.11], q_flat), (rot_point, q_flat), (rot_point, q_pitch), (rot_point, q_up),
             (measure_p, q_up), (seat_nominal, q_up)]
    label, poses, joints0, ok = best_branch(ctx, arm, [('store', chain)])
    joints0 = wrap_near(ctx, arm, joints0)
    yaw_deg = math.degrees(math.acos(float(np.clip(np.dot(-edge, slot), -1., 1.))))
    # Keep the yaw speed constant as the required rotation changes.
    yaw_frames = int(round(max(40., yaw_deg/YAW_DEG_PER_FRAME)))
    ctx.memory['store_plan'] = dict(branch_ok=ok, grasp=grasp.tolist(), slot=slot.tolist(),
                                    yaw_deg=round(yaw_deg, 1), yaw_frames=yaw_frames)
    mark(ctx, 'pinch')
    ctx.stage = 'pinch_approach'
    d12_pull = bool((ctx.memory.get('after_push') or {}).get('accepted')) and overhang < PULL_BELOW
    d12 = descent12_setup(ctx, arm, chain, grasp, edge, fwd, stand_edge, q_flat, joints0, d12_pull)
    yield from descent12_reach(ctx, arm, d12)
    grasp, q_g = d12['grasp'], d12['q']

    def jaw_width():
        try:
            return float(np.asarray(ctx.state['right_ee_joint_state'], float).ravel()[0])
        except Exception as error:
            record_error(ctx, 'pinch_width', error)
            return 1.0

    accepted = bool((ctx.memory.get('after_push') or {}).get('accepted'))
    if accepted and overhang < PULL_BELOW:
        pull = float(np.clip(PULL_TO-overhang, 0.02, PULL_MAX))
        ctx.stage = 'pinch_pull'
        yield from ctx.move(arm, grasp, q_g, 1.0, 10)
        yield from ctx.hold(PINCH_SETTLE)
        yield from ctx.grip(arm, 0.0, duration=14)
        yield from ctx.hold(3)
        width = jaw_width()
        ctx.memory['pull'] = dict(dist=round(pull, 4), width=round(width, 4))
        if width >= REGRASP_WIDTH:
            yield from ctx.move(arm, grasp+pull*edge+[0., 0., 0.003], q_g, 0.0, 16)
            grasp = grasp_nominal+pull*edge
            grasp = grasp+max(0., stand_edge+STAND_CLEAR-float(grasp[0]))/max(float(edge[0]), 0.5)*edge
        yield from ctx.grip(arm, 1.0, duration=8)
        yield from ctx.hold(2)
        ctx.stage = 'pinch_approach'
        d12['grasp'] = grasp
    yield from descent12_in(ctx, arm, d12)
    grasp, q_g = d12['grasp'], d12['q']
    ctx.stage = 'pinch_close'
    yield from ctx.grip(arm, 0.0, duration=16)
    yield from ctx.hold(4)
    ctx.memory['pinch_width'] = round(jaw_width(), 4)
    if pinch13_on('repinch'):
        rp13 = yield from pinch13_repinch(ctx, geo, grasp, q_g, jaw_width)
        if rp13 is not None:
            grasp, q_g, edge, fwd = rp13
            q_pitch = frame(-edge, -fwd)
            yaw_deg = math.degrees(math.acos(float(np.clip(np.dot(-edge, slot), -1., 1.))))
            yaw_frames = int(round(max(40., yaw_deg/YAW_DEG_PER_FRAME)))
    carry10_rack_sample(ctx, 'close')
    ctx.stage = 'pinch_lift'
    yield from ctx.move(arm, grasp+[0., 0., 0.11], q_g, 0.0, 18)
    carry10_rack_sample(ctx, 'lift')
    update = carry10_rack_update(ctx, geo, edge)
    if update is not None:
        slot, q_up, rack, measure_p, seat_nominal, yaw_frames = update
    ctx.stage = 'carry_to_rotate'
    yield from ctx.move(arm, rot_point, q_g, 0.0, 18)
    mark(ctx, 'rotate')
    ctx.stage = 'hinge_up_pitch'
    yield from ctx.move(arm, rot_point, q_pitch, 0.0, 40)
    yield from ctx.hold(PITCH_SETTLE)
    ctx.stage = 'hinge_up_yaw'
    yield from ctx.move(arm, rot_point, q_up, 0.0, yaw_frames)
    ctx.stage = 'to_measure_pose'
    yield from ctx.move(arm, measure_p, q_up, 0.0, MEASURE_FRAMES)
    yield from ctx.hold(6)
    mark(ctx, 'inhand_measure')
    ctx.stage = 'inhand_measure'
    info = dict(status='error')
    try:
        info = inhand_measure(ctx, slot, measure_p)
    except Exception as error:
        record_error(ctx, 'inhand_measure', error)
    info = store13_inhand(ctx, info, 'first')
    info = yield from carry10_inhand_retry(ctx, slot, measure_p, info)
    path = dict(mode='nominal', poses=[(seat_nominal+[0., 0., 0.06], 16), (seat_nominal+[0., 0., -0.01], 16)])
    try:
        path = insertion_path(ctx, geo, info, slot, q_up, seat_nominal)
    except Exception as error:
        record_error(ctx, 'insertion_path', error)
    ctx.memory['inhand'] = info
    ctx.memory['insert_plan'] = dict((k, v) for k, v in path.items() if k != 'poses')
    ctx.memory['insert_plan']['waypoints'] = [[round(float(x), 4) for x in p] for p, _ in path['poses']]
    stages = path.get('stages') or ['insert_above']+['insert_lower']*(len(path['poses'])-1)
    for (p, duration), stage in zip(path['poses'], stages):
        ctx.stage = stage
        yield from ctx.move(arm, np.asarray(p, float), q_up, 0.0, duration)
        if STORE13.get('arc') and stage == 'pivot_level':
            lowered = yield from store13_arc(ctx, geo, path, slot, q_up)
            if lowered:
                break
    yield from ctx.hold(3)
    try:
        ctx.memory['pre_release_tcp'] = np.asarray(ctx.tcp('right'), float).tolist()
    except Exception:
        pass
    mark(ctx, 'cage_release')
    ctx.stage = 'cage_release'
    yield from ctx.grip(arm, 1.0, duration=3)
    yield from ctx.hold(CAGE_HOLD)
    ctx.stage = 'release_retreat'
    last = np.asarray(path['poses'][-1][0], float)
    yield from ctx.move(arm, last+[0., 0., 0.10], q_up, 1.0, 10)
    try:
        ctx.memory['post_release_tcp'] = np.asarray(ctx.tcp('right'), float).tolist()
    except Exception:
        pass


def rot2(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


def insertion_path(ctx, geo, info, slot, q_up, seat_nominal):
    """Put its low front corner on the slot floor at rack +- PIVOT_SPAN, then move the TCP along the arc that rotates
    the laptop about that corner until the front edge is level on the slot floor (corner friction + support make
    the laptop slip back in the jaws).
    """
    rack = np.r_[np.asarray(geo['rack'], float), 0.]
    up = np.array([0., 0., 1.])

    def world(s, h, base):
        return base+s*slot+h*up

    info = store13_inhand(ctx, info, 'plan')
    source = 'measured'
    if info.get('status') != 'ok':
        # Fall back to the model outline at the prior or lowest-point tilt.
        try:
            info = store13_prior(geo, info) or prior_inhand(geo, info)
            source = info['source']
        except Exception as error:
            record_error(ctx, 'prior_inhand', error)
            poses = [(seat_nominal+[0., 0., 0.06], 16), (seat_nominal+[0., 0., -0.01], 16)]
            return dict(mode='nominal', poses=poses)
    lo = np.asarray(info['low_corner'], float)
    hi = np.asarray(info['high_corner'], float)
    fc = np.asarray(info['front_centre'], float)
    tilt = float(info['tilt_deg'])
    sigma = float(info['sigma'])
    if tilt < LEVEL_TILT_DEG:
        target = world(-fc[0], FRONT_Z-fc[1], rack)
        return dict(mode='level', tilt=tilt, poses=[(target+[0., 0., 0.05], 16), (target+[0., 0., -0.004], 14)])
    beta = math.atan2(float(hi[1]-lo[1]), float(hi[0]-lo[0]))
    goal = 0. if sigma > 0 else math.pi
    alpha = (goal-beta+math.pi) % (2*math.pi)-math.pi
    high = tilt >= HIGH_TILT_DEG or tilt < LOW_TILT_DEG
    steps = HIGH_LEVEL_STEPS if high else LEVEL_STEPS
    frames = HIGH_LEVEL_FRAMES if high else LEVEL_FRAMES
    press0, press1 = (HIGH_PRESS0, HIGH_PRESS1) if high else (PRESS0, PRESS1)
    # Overshoot level and return to it to accommodate an underestimated tilt.
    # Reserve enough steps for release and retreat.
    sweep = []
    if alpha != 0.:
        over = alpha+math.copysign(math.radians(OVERSHOOT_DEG), alpha)
        sweep = [alpha+(over-alpha)*j/OVERSHOOT_STEPS for j in range(1, OVERSHOOT_STEPS+1)]
        sweep += sweep[-2::-1]+[alpha]
    best = None
    spans = (PIVOT_SPAN, PIVOT_SPAN-0.015, PIVOT_SPAN-0.030, PIVOT_SPAN+0.010) if source == 'measured' else \
        (PRIOR_SPAN, PIVOT_SPAN, PRIOR_SPAN-0.015, PIVOT_SPAN+0.010)
    for span in spans:
        corner = world(-sigma*span, PIVOT_Z, rack)
        rel0 = -lo
        poses = [(corner+rel0[0]*slot+(rel0[1]+0.035)*up, 14),
                 (corner+rel0[0]*slot+rel0[1]*up, 10)]
        if high:
            poses.append((corner+rel0[0]*slot+(rel0[1]-press0)*up, 6))
        for k in range(1, steps+1):
            t = k/float(steps)
            rel = rot2(alpha*t) @ rel0
            press = -(press0+press1*t)
            poses.append((corner+rel[0]*slot+(rel[1]+press)*up, frames))
        bad = sum(0 if reachable(ctx, 'right', p, q_up) else 1 for p, _ in poses)
        if best is None or bad < best[0]:
            best = (bad, span, poses, corner, rel0)
        if bad == 0:
            break
    bad, span, poses, corner, rel0 = best
    stages = ['pivot_above', 'pivot_touch']+(['pivot_preload'] if high else [])+['pivot_level']*steps
    budget = STEP_LIMIT-int(ctx.steps)-sum(d for _, d in poses)-3-3-CAGE_HOLD-10
    swept = 0
    if sweep and budget >= len(sweep)*OVERSHOOT_FRAMES:
        press = -(press0+press1)
        for angle in sweep:
            rel = rot2(angle) @ rel0
            point = corner+rel[0]*slot+(rel[1]+press)*up
            if reachable(ctx, 'right', point, q_up):
                poses.append((point, OVERSHOOT_FRAMES))
                stages.append('pivot_sweep')
                swept += 1
    return dict(mode='pivot', source=source, high=high, tilt=tilt, sigma=sigma, alpha_deg=math.degrees(alpha),
                span=span, unreachable=bad, lo=lo.tolist(), poses=poses, stages=stages, swept=swept,
                budget=budget)


def prior_inhand(geo, info):
    """Model outline in the (s, h) jaw frame (sigma=-1: the swung laptop hangs its far front corner lowest) at
    the tilt implied by the measured lowest point's s, else at PRIOR_TILT_DEG."""
    back = float(geo.get('grasp_back', GRASP_BACK))
    far = np.array([2.*LAPTOP_HALF_W-GRASP_INSET, -(LAPTOP_DEPTH-back)])
    near = np.array([-GRASP_INSET, -(LAPTOP_DEPTH-back)])

    def swing(v, th):
        c, s = math.cos(th), math.sin(th)
        return np.array([v[0]*c+v[1]*s, -v[0]*s+v[1]*c])

    tilt = PRIOR_TILT_DEG
    source = 'prior'
    low = info.get('lowest_point')
    if low is not None and INHAND_LOW_H[0] <= float(low[1]) <= -0.17:
        grid = np.arange(30., 70.01, 0.5)
        err = [abs(float(swing(far, math.radians(t))[0])-(float(low[0])-0.010)) for t in grid]
        k = int(np.argmin(err))
        if err[k] < 0.01:
            tilt = float(grid[k])
            source = 'lowest_s'
    th = math.radians(tilt)
    # Offset the model outline by PRIOR_DH in the jaw frame.
    lo = swing(far, th)+np.array([0., PRIOR_DH])
    hi = swing(near, th)+np.array([0., PRIOR_DH])
    dz = 0.
    if source == 'lowest_s':
        dz = float(np.clip(float(low[1])+0.004-lo[1], -0.02, 0.02))
    lo = lo+np.array([0., dz])
    hi = hi+np.array([0., dz])
    fc = 0.5*(lo+hi)
    return dict(status='ok', low_corner=lo.tolist(), high_corner=hi.tolist(), front_centre=fc.tolist(),
                tilt_deg=tilt, sigma=-1., source=source, dz=dz)


# ----------------------------------------------------------------------------- program
def _safe(ctx, name, generator):
    try:
        yield from generator
        ctx.memory.setdefault('stages_ok', []).append(name)
    except Exception as error:
        ctx.memory.setdefault('stage_errors', []).append(dict(stage=name, error=repr(error)[:300],
                                                             trace=traceback.format_exc()[-800:]))


def finish(ctx):
    ctx.stage = 'done'
    mark(ctx, 'done')
    yield from hs_retry_drain(ctx)
    try:
        yield from ctx.home(duration=24, grip=1.)
    except Exception as error:
        record_error(ctx, 'home', error)
        start = {a: np.asarray(ctx.state[a+'_arm_joint_state'], float).copy() for a in ARMS}
        for a in ARMS:
            ctx.gripper_targets[a] = 1.
        for i in range(24):
            t = (i+1)/24
            s = t*t*(3.-2.*t)
            joints = {a: start[a]+s*(np.asarray(ctx.initial_state[a+'_arm_joint_state'])-start[a]) for a in ARMS}
            ctx.joint_targets = joints
            yield _joint_action(joints, ctx.gripper_targets)
    for a in ARMS:
        ctx.gripper_targets[a] = 1.
    yield from guarded(ctx, 'done_hold', ctx.hold(6))


# ----------------------------------------------------------------------------- budget and retry
class DeferHome:
    """home(arm) for an arm listed in ctx._tempo['defer'] does not block: it registers a joint-space overlay that
    tempo_funnel() plays on that arm while the program keeps commanding the other arm."""

    def home(self, arm=None, duration=35, grip=1., motion_profile=None):
        t = getattr(self, '_tempo', None)
        if arm is not None and t is not None and arm in t['defer']:
            self.gripper_targets[arm] = float(grip)
            t['overlay'][arm] = dict(start=np.asarray(self.joint_targets[arm], float).copy(),
                                     end=np.asarray(self.initial_state[arm+'_arm_joint_state'], float).copy(),
                                     frames=max(1, int(duration)), k=0)
            t['lock'].pop(arm, None)
            mark(self, 'defer_home_'+arm)
            return
        yield from super().home(arm, duration, grip, motion_profile)


class TempoCage(DeferHome, CageContext):
    pass


class TempoHook(DeferHome, HookContext):
    pass


def tempo_state(ctx):
    t = getattr(ctx, '_tempo', None)
    if t is None:
        t = dict(defer=set(), overlay={}, lock={}, retried=False)
        ctx._tempo = t
    return t


def apply_overlay(ctx, action):
    """Play deferred homes (overlay) and keep finished ones locked at the home joints."""
    t = tempo_state(ctx)
    for arm in ARMS:
        key = arm+'_arm_joint_state'
        ov = t['overlay'].get(arm)
        if ov is not None:
            ov['k'] += 1
            f = min(1., ov['k']/float(ov['frames']))
            s = f*f*(3.-2.*f)
            q = ov['start']+s*(ov['end']-ov['start'])
            if ov['k'] >= ov['frames']:
                t['lock'][arm] = ov['end'].copy()
                t['overlay'][arm] = None
        elif arm in t['lock']:
            q = t['lock'][arm]
        else:
            continue
        action[key] = np.asarray(q, float).copy()
        ctx.joint_targets[arm] = np.asarray(q, float).copy()
    return action


def flush_overlay(ctx, arm, limit=60):
    t = tempo_state(ctx)
    n = 0
    while t['overlay'].get(arm) is not None and n < limit:
        n += 1
        yield ctx.hold_action()


def release_lock(ctx, arm):
    t = tempo_state(ctx)
    t['overlay'][arm] = None
    t['lock'].pop(arm, None)
    t['defer'].discard(arm)


def headset_far(geo):
    hs = geo.get('headset')
    if hs is None or geo.get('cradle') is None:
        return False
    d = np.asarray(hs['direction'], float)
    side = np.array([d[1], -d[0]])
    p = np.asarray(hs['bridge'], float)-.012*d+HS_SIDE*side
    return bool(p[0] > HS_FAR_X)


def parallel_headset_lid(ctx, geo, start_now):
    """Left arm hangs the headset (HookContext) while the right arm closes the lid (CageContext).  Each
    generator only owns its arm's command; the other arm's columns of its actions are dropped.  The lid starts at
    step 0 for near headsets, once the headset is upright (left arm back at the stand) for far ones."""
    ref = attempt(ctx, 'hs_reference', hs_snapshot, ctx)
    ctx.memory['hs5'] = HS5_REV
    defer_left = False
    if not start_now:
        # The right arm carries a far headset to the relay before closing the lid.
        # The left arm hangs it during pinch_and_store.
        yield from guarded(ctx, 'headset_relay', headset_relay(ctx, geo))
        start_now, defer_left = True, True
    enabled = bool(ctx.memory.get('enabled'))
    owned = {a: np.asarray(ctx.joint_targets[a], float).copy() for a in ARMS}
    gens = {'left': guarded(ctx, 'hang_headset', hs13_defer_look(ctx, geo) if not defer_left and (
        (HS13_DEFER and hs13_occluded(geo.get('headset'))) or hs13_knock_risk(ctx, geo))
        else headset(ctx, geo, 'left')), 'right': None}
    classes = {'left': TempoHook, 'right': TempoCage}
    stages = {'left': 'headset', 'right': 'idle'}
    done = {'left': False, 'right': False}
    done['left'] = defer_left
    started = [False]
    info = ctx.memory.setdefault('parallel', dict(start_now=bool(start_now)))

    def step(arm):
        if enabled:
            ctx.__class__ = classes[arm]
        ctx.stage = stages[arm]
        ctx.joint_targets = {a: owned[a].copy() for a in ARMS}
        try:
            act = next(gens[arm])
        except StopIteration:
            done[arm] = True
            info[arm+'_end'] = int(ctx.steps)
            return None
        except Exception as error:
            record_error(ctx, 'parallel_'+arm, error)
            done[arm] = True
            info[arm+'_end'] = int(ctx.steps)
            return None
        stages[arm] = str(ctx.stage)
        owned[arm] = np.asarray(act[arm+'_arm_joint_state'], float).copy()
        return act

    def maybe_start():
        if started[0]:
            return
        if start_now or done['left'] or stages['left'] in PAR_FAR_TRIGGER:
            started[0] = True
            mark(ctx, 'lid')
            info['lid_start'] = int(ctx.steps)
            gens['right'] = _safe(ctx, 'lid', reclose12_close_lid(ctx, geo))

    for _ in range(700):
        maybe_start()
        act_l = None if done['left'] else step('left')
        maybe_start()
        act_r = step('right') if started[0] and not done['right'] else None
        if act_l is None and act_r is None:
            if done['left'] and done['right']:
                break
            continue
        action = {}
        for arm, src in (('left', act_l), ('right', act_r)):
            if src is not None:
                action[arm+'_arm_joint_state'] = np.asarray(src[arm+'_arm_joint_state'], float).copy()
                action[arm+'_ee_joint_state'] = np.asarray(src[arm+'_ee_joint_state'], float).copy()
            else:
                action[arm+'_arm_joint_state'] = owned[arm].copy()
                action[arm+'_ee_joint_state'] = np.array([float(ctx.gripper_targets[arm])])
        ctx.joint_targets = {a: owned[a].copy() for a in ARMS}
        if enabled:
            ctx.__class__ = TempoCage
        ctx.stage = 'P_'+stages['left']+'+'+stages['right']
        yield action
    ctx.joint_targets = {a: owned[a].copy() for a in ARMS}
    if enabled:
        ctx.__class__ = TempoCage
    if ref is not None:
        attempt(ctx, 'hs_retry_setup', hs_retry_setup, ctx, geo, ref)


# ----------------------------------------------------------------------------- far relay and re-hang retry
def hs_snapshot(ctx):
    return np.array(head_image(ctx), np.uint8, copy=True)


def relay_variants(p, d, side, tgt=None, carry=.05):
    """Right-arm relay poses of the headset() relay branch (above, pick, carry, lower)."""
    tgt = np.r_[HS_RELAY, HS_GRASP_Z] if tgt is None else np.asarray(tgt, float)
    rv = []
    for tilt_deg in (15., 30., 0.):
        tilt = math.radians(tilt_deg)
        for sign in (1., -1.):
            q = frame(np.r_[-math.sin(tilt)*side, -math.cos(tilt)], sign*np.r_[d, 0.])
            rv.append(([float(tilt_deg), float(sign)], [(p+[0., 0., .08], q), (p, q),
                                                         (tgt+[0., 0., carry], q), (tgt+[0., 0., .004], q)]))
    return rv


def hs12_edge_density(ctx, image, tgt, d):
    """Measure head-image edge density in the projected footprint of a relayed headset."""
    d = np.asarray(d, float)/np.linalg.norm(d)
    s = np.array([d[1], -d[0]])
    c = np.asarray(tgt[:2], float)-.085*d
    pts = np.array([np.r_[c+a*s+b*d, HS12_TABLE_Z] for a in (-.10, .10) for b in (-.095, .07)])
    uv = hs_pixels(ctx, pts)
    roi = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(roi, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    gray = cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120) > 0
    return float(edges[roi > 0].mean()) if roi.any() else 0.


def hs12_relay_spot(ctx, p, d, side):
    """If the default relay footprint is cluttered, choose a reachable alternative with less than half its edge density."""
    image = head_image(ctx)
    rec = ctx.memory.setdefault('hs12_relay', {})
    e0 = hs12_edge_density(ctx, image, np.r_[HS_RELAY, HS_GRASP_Z], d)
    rec['edge'] = [round(e0, 4)]
    if e0 <= HS12_EDGE_MAX:
        return None
    best = None
    for spot in HS12_RELAYS:
        t = np.r_[spot, HS_GRASP_Z]
        e = hs12_edge_density(ctx, image, t, d)
        rec['edge'].append(round(e, 4))
        if e >= .5*e0 or (best is not None and e >= best[0]):
            continue
        if any(not chain_cost(ctx, 'right', poses)[0] for _, poses in relay_variants(p, d, side, t, HS12_CARRY)):
            best = (e, t)
    if best is None:
        return None
    rec['spot'] = best[1][:2].tolist()
    return best[1]


def headset_relay(ctx, geo):
    """Use the right arm to carry a far headset to the relay, then update its measured position."""
    hs = geo.get('headset')
    if hs is None or geo.get('cradle') is None:
        return
    rec = ctx.memory.setdefault('headset_relay', {})
    mark(ctx, 'headset_relay')
    use_executor(ctx, TempoHook)
    d = np.asarray(hs['direction'], float)
    side = np.array([d[1], -d[0]])
    p = np.r_[np.asarray(hs['bridge'])-.012*d+HS_SIDE*side, HS_GRASP_Z]
    tgt = np.r_[HS_RELAY, HS_GRASP_Z]
    carry = .05
    spot = attempt(ctx, 'hs12_relay_spot', hs12_relay_spot, ctx, p, d, side)
    if spot is not None:
        tgt, carry = np.asarray(spot, float), HS12_CARRY
    label, rposes = choose(ctx, 'right', relay_variants(p, d, side, tgt, carry), 'headset_relay_plan')
    q = rposes[0][1]
    rec.update(start=int(ctx.steps), grasp=p.tolist(), variant=label, target=tgt.tolist())
    try:
        yield from hmove(ctx, 'hs_relay_above', 'right', p+[0., 0., .08], q, 1., 14)
        yield from hmove(ctx, 'hs_relay_pick', 'right', p, q, 1., 9)
        yield from guarded(ctx, 'hs_relay_close', ctx.grip('right', 0., duration=10))
        rec['grip_closed'] = round(float(np.ravel(ctx.state['right_ee_joint_state'])[0]), 4)
        yield from hmove(ctx, 'hs_relay_lift', 'right', p+[0., 0., carry], q, 0., 6 if spot is None else 8)
        yield from hmove(ctx, 'hs_relay_carry', 'right', tgt+[0., 0., carry], q, 0., 16)
        yield from hmove(ctx, 'hs_relay_lower', 'right', tgt+[0., 0., .004], q, 0., 6 if spot is None else 8)
        yield from guarded(ctx, 'hs_relay_release', ctx.grip('right', 1., duration=7))
        yield from hmove(ctx, 'hs_relay_up', 'right', tgt+[0., 0., .07], q, 1., 6)
        yield from guarded(ctx, 'hs_relay_home', ctx.home('right', duration=14, grip=1.))
    finally:
        use_executor(ctx, TempoCage)
    rec['end'] = int(ctx.steps)
    again = attempt(ctx, 'headset_relay_measure', measure_headset, ctx)
    if again is not None:
        d2 = np.asarray(again['direction'], float)
        p2 = np.r_[np.asarray(again['bridge'])-.012*d2+HS_SIDE*np.array([d2[1], -d2[0]]), HS_GRASP_Z]
        rec['measure'] = dict(again, grasp=p2.tolist())
        if np.linalg.norm(p2[:2]-tgt[:2]) < .08 and p2[0] <= HS_FAR_X:
            geo['headset'] = again
            rec['moved'] = True


def hs_pixels(ctx, points):
    try:
        origin, rotation, fx, fy = ctx.perception.camera_geometry('cam_head')
        origin, rotation = np.asarray(origin, float), np.asarray(rotation, float)
    except Exception:
        a = math.radians(30.)
        origin = np.array([0., -0.41, 1.308])
        rotation = np.array([[1., 0., 0.], [0., math.cos(a), -math.sin(a)], [0., math.sin(a), math.cos(a)]])
        fx = fy = 288.1
    cam = (np.asarray(points, float)-origin) @ rotation
    return np.stack([320.+fx*cam[:, 0]/-cam[:, 2], 240.-fy*cam[:, 1]/-cam[:, 2]], axis=1)


def hs_cradle_change(ctx, geo, ref):
    "Measure image changes around the observed cradle to check for the headset."
    image = head_image(ctx)
    hx, hy, z0, z1 = HS_ROI
    cx, cy = geo['cradle']
    z0, z1 = geo['cradle_z'] + z0, geo['cradle_z'] + z1
    corners = np.array([[cx+sx*hx, cy+sy*hy, z] for sx in (-1., 1.) for sy in (-1., 1.) for z in (z0, z1)])
    uv = hs_pixels(ctx, corners)
    roi = np.zeros(image.shape[:2], np.uint8)
    cv2.fillConvexPoly(roi, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    roi = roi > 0
    changed = np.abs(image.astype(np.int16)-np.asarray(ref, np.int16)).max(axis=-1) > HS_DIFF_LEVEL
    return float(changed[roi].mean()) if roi.any() else 1.


def measure_headset_retry(ctx):
    """Measure the headset in the retry window using proposals above HS_RETRY_SCORE."""
    for prompt in ('headset', 'headphones'):
        for item in sam3(ctx, prompt):
            mask = np.asarray(item['mask'], bool)
            if mask.sum() < 300 or float(item.get('sam3_score', 0.)) < HS_RETRY_SCORE:
                continue
            try:
                p = mask_point(ctx, mask, HEADSET_Z)
                bridge = mask_point(ctx, mask, HEADSET_Z, 'top')
            except Exception:
                continue
            d = bridge[:2]-p[:2]
            d = d/np.linalg.norm(d) if np.linalg.norm(d) > .02 else np.array([0., 1.])
            out = hs_axis_apply(ctx, mask, dict(bridge=bridge[:2].tolist(), direction=d.tolist(), center=p.tolist(),
                                                pixels=int(mask.sum()), prompt=prompt,
                                                score=float(item.get('sam3_score', 0.))))
            d, bridge = np.asarray(out['direction'], float), np.asarray(out['bridge'], float)
            grasp = bridge[:2]-.012*d+HS_SIDE*np.array([d[1], -d[0]])
            if (HS_RETRY_X[0] <= p[0] <= HS_RETRY_X[1] and HS_RETRY_Y[0] <= p[1] <= HS_RETRY_Y[1]
                    and grasp[0] <= HS_RETRY_X[1]):
                return out
    return None


class HeadsetLock(dict):
    """Re-hang the headset using the left arm while the right arm stores the laptop.
    Each read of the left-arm lock advances the retry generator by one frame.
    The left gripper command follows through the program's actions one frame later."""

    def __init__(self, ctx, gen, items):
        dict.__init__(self, items)
        self.ctx, self.gen, self.state, self.own, self.stage, self.count = ctx, gen, 'armed', None, 'hs_retry', 0
        self.grip = None

    def pop(self, key, *default):
        if key == 'left' and self.state == 'running':
            return dict.get(self, key)
        return dict.pop(self, key, *default)

    def __getitem__(self, key):
        value = dict.__getitem__(self, key)
        if key != 'left' or self.state not in ('armed', 'running'):
            return value
        try:
            return self.advance(value)
        except Exception as error:
            record_error(self.ctx, 'hs_retry_lock', error)
            self.state = 'off'
            return value

    def advance(self, value):
        ctx = self.ctx
        rec = ctx.memory.setdefault('hs_retry', {})
        if self.state == 'armed':
            if not str(ctx.stage).startswith(HS_RETRY_AFTER):
                return value
            if int(ctx.steps) > HS_RETRY_LATEST:
                self.state = 'off'
                rec['decision'] = 'budget'
                return value
            self.state = 'running'
            self.own = np.asarray(value, float).copy()
            rec.update(start=int(ctx.steps), stages=[])
            mark(ctx, 'hs_retry')
        keep_cls, keep_stage = ctx.__class__, ctx.stage
        keep = {a: np.asarray(ctx.joint_targets[a], float).copy() for a in ARMS}
        keep_grip = ctx.gripper_targets['right']
        try:
            if ctx.memory.get('enabled'):
                ctx.__class__ = TempoHook
            ctx.stage = self.stage
            ctx.joint_targets = {'left': self.own.copy(), 'right': keep['right'].copy()}
            act = next(self.gen)
            self.own = np.asarray(act['left_arm_joint_state'], float).copy()
            self.grip = float(np.ravel(act['left_ee_joint_state'])[0])
            self.count += 1
            if str(ctx.stage) != self.stage:
                self.stage = str(ctx.stage)
                rec['stages'].append([self.stage, int(ctx.steps)])
        except StopIteration:
            self.state = 'done'
        except Exception as error:
            record_error(ctx, 'hs_retry', error)
            self.state = 'done'
        finally:
            ctx.__class__, ctx.stage = keep_cls, keep_stage
            ctx.joint_targets = keep
            ctx.gripper_targets['right'] = keep_grip
        if self.state == 'done':
            rec['end'] = int(ctx.steps)
            dict.__setitem__(self, 'left', self.own.copy())
        if self.grip is not None:
            # same-frame left jaw command: write it into the action apply_overlay() is filling
            try:
                import sys
                caller = sys._getframe(1)
                if caller.f_code.co_name == 'apply_overlay' and isinstance(caller.f_locals.get('action'), dict):
                    caller.f_locals['action']['left_ee_joint_state'] = np.array([self.grip])
            except Exception:
                pass
        return self.own.copy()


def hs_retry_setup(ctx, geo, ref):
    """End of the parallel phase (left arm home): if the cradle box did not change since step 0 the headset is not
    hung; re-measure it where it lies and arm a left re-hang that runs during pinch_and_store."""
    rec = ctx.memory.setdefault('hs_retry', {})
    rec['check_step'] = int(ctx.steps)
    if (ctx.memory.get('headset_relay') or {}).get('moved') or ctx.memory.get('hs13_defer') is not None:
        rec['path'] = 'far_deferred'
        hs = geo.get('headset')
    else:
        change = hs_cradle_change(ctx, geo, ref)
        rec['change'] = round(change, 4)
        if change >= HS_HUNG_FRAC:
            rec['decision'] = 'hung'
            return
        hs = measure_headset_retry(ctx)
    rec['measure'] = hs
    if hs is None:
        rec['decision'] = 'no_headset'
        return
    geo2 = dict(geo)
    geo2['headset'] = hs
    try:
        first = geo.get('headset')
        if rec.get('path') != 'far_deferred' and first is not None and float(np.linalg.norm(
                np.asarray(hs['bridge'], float)[:2]-np.asarray(first['bridge'], float)[:2])) < HS13_MISS_SAME:
            geo2['headset'] = dict(hs, hs13_back=HS13_MISS_BACK)
            rec['hs13_back'] = HS13_MISS_BACK
    except Exception as error:
        record_error(ctx, 'hs13_miss_back', error)
    if not headset_arm_ok(ctx, geo2):
        rec['decision'] = 'unreachable'
        return
    ctx.memory['hs_first'] = dict(targets=ctx.memory.get('headset_targets'), plan=ctx.memory.get('headset_plan'))
    t = tempo_state(ctx)
    t['lock'] = HeadsetLock(ctx, guarded(ctx, 'hs_retry', headset(ctx, geo2, 'left')), t['lock'])
    rec['decision'] = 'armed'


def hs_retry_drain(ctx):
    """finish(): let a running re-hang complete (right arm homes in parallel via the deferred overlay)."""
    t = tempo_state(ctx)
    lock = t.get('lock')
    if not isinstance(lock, HeadsetLock):
        return
    try:
        if lock.state == 'armed' and 'left' not in lock and int(ctx.steps) <= HS_RETRY_LATEST:
            dict.__setitem__(lock, 'left', np.asarray(ctx.joint_targets['left'], float).copy())
        if lock.state in ('armed', 'running') and 'left' in lock:
            mark(ctx, 'hs_retry_drain')
            t['defer'].add('right')
            yield from ctx.home('right', duration=24, grip=1.)
            n, count = 0, lock.count
            while lock.state in ('armed', 'running') and int(ctx.steps) < STEP_LIMIT-30 and n < 300:
                n += 1
                yield ctx.hold_action()
                if n == 3 and lock.count == count:
                    break
    except Exception as error:
        record_error(ctx, 'hs_retry_drain', error)
    lock.state = 'off'
    release_lock(ctx, 'left')
    release_lock(ctx, 'right')


def store_geometry(geo):
    """Same slot / pose formulas as pinch_and_store (needed by the retry, which runs outside it)."""
    up = np.array([0., 0., 1.])
    slot = rot_z(geo['rack_yaw'])[:, 0]
    q_up = frame(slot, np.cross(up, slot))
    rack = np.r_[np.asarray(geo['rack'], float), 0.]
    back = float(geo.get('grasp_back', GRASP_BACK))
    front_ds = LAPTOP_HALF_W-GRASP_INSET
    front_dz = LAPTOP_DEPTH-back
    measure_p = rack+MEASURE_SPAN*slot+[0., 0., MEASURE_Z]
    seat_nominal = rack-front_ds*slot+[0., 0., FRONT_Z+front_dz]
    return slot, q_up, measure_p, seat_nominal


def seat_check(ctx, geo, slot):
    "Fit the visible laptop outline in the jaw plane to estimate its tilt and top height."
    up = np.array([0., 0., 1.])
    normal = np.cross(up, slot)
    normal /= np.linalg.norm(normal)
    tcp = np.asarray(ctx.tcp('right'), float)
    cam = np.array([0., -0.41, 1.308])
    face = 0.005 if float(np.dot(normal, cam-tcp)) > 0 else -0.005
    offset = float(np.dot(normal, tcp))+face
    rack = np.r_[np.asarray(geo['rack'], float), 0.]
    out = dict(tcp=[round(float(x), 4) for x in tcp], status='no_mask')
    best, rank_best = None, -1.
    for item in sam3(ctx, 'laptop')[:60]:
        if not (300 <= item['pixels'] <= 60000):
            continue
        mask = np.asarray(item['mask'], np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)[:, 0, :]
        contour = contour[::max(1, len(contour)//160)]
        pts = plane_points(ctx, contour, normal, offset)
        if len(pts) < 12:
            continue
        s = (pts-rack) @ slot
        z = pts[:, 2]
        if not (-0.17 <= float(np.mean(s)) <= 0.17 and 0.76 <= float(np.mean(z)) <= 1.0):
            continue
        rank = float(item['sam3_score'])*min(1., item['pixels']/2000.)
        if rank > rank_best:
            best, rank_best = (item, s, z), rank
    if best is None:
        return out
    item, s, z = best
    rect = cv2.minAreaRect((np.column_stack([s, z])*1000.).astype(np.float32))
    box = cv2.boxPoints(rect)/1000.
    edges = sorted(((float(np.linalg.norm(box[(i+1) % 4]-box[i])), box[i], box[(i+1) % 4]) for i in range(4)),
                   key=lambda e: -e[0])
    a, b = edges[0][1], edges[0][2]
    tilt = math.degrees(math.atan2(abs(float(b[1]-a[1])), max(1e-6, abs(float(b[0]-a[0])))))
    z_top = float(np.percentile(z, 98.))
    top_gap = float(tcp[2]-z_top)
    seated = tilt <= SEAT_TILT_DEG and SEAT_TOP_Z[0] <= z_top <= SEAT_TOP_Z[1]
    held = top_gap <= HELD_GAP
    out.update(status='ok', tilt_deg=round(tilt, 1), z_top=round(z_top, 4), top_gap=round(top_gap, 4),
               s_range=[round(float(s.min()), 4), round(float(s.max()), 4)], rect_dims=[round(edges[0][0], 4),
               round(edges[2][0], 4)], pixels=int(item['pixels']), score=round(float(item['sam3_score']), 3),
               seated=bool(seated), held=bool(held))
    return out


def retry_insert(ctx, geo):
    "Retry insertion when the observed laptop is still held and visibly unseated."
    rec = ctx.memory.setdefault('retry', {})
    rec['check_step'] = int(ctx.steps)
    mark(ctx, 'retry_check')
    slot, q_up, measure_p, seat_nominal = store_geometry(geo)
    check = dict(status='error')
    try:
        check = seat_check(ctx, geo, slot)
    except Exception as error:
        record_error(ctx, 'seat_check', error)
    rec['check'] = check
    try:
        width = float(np.ravel(ctx.state['right_ee_joint_state'])[0])
    except Exception:
        width = 0.
    rec['grip_width'] = round(width, 4)
    held = width > HELD_GRIP
    if not held or check.get('status') != 'ok' or check.get('seated'):
        # retry only on a clear failure (outline seen, not seated) with the laptop still in the jaws
        rec['decision'] = 'not_held' if not held else ('seated' if check.get('seated') else 'no_view')
        return
    if ctx.steps > RETRY_LATEST:
        rec['decision'] = 'budget'
        return
    rec['decision'] = 'retry'
    mark(ctx, 'retry')
    ctx.stage = 'retry_lift'
    tcp = np.asarray(ctx.tcp('right'), float)
    up_p = np.r_[tcp[:2], max(float(tcp[2]), float(measure_p[2]))]
    # straight up out of the slot first, then across to the measure pose
    yield from ctx.move('right', up_p, q_up, 0.0, RETRY_LIFT_FRAMES//2)
    yield from ctx.move('right', measure_p, q_up, 0.0, RETRY_LIFT_FRAMES//2)
    yield from ctx.hold(RETRY_SETTLE)
    mark(ctx, 'retry_measure')
    ctx.stage = 'retry_measure'
    info = dict(status='error')
    try:
        info = inhand_measure(ctx, slot, measure_p)
    except Exception as error:
        record_error(ctx, 'retry_inhand_measure', error)
    rec['inhand'] = dict((k, info.get(k)) for k in ('status', 'tilt_deg', 'rect_dims', 'score', 'pixels',
                                                     'centroid_sh', 'lowest_point'))
    path = dict(mode='nominal', poses=[(seat_nominal+[0., 0., 0.06], 16), (seat_nominal+[0., 0., -0.01], 16)])
    try:
        path = insertion_path(ctx, geo, info, slot, q_up, seat_nominal)
    except Exception as error:
        record_error(ctx, 'retry_insertion_path', error)
    rec['plan'] = dict((k, v) for k, v in path.items() if k not in ('poses', 'stages', 'lo'))
    rec['frames'] = int(sum(int(d) for _, d in path['poses']))
    stages = path.get('stages') or ['insert_above']+['insert_lower']*(len(path['poses'])-1)
    mark(ctx, 'retry_insert')
    for (p, duration), stage in zip(path['poses'], stages):
        ctx.stage = 'retry_'+stage
        yield from ctx.move('right', np.asarray(p, float), q_up, 0.0, duration)
    yield from ctx.hold(3)
    rec['end_step'] = int(ctx.steps)


def tempo_funnel(ctx, program, geo):
    """Overlay deferred home actions and inject the insertion retry before the first cage-release frame."""
    t = tempo_state(ctx)
    while True:
        try:
            action = next(program)
        except StopIteration:
            return
        except Exception as error:
            record_error(ctx, 'program', error)
            break
        if not t['retried'] and ctx.stage == 'cage_release' and ctx.memory.get('insert_plan') is not None:
            t['retried'] = True
            try:
                for extra in retry_insert(ctx, getattr(ctx, '_tempo_geo', None) or geo):
                    yield apply_overlay(ctx, extra)
                for extra in carry10_fast_retry(ctx, getattr(ctx, '_tempo_geo', None) or geo):
                    yield apply_overlay(ctx, extra)
            except Exception as error:
                record_error(ctx, 'retry', error)
            ctx.stage = 'cage_release'
            for arm in ARMS:
                action[arm+'_arm_joint_state'] = np.asarray(ctx.joint_targets[arm], float).copy()
        yield apply_overlay(ctx, action)
    for extra in finish(ctx):
        yield extra


def hs10_open_tail(ctx, actions):
    """Command both jaws open from HS10_OPEN_AT until the end of the action stream."""
    for action in actions:
        try:
            if isinstance(action, dict) and int(ctx.steps) >= HS10_OPEN_AT:
                ctx.memory.setdefault('hs10_open', int(ctx.steps))
                for arm in ARMS:
                    action[arm+'_ee_joint_state'] = np.array([1.])
        except Exception as error:
            record_error(ctx, 'hs10_open', error)
        yield action


def run(ctx):
    descent12_select(ctx)
    pinch13_select(ctx)
    store13_select(ctx)
    ctx.memory['candidate'] = 'laptop-r14-merge14'
    ctx.memory['revision'] = REVISION+'+front7-'+FRONT7_REV+'+lpress8-'+LPRESS8_REV+'+hs9-'+HS9_REV+'+hs10-'+HS10_REV+'+carry10-'+CARRY10_REV+'+still10-'+STILL10_REV+'+descent12-'+DESCENT12_REV+'+reclose12-'+RECLOSE12_REV+'+hs12-'+HS12_REV+'+pinch13-'+PINCH13_REV+'+store13-'+STORE13_REV+'+hs13-'+HS13_REV
    tempo_state(ctx)
    yield from hs10_open_tail(ctx, store13_probe(ctx, reclose12_probe(ctx, clamp11_probe(ctx, tempo_funnel(ctx, tempo_program(ctx), None)))))


def tempo_program(ctx):
    ctx.stage = 'measure'
    geo = None
    try:
        geo = measure_scene(ctx)
    except Exception as error:
        record_error(ctx, 'measure', error)
    if geo is None:
        geo = dict(x_c=PRIOR['stand_x'], stand_x=PRIOR['stand_x'], hinge_y=PRIOR['laptop_front_y']+LAPTOP_DEPTH,
                   yaw=0., rack=list(PRIOR['rack']), rack_yaw=PRIOR['rack_yaw'], headset=None)
        ctx.memory['geo'] = dict(geo)
    try:
        enable(ctx)
        ctx.memory['enabled'] = True
        ctx.__class__ = TempoCage
    except Exception as error:
        record_error(ctx, 'enable', error)
    try:
        pinch_slab_observe(ctx, geo)
    except (KeyError, ValueError, cv2.error) as error:
        record_error(ctx, 'laptop_slab_view', error)
    pose = None
    try:
        pose = yield from locate_headphone_stand(ctx, sam3, joint_move)
    except Exception as error:
        record_error(ctx, 'headphone_stand_survey', error)
    if pose is None:
        ctx.memory['headset_skip'] = 'support_unresolved'
        geo['headset'] = None
    else:
        geo['cradle'] = [pose['x'], pose['y']]
        geo['cradle_z'] = pose['z']
        geo['stand_yaw'] = pose['yaw']
    ctx.memory['geo'] = dict(geo)
    ctx._tempo_geo = geo
    t = tempo_state(ctx)
    headset_done = False
    left_ok = False
    try:
        left_ok = headset_arm_ok(ctx, geo)
    except Exception as error:
        record_error(ctx, 'headset_arm', error)
    ctx.memory['headset_left_first'] = bool(left_ok)
    if left_ok:
        mark(ctx, 'headset')
        far = False
        try:
            far = headset_far(geo)
        except Exception as error:
            record_error(ctx, 'headset_far', error)
        yield from parallel_headset_lid(ctx, geo, start_now=not far)
        use_executor(ctx, TempoCage)
        headset_done = True
    else:
        mark(ctx, 'lid')
        yield from _safe(ctx, 'lid', reclose12_close_lid(ctx, geo))
    try:
        pinch_slab_observe(ctx, geo)
    except (KeyError, ValueError, cv2.error) as error:
        record_error(ctx, 'laptop_slab_view', error)
    mark(ctx, 'push')
    t['defer'].add('left')
    yield from _safe(ctx, 'push', push_laptop(ctx, geo))
    t['defer'].discard('left')
    yield from flush_overlay(ctx, 'left')
    ctx.stage = 'measure_after_push'
    try:
        measure_after_push(ctx, geo)
    except Exception as error:
        record_error(ctx, 'measure_after_push', error)
    try:
        lpress_check_pose(ctx, geo)
    except Exception as error:
        record_error(ctx, 'lpress_check_pose', error)
    try:
        still_refit(ctx, geo)
    except Exception as error:
        record_error(ctx, 'still_refit', error)
    if pinch13_on('repush'):
        yield from _safe(ctx, 'pinch13', pinch13_precheck(ctx, geo))
    yield from _safe(ctx, 'store', lpress_wrap(ctx, geo, still_stages(ctx, pinch_and_store(ctx, geo))))
    release_lock(ctx, 'left')
    if not headset_done and geo.get('headset') is not None:
        relay = True
        try:
            relay = not headset_arm_ok(ctx, geo)
        except Exception as error:
            record_error(ctx, 'headset_arm_late', error)
        if ctx.steps < (420 if relay else 560):
            try:
                yield from ctx.home(duration=16, grip=1.0)
            except Exception as error:
                record_error(ctx, 'pre_headset_home', error)
            mark(ctx, 'headset_late')
            use_executor(ctx, TempoHook)
            yield from guarded(ctx, 'hang_headset', headset(ctx, geo, 'right' if relay else 'left'))
            use_executor(ctx, TempoCage)
        else:
            ctx.memory['headset_skip'] = 'budget'
    yield from finish(ctx)


def run_random(ctx):
    ctx.memory['hs8_random'] = True
    ctx._still_random = True
    yield from run(ctx)


LPRESS8_REV = 't2'
LPRESS_A = 0.040
LPRESS_B = 0.035            # ... and behind the front edge (0.089 from the hinge)
LPRESS_TILT = 45.
LPRESS_TOP_Z = 0.861        # Closed lid top.
LPRESS_TIP = 0.0125         # lowest finger point below the TCP at tilt 45 (garment_contact.finger_lowest_offset)
LPRESS_HELD_DEPTH = 0.002   # fingertips this far into the lid while the right jaw still holds it at the arc end
LPRESS_DEPTH = 0.001        # Depth below the closed lid top once the right lower finger is clear.
LPRESS_CLEAR = 0.025        # hover above the touch pose
LPRESS_BACK = 0.015         # lift off the -x side edge this far along -edge
LPRESS_FRAMES = (7, 9, 6)   # lift, over, touch
LPRESS_DOWN_FRAMES = 12     # Frames to ramp from touch to press once the right finger is clear.
LPRESS_LIFT = 0.03          # lift-off after pinch_close (right holds still)
LPRESS_LIFT_FRAMES = 6
LPRESS_HOME_FRAMES = 16     # Return the left arm home while the right arm lifts.
LPRESS_RIDE_FRAMES = 16     # = pinch_pull move frames
LPRESS_MAX_JUMP = 0.9       # largest joint change between consecutive press IK solutions (branch guard)
LPRESS_POSE_TOL = 0.015     # after-push fit vs right-TCP pose: larger disagreement -> use the TCP pose


def lpress_ik(ctx, p, q, seed):
    seed = np.asarray(seed, float)
    r = solve(ctx, 'left', np.asarray(p, float), q, seed=seed)
    j = np.asarray(r['joint_value'], float)
    return j, bool(r['status'] == 'Success' and float(np.abs(j-seed).max()) < LPRESS_MAX_JUMP)


def lpress_tcp_pose(geo, p):
    """Laptop centre (z 0) and lid angle from the right TCP holding the lid's front +x corner (front_frame inverse)."""
    R = rot_z(geo['yaw'])
    th = math.asin(float(np.clip((p[2]-geo.get('hinge_z', HINGE_Z))/FRONT_R, 0., 0.5)))
    d = R @ np.array([0., -math.cos(th), math.sin(th)])
    centre = np.asarray(p, float)-FRONT_R*d-R @ np.array([LAPTOP_HALF_W-FRONT_INSET, LAPTOP_DEPTH/2, 0.])
    centre[2] = 0.
    return centre, th


def lpress_plan(ctx, geo, chosen, start, end):
    """Compute press poses from the measured right TCP holding the lid; return None to use the retreat path."""
    if chosen.get('arm') != 'left':
        return None
    rec = ctx.memory.setdefault('lpress', {})
    rec['rev'] = LPRESS8_REV
    p = np.asarray(ctx.tcp('right'), float)
    centre, th = lpress_tcp_pose(geo, p)
    R = rot_z(geo['yaw'])
    point = centre+R @ np.array([-LAPTOP_HALF_W+LPRESS_A, -LAPTOP_DEPTH/2+LPRESS_B, 0.])
    r = LAPTOP_DEPTH-LPRESS_B
    touch_z = LPRESS_TOP_Z+r*math.sin(th)+LPRESS_TIP-(STILL_HELD_DEPTH if STILL_MOTION else LPRESS_HELD_DEPTH)
    press_z = LPRESS_TOP_Z+LPRESS_TIP-LPRESS_DEPTH
    c0 = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2])
    radial = c0-np.array([-0.30, -0.45])
    radial /= np.linalg.norm(radial)
    t = math.radians(LPRESS_TILT)
    q = quat_from_axes(np.r_[radial*math.cos(t), -math.sin(t)], np.r_[-radial[1], radial[0], 0.])
    q_push = np.asarray(chosen['q'], float)
    hover = np.r_[point[:2], touch_z+LPRESS_CLEAR]
    lift = np.asarray(end, float)-LPRESS_BACK*R[:, 0]
    lift[2] = hover[2]
    touch = np.r_[point[:2], touch_z]
    press = np.r_[point[:2], press_z]
    seed = np.asarray(ctx.state['left_arm_joint_state'], float)
    j_lift, ok1 = lpress_ik(ctx, lift, q_push, seed)
    j_hover, ok2 = lpress_ik(ctx, hover, q, j_lift)
    j_touch, ok3 = lpress_ik(ctx, touch, q, j_hover)
    j_press, ok4 = lpress_ik(ctx, press, q, j_touch)
    tcp_pose = dict(x_c=float(centre[0]), hinge_y=float(centre[1]+LAPTOP_DEPTH/2))
    rec.update(right_tcp=p.round(4).tolist(), th_hold=round(math.degrees(th), 2), point=point[:2].round(4).tolist(),
               touch_z=round(touch_z, 4), press_z=round(press_z, 4), ik=[ok1, ok2, ok3, ok4],
               tcp_pose=dict((k, round(v, 4)) for k, v in tcp_pose.items()), plan_step=int(ctx.steps))
    if not (ok1 and ok2 and ok3 and ok4):
        rec['status'] = 'unreachable'
        return None
    lp = dict(q=q, q_push=q_push, lift=lift, hover=hover, touch=touch, press=press, j_press=j_press, r=r,
              tcp_pose=tcp_pose, yaw0=float(geo['yaw']), active=False, saved_lock=None)
    ctx._lpress = lp
    rec['status'] = 'planned'
    return lp


def lpress_approach(ctx, lp):
    """Left: lift off the pushed side edge, over the lid, touch it (right still holds it); then lock the joints."""
    rec = ctx.memory.setdefault('lpress', {})
    t = tempo_state(ctx)
    try:
        mark(ctx, 'lpress')
        ctx.stage = 'lpress_lift'
        yield from ctx.move('left', lp['lift'], lp['q_push'], 0.0, LPRESS_FRAMES[0])
        ctx.stage = 'lpress_over'
        yield from ctx.move('left', lp['hover'], lp['q'], 0.0, LPRESS_FRAMES[1])
        ctx.stage = 'lpress_touch'
        yield from ctx.move('left', lp['touch'], lp['q'], 0.0, LPRESS_FRAMES[2])
        lock = dict((k, v) for k, v in dict.items(t['lock']) if k != 'left')
        lock['left'] = np.asarray(ctx.joint_targets['left'], float).copy()
        lp['saved_lock'] = t['lock']
        t['lock'] = lock
        lp['active'] = True
        rec['status'] = 'pressing'
        rec['touch_step'] = int(ctx.steps)
        rec['touch_tcp'] = np.asarray(ctx.tcp('left'), float).round(4).tolist()
    except Exception as error:
        record_error(ctx, 'lpress_approach', error)
        rec['status'] = 'approach_error'
        lp['active'] = False
        try:
            yield from ctx.move('left', np.asarray(ctx.tcp('left'), float)+[0., 0., 0.06], lp['q'], 0.0, 8)
        except Exception as error2:
            record_error(ctx, 'lpress_escape', error2)
        yield from ctx.home('left', duration=16, grip=1.0)


def lpress_down(ctx):
    """Right lower finger out (clear): ramp the locked left joints from the touch to the closed-lid press."""
    lp = getattr(ctx, '_lpress', None)
    if not lp or not lp.get('active'):
        return
    try:
        t = tempo_state(ctx)
        t['overlay']['left'] = dict(start=np.asarray(t['lock']['left'], float).copy(),
                                    end=np.asarray(lp['j_press'], float).copy(), frames=LPRESS_DOWN_FRAMES, k=0)
        ctx.memory.setdefault('lpress', {})['down_step'] = int(ctx.steps)
    except Exception as error:
        record_error(ctx, 'lpress_down', error)


def lpress_check_pose(ctx, geo):
    """After-push fit (sees the left arm) vs the right-TCP pose: keep the fit only if both agree."""
    lp = getattr(ctx, '_lpress', None)
    if not lp or not lp.get('active'):
        return
    rec = ctx.memory.setdefault('lpress', {})
    try:
        rec['measure_tcp'] = np.asarray(ctx.tcp('left'), float).round(4).tolist()
    except Exception as error:
        record_error(ctx, 'lpress_measure_tcp', error)
    tp = lp['tcp_pose']
    cmd = ctx.memory.get('geo_after_push_cmd') or dict(x_c=geo['x_c'], hinge_y=geo['hinge_y'])
    ap = dict(ctx.memory.get('after_push') or {})
    fit_ok = bool(ap.get('accepted'))
    dx = float(geo['x_c']-tp['x_c'])
    dh = float(geo['hinge_y']-tp['hinge_y'])
    rec['fit_vs_tcp'] = [round(dx, 4), round(dh, 4)]
    if fit_ok and abs(dx) <= LPRESS_POSE_TOL and abs(dh) <= LPRESS_POSE_TOL:
        rec['pose_src'] = 'fit'
        return
    geo['x_c'] = float(tp['x_c'])
    geo['hinge_y'] = float(min(tp['hinge_y'], cmd['hinge_y']+AFTER_PUSH_BACK_MAX))
    geo['yaw'] = float(lp['yaw0'])
    plausible = -AFTER_PUSH_SHORT_MAX < tp['x_c']-cmd['x_c'] < 0.04 and abs(tp['hinge_y']-cmd['hinge_y']) < 0.04
    ap['fit_accepted'] = fit_ok
    ap['accepted'] = bool(plausible)
    ap['lpress_src'] = 'tcp'
    ctx.memory['after_push'] = ap
    rec['pose_src'] = 'tcp'


def lpress_ride(ctx, geo, lp):
    """pinch_pull: move the press point with the pulled laptop (same 16-frame move)."""
    rec = ctx.memory.setdefault('lpress', {})
    pull = ctx.memory.get('pull') or {}
    if float(pull.get('width', 0.)) < REGRASP_WIDTH:
        rec['ride'] = 'no_pull'
        return
    t = tempo_state(ctx)
    start = np.asarray(t['lock'].get('left', ctx.joint_targets['left']), float).copy()
    p_new = np.asarray(lp['press'], float)+float(pull.get('dist', 0.))*rot_z(geo['yaw'])[:, 0]
    j, ok = lpress_ik(ctx, p_new, lp['q'], lp['j_press'])
    if not ok:
        rec['ride'] = 'ik_fail'
        return
    t['overlay']['left'] = dict(start=start, end=j, frames=LPRESS_RIDE_FRAMES, k=0)
    lp['press'] = p_new
    lp['j_press'] = j
    rec['ride'] = round(float(pull.get('dist', 0.)), 4)


def lpress_release(ctx, lp, hold):
    """Lift the press while the right holds still (copies of the last pinch_close action), then home the left via
    the overlay; the saved lock (HeadsetLock re-hang) is restored and takes the left once the home ends."""
    lp['active'] = False
    rec = ctx.memory.setdefault('lpress', {})
    t = tempo_state(ctx)
    rec['release_step'] = int(ctx.steps)
    rec['pinch_width'] = ctx.memory.get('pinch_width')
    try:
        tcp = np.asarray(ctx.tcp('left'), float)
        rec['release_tcp'] = tcp.round(4).tolist()
        s = float(np.clip((tcp[2]-LPRESS_TIP-LPRESS_TOP_Z)/lp['r'], -0.5, 0.5))
        rec['lid_est_deg'] = round(math.degrees(math.asin(s)), 1)
    except Exception as error:
        record_error(ctx, 'lpress_release_tcp', error)
    lock = t['lock']
    start = np.asarray(dict.get(lock, 'left', ctx.joint_targets['left']), float).copy()
    try:
        j_up, ok = lpress_ik(ctx, np.asarray(lp['press'], float)+[0., 0., LPRESS_LIFT], lp['q'], start)
        if ok and hold is not None:
            keep = ctx.stage
            ctx.stage = 'lpress_liftoff'
            t['overlay']['left'] = dict(start=start, end=j_up, frames=LPRESS_LIFT_FRAMES, k=0)
            n = 0
            while t['overlay'].get('left') is not None and n < LPRESS_LIFT_FRAMES+2:
                n += 1
                yield dict((k, np.asarray(v, float).copy()) for k, v in hold.items())
            ctx.stage = keep
            start = j_up
    except Exception as error:
        record_error(ctx, 'lpress_liftoff', error)
    saved = lp.get('saved_lock')
    if saved is None:
        saved = dict((k, v) for k, v in dict.items(lock) if k != 'left')
    else:
        dict.pop(saved, 'left', None)
    t['lock'] = saved
    ctx.gripper_targets['left'] = 1.0
    t['overlay']['left'] = dict(start=start, end=np.asarray(ctx.initial_state['left_arm_joint_state'], float).copy(),
                                frames=LPRESS_HOME_FRAMES, k=0)
    mark(ctx, 'lpress_release')
    rec['status'] = 'released'


def lpress_wrap(ctx, geo, gen):
    """pinch_and_store pass-through: ride the press during the pinch pull, release it before pinch_lift."""
    lp = getattr(ctx, '_lpress', None)
    if not lp or not lp.get('active'):
        yield from gen
        return
    last = None
    rode = False
    try:
        for action in gen:
            if lp.get('active'):
                stage = str(ctx.stage)
                if not rode and stage == 'pinch_pull' and 'pull' in ctx.memory:
                    rode = True
                    try:
                        lpress_ride(ctx, geo, lp)
                    except Exception as error:
                        record_error(ctx, 'lpress_ride', error)
                if not stage.startswith(('pinch_approach', 'pinch_pull', 'pinch_close')):
                    for extra in lpress_release(ctx, lp, last):
                        yield extra
            last = action
            yield action
    except Exception:
        if lp.get('active'):
            for extra in lpress_release(ctx, lp, None):
                yield extra
        raise
    if lp.get('active'):
        for extra in lpress_release(ctx, lp, None):
            yield extra


CARRY10_REV = 't3'
CARRY10_RACK = True          # Refit the rack during storage.
CARRY10_RACK_PROPS = 3       # in-range proposals fitted per SAM call
CARRY10_RACK_MIN_PX = 700     # Minimum mask area for the rack fit at pinch time.
CARRY10_RACK_MAX_PX = 2600
CARRY10_RACK_MAX_ERR = 2.0    # Maximum rack outline fit error in pixels.
CARRY10_RACK_MAX_MOVE = 0.02
CARRY10_RACK_MAX_DYAW = 12.
CARRY10_INHAND_TRIES = 2     # extra in-hand measures when the fit is not 'ok'
CARRY10_INHAND_HOLD = 4      # frames before each extra in-hand measure
CARRY10_FAST = True          # Use a compressed retry when the regular retry no longer fits the step budget.
CARRY10_FAST_LATEST = 690
CARRY10_FAST_END = 760
CARRY10_FAST_LIFT = 10
CARRY10_FAST_SETTLE = 4
CARRY10_FAST_SCALE = 0.6
CARRY10_FAST_MIN_SCALE = 0.45


def carry10_rack_sample(ctx, tag):
    """Fit every in-range 'wooden rack' proposal of the current head image; fits kept in ctx.memory['carry10']."""
    if not CARRY10_RACK:
        return
    rec = ctx.memory.setdefault('carry10', {})
    fits = rec.setdefault('rack_fits', [])
    if not fits:
        old = ctx.memory.get('rack_measure') or {}
        if old.get('source') == 'sam3_bbox_fit':
            fits.append(dict(x=float(old['x']), y=float(old['y']), yaw=float(old['yaw']),
                             err=round(float(old['fit_pixels']), 3), px=int(old['pixels']), tag='step0'))
    try:
        props = sam3(ctx, 'wooden rack')
        count = 0
        for item in props:
            if count >= CARRY10_RACK_PROPS:
                break
            if not (120 <= item['pixels'] <= 6000):
                continue
            try:
                c = mask_world_centroid(ctx, item['mask'], .80)
            except Exception:
                continue
            if not (.22 <= c[0] <= .44 and -.24 <= c[1] <= .02):
                continue
            count += 1
            try:
                pose, error = rack_pose(ctx, item['mask'], c[:2])
            except Exception as error:
                record_error(ctx, 'carry10_rack_pose', error)
                continue
            fits.append(dict(x=float(pose[0]), y=float(pose[1]), yaw=float(pose[2]), err=round(float(error), 3),
                             px=int(item['pixels']), score=round(float(item['sam3_score']), 3), tag=tag))
    except Exception as error:
        record_error(ctx, 'carry10_rack_sample', error)


def carry10_rack_update(ctx, geo, edge):
    if not CARRY10_RACK:
        return None
    try:
        rec = ctx.memory.setdefault('carry10', {})
        fits = rec.get('rack_fits') or []
        old = [float(geo['rack'][0]), float(geo['rack'][1]), float(geo['rack_yaw'])]
        step0 = [f for f in fits if f['tag'] == 'step0']
        pool = list(step0)
        for f in fits:
            if f['tag'] == 'step0':
                continue
            if not (CARRY10_RACK_MIN_PX <= f['px'] <= CARRY10_RACK_MAX_PX and f['err'] <= CARRY10_RACK_MAX_ERR):
                continue
            if step0 and (abs(f['x']-old[0]) > CARRY10_RACK_MAX_MOVE or abs(f['y']-old[1]) > CARRY10_RACK_MAX_MOVE or
                          abs(f['yaw']-old[2]) > math.radians(CARRY10_RACK_MAX_DYAW)):
                continue
            pool.append(f)
        if not pool:
            rec['rack'] = dict(tag='none', n=len(fits))
            return None
        best = min(pool, key=lambda f: f['err'])
        new = [float(np.clip(best['x'], 0.29, 0.36)), float(np.clip(best['y'], -0.16, -0.04)),
               float(np.clip(best['yaw'], math.radians(75.), math.radians(105.)))]
        rec['rack'] = dict(tag=best['tag'], err=best['err'], px=best['px'], n=len(fits), full=len(pool),
                           dx=round(new[0]-old[0], 4), dy=round(new[1]-old[1], 4),
                           dyaw_deg=round(math.degrees(new[2]-old[2]), 2))
        if best['tag'] == 'step0' or (abs(new[0]-old[0]) < 5e-4 and abs(new[1]-old[1]) < 5e-4 and
                                      abs(new[2]-old[2]) < math.radians(.3)):
            return None
        geo['rack'] = new[:2]
        geo['rack_yaw'] = new[2]
        slot, q_up, measure_p, seat_nominal = store_geometry(geo)
        rack = np.r_[np.asarray(geo['rack'], float), 0.]
        yaw_deg = math.degrees(math.acos(float(np.clip(np.dot(-edge, slot), -1., 1.))))
        yaw_frames = int(round(max(40., yaw_deg/YAW_DEG_PER_FRAME)))
        rec['rack']['yaw_frames'] = yaw_frames
        return slot, q_up, rack, measure_p, seat_nominal, yaw_frames
    except Exception as error:
        record_error(ctx, 'carry10_rack_update', error)
        return None


def carry10_inhand_retry(ctx, slot, measure_p, info):
    """Generator: up to CARRY10_INHAND_TRIES extra in-hand measures (after a short hold) while the fit is not 'ok';
    returns the best info (ok > implausible > none)."""
    rank = dict(ok=2, implausible=1)
    tries = []
    try:
        for _ in range(CARRY10_INHAND_TRIES):
            if info.get('status') == 'ok':
                break
            yield from ctx.hold(CARRY10_INHAND_HOLD)
            again = dict(status='error')
            try:
                again = inhand_measure(ctx, slot, measure_p)
            except Exception as error:
                record_error(ctx, 'carry10_inhand', error)
            tries.append([int(ctx.steps), again.get('status'), round(float(again.get('tilt_deg', -1.)), 1)])
            if rank.get(again.get('status'), 0) > rank.get(info.get('status'), 0):
                info = again
    except Exception as error:
        record_error(ctx, 'carry10_inhand_retry', error)
    if tries:
        ctx.memory.setdefault('carry10', {})['inhand_tries'] = tries
    return info


def carry10_fast_retry(ctx, geo):
    """Generator, after retry_insert: compressed re-insertion when the regular retry was blocked by RETRY_LATEST."""
    rec = ctx.memory.get('retry') or {}
    if not CARRY10_FAST or rec.get('decision') != 'budget':
        return
    fast = ctx.memory.setdefault('carry10', {}).setdefault('fast', {})
    fast['start'] = int(ctx.steps)
    if ctx.steps > CARRY10_FAST_LATEST:
        fast['decision'] = 'late'
        return
    fast['decision'] = 'retry'
    slot, q_up, measure_p, seat_nominal = store_geometry(geo)
    mark(ctx, 'fast_retry')
    ctx.stage = 'retry_lift'
    tcp = np.asarray(ctx.tcp('right'), float)
    up_p = np.r_[tcp[:2], max(float(tcp[2]), float(measure_p[2]))]
    yield from ctx.move('right', up_p, q_up, 0.0, CARRY10_FAST_LIFT)
    yield from ctx.move('right', measure_p, q_up, 0.0, CARRY10_FAST_LIFT)
    yield from ctx.hold(CARRY10_FAST_SETTLE)
    ctx.stage = 'retry_measure'
    info = dict(status='error')
    try:
        info = inhand_measure(ctx, slot, measure_p)
    except Exception as error:
        record_error(ctx, 'carry10_fast_measure', error)
    fast['inhand'] = [info.get('status'), round(float(info.get('tilt_deg', -1.)), 1)]
    path = dict(mode='nominal', poses=[(seat_nominal+[0., 0., 0.06], 16), (seat_nominal+[0., 0., -0.01], 16)])
    try:
        path = insertion_path(ctx, geo, info, slot, q_up, seat_nominal)
    except Exception as error:
        record_error(ctx, 'carry10_fast_path', error)
    total = max(1, int(sum(int(d) for _, d in path['poses'])))
    room = CARRY10_FAST_END-int(ctx.steps)-3
    scale = min(CARRY10_FAST_SCALE, room/float(total))
    stages = path.get('stages') or ['insert_above']+['insert_lower']*(len(path['poses'])-1)
    poses = list(zip(path['poses'], stages))
    if scale < CARRY10_FAST_MIN_SCALE:
        # drop the overshoot sweep first, then accept the minimum speed
        poses = [item for item in poses if item[1] != 'pivot_sweep']
        total = max(1, int(sum(int(d) for (_, d), _ in poses)))
        scale = max(CARRY10_FAST_MIN_SCALE, min(CARRY10_FAST_SCALE, room/float(total)))
    fast.update(mode=path.get('mode'), tilt=path.get('tilt'), frames=total, scale=round(scale, 3))
    mark(ctx, 'fast_insert')
    for (p, duration), stage in poses:
        ctx.stage = 'retry_'+stage
        yield from ctx.move('right', np.asarray(p, float), q_up, 0.0, max(2, int(round(duration*scale))))
    yield from ctx.hold(3)
    fast['end_step'] = int(ctx.steps)

STILL10_REV = 't5'
STILL_MOTION = True         # Enable the staged release motion.
STILL_REFIT = True          # Apply the left-wrist re-fit to the pinch pose; the fit is logged in either mode.
STILL_LIFT = 0.003          # lower finger lifts the lid tip this far along the jaw normal before the withdraw
STILL_LIFT_FRAMES = 4
STILL_HELD_DEPTH = -0.003
STILL_RISE = 0.03           # straight up at the partial opening once the lower finger is out, then open fully
STILL_RISE_FRAMES = 5
STILL_Z = 0.862             # lid top plane for the wrist fit
STILL_SCORE_MIN = 0.65      # Minimum outline contrast between the interior and surrounding ring at both fits.
STILL_SCORE_MIN_RANDOM = 0.85
STILL_DEAD = 0.010          # apply the re-fit only if the pinch point moved more than this ...
STILL_MAX = 0.12            # ... and less than this
STILL_MAX_YAW = math.radians(40.)
STILL_ABS = True
STILL_BIAS = (0.007, 0.003)  # Pre-pinch wrist-fit offset relative to the TCP in x and y.
STILL_ABS_SCORE = 0.85      # stricter contrast for the absolute use
STILL_ABS_TOL = 0.020       # pinch-point disagreement (fit - bias vs pose) that switches to the fit ...
STILL_ABS_MAX = 0.10        # ... up to this
STILL_ABS_MAX_YAW = math.radians(15.)
STILL_APPROACH_SPLIT = ((16, 'pinch_approach_down'), (24, 'pinch_approach_in'))   # snapshot labels only


def still_staged(ctx, gen, k, name):
    """Pass-through that renames the stage after k actions (finer snapshots, same motion)."""
    n = 0
    for action in gen:
        n += 1
        if n == k+1:
            ctx.stage = name
        yield action


def still_stages(ctx, gen):
    """pinch_and_store pass-through: label the approach joint move / descent / in-move separately (snapshots)."""
    n, last = 0, None
    for action in gen:
        stage = str(ctx.stage)
        if stage != last and not stage.startswith('pinch_approach_'):
            n = 0
        if stage.startswith('pinch_approach'):
            n += 1
            for k, name in STILL_APPROACH_SPLIT:
                if n == k+1:
                    ctx.stage = stage = name
        last = stage
        yield action


def still_release(ctx, base, q_lid, tool_x, normal):
    """Lift the lid tip on the partially open lower finger, withdraw, and rise before pressing and clearing the lid."""
    rec = ctx.memory.setdefault('still', {})
    ctx.stage = 'lid_release_lift'
    lifted = base+STILL_LIFT*normal
    yield from ctx.move('right', lifted, q_lid, FRONT_OPEN_GRIP, STILL_LIFT_FRAMES)
    ctx.stage = 'lid_release_withdraw'
    out = lifted-FRONT_WITHDRAW*tool_x
    yield from still_staged(ctx, ctx.move('right', out, q_lid, FRONT_OPEN_GRIP, FRONT_WITHDRAW_FRAMES),
                            FRONT_WITHDRAW_FRAMES//2, 'lid_release_withdraw_b')
    try:
        rec['withdraw_err'] = (np.asarray(ctx.tcp('right'), float)-out).round(4).tolist()
    except Exception as error:
        record_error(ctx, 'still_withdraw_err', error)
    ctx.stage = 'lid_release_rise'
    yield from ctx.move('right', out+[0., 0., STILL_RISE], q_lid, FRONT_OPEN_GRIP, STILL_RISE_FRAMES)
    ctx.stage = 'lid_release_clear'
    lpress_down(ctx)
    yield from ctx.move('right', base-(FRONT_WITHDRAW+0.02)*tool_x+[0., 0., 0.08], q_lid, 1.0, 8)


def still_rot(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def still_fit(ctx, prior):
    "Fit the lid outline in the left wrist image to estimate the laptop pose."
    image = np.ascontiguousarray(np.asarray(ctx.vision['cam_left_wrist']['color'], np.uint8)[..., :3])
    origin, R, fx, fy = ctx.perception.camera_geometry('cam_left_wrist', ctx.state, image.shape)
    h, w = image.shape[:2]
    x0, y0, a0 = prior
    gx, gy = np.meshgrid(np.arange(x0-.20, x0+.20, .004), np.arange(y0-.16, y0+.16, .004))
    W = np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, STILL_Z)], 1)
    pc = (W-np.asarray(origin, float)) @ np.asarray(R, float)
    ok = pc[:, 2] < -0.01
    pz = np.where(ok, pc[:, 2], -1.)
    u = w/2-fx*pc[:, 0]/pz
    v = h/2+fy*pc[:, 1]/pz
    ok &= (u > 4) & (u < w-4) & (v > 4) & (v < h-4)
    ok &= ~((v > h*0.48) & (np.abs(u-w/2) < (v-h*0.48)*0.55+15))     # own finger V at the bottom centre
    if ok.sum() < 300:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.int32)
    if getattr(ctx, '_still_random', False):
        lab = (hsv[..., 1] < 70) & (hsv[..., 2] > 120)
    else:
        lab = (hsv[..., 1] < 50) & (hsv[..., 2] > 140)
    L = lab[v[ok].astype(int), u[ok].astype(int)].astype(np.float32)
    Wp = W[ok, :2]
    half = np.array([LAPTOP_HALF_W, LAPTOP_DEPTH/2])

    def score(cx, cy, a):
        q = np.abs((Wp-[cx, cy]) @ still_rot(a))
        ins = (q[:, 0] < half[0]) & (q[:, 1] < half[1])
        ring = (~ins) & (q[:, 0] < half[0]+.03) & (q[:, 1] < half[1]+.03)
        ni, nr = int(ins.sum()), int(ring.sum())
        if ni < 80 or nr < 40:
            return -9.
        return float(L[ins].mean()-L[ring].mean())
    best = (score(x0, y0, a0), x0, y0, a0)
    for st, span, ast, asp in ((.01, .08, 3., 36.), (.003, .012, 1., 4.)):
        bx, by, ba = best[1:]
        for dx in np.arange(-span, span+1e-9, st):
            for dy in np.arange(-span, span+1e-9, st):
                for da in np.radians(np.arange(-asp, asp+1e-9, ast)):
                    s = score(bx+dx, by+dy, ba+da)
                    if s > best[0]:
                        best = (s, bx+dx, by+dy, ba+da)
    return dict(score=round(float(best[0]), 3), x=round(float(best[1]), 4), y=round(float(best[2]), 4),
                yaw=round(float(best[3]), 4), n=int(ok.sum()), step=int(ctx.steps))


def still_snap(ctx, key, prior=None):
    """Log (and keep in ctx._still) the left-wrist fit; prior from the lpress TCP pose."""
    rec = ctx.memory.setdefault('still', {})
    try:
        lp = getattr(ctx, '_lpress', None)
        if prior is None:
            if not lp or not lp.get('active'):
                return None
            tp = lp['tcp_pose']
            prior = (tp['x_c'], tp['hinge_y']-LAPTOP_DEPTH/2, lp['yaw0'])
        f = still_fit(ctx, prior)
        if not hasattr(ctx, '_still'):
            ctx._still = {}
        ctx._still[key] = f
        rec[key] = f
        return f
    except Exception as error:
        record_error(ctx, 'still_snap_'+key, error)
        return None


def still_refit(ctx, geo):
    """Before the pinch: re-fit, and move the pinch pose by the rigid motion touch -> now (fit bias cancels)."""
    lp = getattr(ctx, '_lpress', None)
    f1 = (getattr(ctx, '_still', None) or {}).get('touch')
    if not lp or not lp.get('active') or f1 is None:
        return
    f2 = still_snap(ctx, 'pinch', prior=(f1['x'], f1['y'], f1['yaw']))
    rec = ctx.memory.setdefault('still', {})
    if f2 is None:
        rec['refit'] = 'no_fit'
        return
    da = float((f2['yaw']-f1['yaw']+math.pi) % (2*math.pi)-math.pi)
    c1, c2 = np.array([f1['x'], f1['y']]), np.array([f2['x'], f2['y']])
    ct = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2])
    Rg = still_rot(float(geo['yaw']))
    g = ct+Rg @ np.array([LAPTOP_HALF_W-GRASP_INSET, LAPTOP_DEPTH/2-GRASP_BACK])
    g2 = c2+still_rot(da) @ (g-c1)
    ct2 = c2+still_rot(da) @ (ct-c1)
    moved = float(np.linalg.norm(g2-g))
    rec['delta'] = dict(dG=round(moved, 4), dx=round(float(g2[0]-g[0]), 4), dy=round(float(g2[1]-g[1]), 4),
                        dyaw_deg=round(math.degrees(da), 1))
    good = min(f1['score'], f2['score']) >= (STILL_SCORE_MIN_RANDOM if getattr(ctx, '_still_random', False)
                                             else STILL_SCORE_MIN)
    rec['geo_before'] = dict(x_c=round(float(geo['x_c']), 4), hinge_y=round(float(geo['hinge_y']), 4),
                             yaw=round(float(geo['yaw']), 4))
    lpr = ctx.memory.setdefault('lpress', {})
    if not (STILL_REFIT and good and STILL_DEAD < moved < STILL_MAX and abs(da) < STILL_MAX_YAW):
        rec['refit'] = 'kept' if STILL_REFIT else 'log_only'
    else:
        rec['refit'] = 'applied'
        geo['x_c'] = float(ct2[0])
        geo['hinge_y'] = float(ct2[1]+LAPTOP_DEPTH/2)
        geo['yaw'] = float(geo['yaw']+da)
        lpr['pose_src'] = str(lpr.get('pose_src'))+'+still'
    # Compare the moved TCP pose with the bias-corrected pre-pinch fit.
    ct = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2])
    gl = np.array([LAPTOP_HALF_W-GRASP_INSET, LAPTOP_DEPTH/2-GRASP_BACK])
    cf = c2-np.asarray(STILL_BIAS, float)
    gerr = cf+still_rot(f2['yaw']) @ gl-(ct+still_rot(float(geo['yaw'])) @ gl)
    err = float(np.linalg.norm(gerr))
    rec['abs'] = dict(err=round(err, 4), ex=round(float(gerr[0]), 4), ey=round(float(gerr[1]), 4),
                      eyaw_deg=round(math.degrees(float(f2['yaw'])-float(geo['yaw'])), 1))
    if (STILL_REFIT and STILL_ABS and f2['score'] >= STILL_ABS_SCORE and STILL_ABS_TOL < err < STILL_ABS_MAX
            and abs(float(f2['yaw'])-float(geo['yaw'])) < STILL_ABS_MAX_YAW):
        rec['abs']['applied'] = True
        geo['x_c'] = float(cf[0])
        geo['hinge_y'] = float(cf[1]+LAPTOP_DEPTH/2)
        geo['yaw'] = float(f2['yaw'])
        lpr['pose_src'] = str(lpr.get('pose_src'))+'+abs'


# ----------------------------------------------------------------------------- first side pinch
CLAMP11_REV = 't0b'














def clamp11_probe(ctx, actions):
    """Yield the supplied actions."""
    for action in actions:
        yield action


DESCENT12_REV = 't5'          # Default descent mode.
DESCENT12_REVS = dict(t0=('off', False, False, False), t1=('reactive', True, False, False), t2=('yaw', True, False, False),
                      t3=('reactive', True, True, False), t4=('yaw', True, True, False), t5=('reactive', True, True, True))
DESCENT12_MODE, DESCENT12_SWEEP, DESCENT12_FIX, DESCENT12_V5 = DESCENT12_REVS[DESCENT12_REV]


def descent12_select(ctx):
    """Select a named descent mode from the run directory, or keep the default."""
    global DESCENT12_REV, DESCENT12_MODE, DESCENT12_SWEEP, DESCENT12_FIX, DESCENT12_V5
    try:
        import os
        path = str(os.environ.get('COAP_EVIDENCE_DIR', ''))
        for rev in sorted(DESCENT12_REVS):
            if 'laptop-dev-descent12-'+rev in path:
                DESCENT12_REV = rev
                DESCENT12_MODE, DESCENT12_SWEEP, DESCENT12_FIX, DESCENT12_V5 = DESCENT12_REVS[rev]
    except Exception as error:
        record_error(ctx, 'descent12_select', error)
DESCENT12_YAW = (45., 30.)       # deg, hand yawed about the vertical toward -fwd (away from +x/+y clutter); fallback
DESCENT12_GRIP = 0.55
DESCENT12_OUT = 0.05             # Offset the yawed descent point along the negative finger axis.
DESCENT12_OUT_X = 0.085
DESCENT12_LAG_IN = 0.020         # Maximum TCP error after the settled in-move before retrying.
DESCENT12_PAD = 0.020            # finger pad half width for the yaw-aware stand clamp
DESCENT12_MAX_SHIFT = 0.012      # larger yaw stand-clamp shift -> next (smaller) yaw / no yaw
DESCENT12_LAG_Z = 0.025          # TCP this far above the target after the descent (+2 frames) or the in-move = blocked
DESCENT12_RISE = 0.08            # retry: straight up from the stalled TCP before yawing
DESCENT12_DIP = 0.04             # sweep: TCP dips this far below min(start, end) z ...
DESCENT12_LOW = TABLE_Z+0.025    # ... or a link3-6 collision sphere bottom below this -> via-high joint move
DESCENT12_VIA = (0.12, 0.22)     # via heights above max(start z, chain[0] z)
DESCENT12_YAW5 = (45., 35., 25.)  # Retry yaw candidates in order; test each finger footprint against the measured rack.
DESCENT12_GRIP5 = 0.8
DESCENT12_RACK_HALF = (0.0685, 0.0265)   # rack footprint half sizes (rack frame x along geo rack_yaw)
DESCENT12_FINGER_R = 0.015       # finger / link8 footprint radius about the tool axis
DESCENT12_RACK_CLEAR = 0.008
DESCENT12_SPLITS = ((3, 4, 5), (0, 1, 2), (0,), (1, 2), (0, 3, 4, 5), (1, 2, 3, 4, 5))  # Joint subsets to move first when crossing IK branches.


def descent12_rack(ctx):
    try:
        geo = ctx.memory.get('geo') or {}
        if geo.get('rack') is None or geo.get('rack_yaw') is None:
            return None
        return np.asarray(geo['rack'][:2], float), float(geo['rack_yaw'])
    except Exception as error:
        record_error(ctx, 'descent12_rack', error)
        return None


def descent12_rack_clear(rack, g, d, out):
    """Min clearance of the lower finger footprint (TCP - s*d, s -.012..+.075, radius FINGER_R) to the rack rectangle
    along the straight in-move out -> g."""
    c, ry = rack
    u, v = np.array([math.cos(ry), math.sin(ry)]), np.array([-math.sin(ry), math.cos(ry)])
    best = 9.
    for t in (0., 0.25, 0.5, 0.75, 1.):
        p = np.asarray(out, float)[:2]+(np.asarray(g, float)[:2]-np.asarray(out, float)[:2])*t
        for s in (-0.012, 0.01, 0.03, 0.05, 0.075):
            r = p-s*np.asarray(d, float)[:2]-c
            q = np.array([abs(float(r @ u))-DESCENT12_RACK_HALF[0], abs(float(r @ v))-DESCENT12_RACK_HALF[1]])
            dist = float(np.linalg.norm(np.maximum(q, 0.))) if q.max() > 0 else float(q.max())
            best = min(best, dist-DESCENT12_FINGER_R)
    return best


def descent12_sweep_path(ctx, arm, path, n=12):
    """descent12_sweep over a piecewise-linear joint path (dip / low relative to the path end points)."""
    kin = ctx.kinematics
    zs, lows = [], []
    for i in range(len(path)-1):
        a, b = np.asarray(path[i], float), np.asarray(path[i+1], float)
        for k in range(0 if i == 0 else 1, n+1):
            j = a+(b-a)*(k/float(n))
            zs.append(float(np.asarray(link_to_tcp(kin.forward(arm, j)), float)[2]))
            try:
                c, r = kin.collision_spheres(arm, j)[:2]
                c, r = np.asarray(c, float).reshape(-1, 3), np.asarray(r, float).ravel()
                lows.append(float(np.min(c[14:, 2]-r[14:])))
            except Exception:
                lows.append(9.)
    trav = max(float(np.abs(np.asarray(path[i+1], float)-np.asarray(path[i], float)).max()) for i in range(len(path)-1))
    return dict(dip=round(min(zs[0], zs[-1])-min(zs), 4), zmin=round(min(zs), 4), low=round(min(lows), 4),
                low_ends=round(min(lows[0], lows[-1]), 4), travel=round(trav, 3))


def descent12_score(sw):
    return min(DESCENT12_DIP-sw['dip'], max(sw['low']-DESCENT12_LOW, sw['low']-sw['low_ends']+0.01))


def descent12_dir(edge, fwd, deg):
    a = math.radians(deg)
    return -math.cos(a)*np.asarray(edge, float)+math.sin(a)*np.asarray(fwd, float)


def descent12_grasp(grasp, edge, stand_edge, deg):
    """Yaw-aware stand clamp: the rotated pad corner reaches PAD*sin(a) further inboard."""
    a = math.radians(abs(deg))
    extra = max(0., 0.0126*math.cos(a)+DESCENT12_PAD*math.sin(a)-0.0126)
    shift = max(0., stand_edge+STAND_CLEAR+extra-float(grasp[0]))/max(float(edge[0]), 0.5)
    return np.asarray(grasp, float)+shift*np.asarray(edge, float), shift


def descent12_out(g, d, edge):
    return g+DESCENT12_OUT_X*np.asarray(edge, float) if DESCENT12_FIX else g-DESCENT12_OUT*d


def descent12_pick(grasp, edge, fwd, stand_edge, rack=None, rec=None):
    if DESCENT12_V5:
        cands = []
        for deg in DESCENT12_YAW5:
            g, shift = descent12_grasp(grasp, edge, stand_edge, deg)
            if shift > DESCENT12_MAX_SHIFT:
                continue
            d = descent12_dir(edge, fwd, deg)
            clear = descent12_rack_clear(rack, g, d, descent12_out(g, d, edge)) if rack is not None else 9.
            cands.append((clear, deg, g, shift, d))
            if rec is not None:
                rec.setdefault('rack_clear', {})[str(int(deg))] = round(clear, 4)
        if not cands:
            return None
        ok = [c for c in cands if c[0] >= DESCENT12_RACK_CLEAR]
        clear, deg, g, shift, d = ok[0] if ok else max(cands, key=lambda c: c[0])
        return deg, g, shift, d, frame(d, [0., 0., 1.])
    for deg in DESCENT12_YAW:
        g, shift = descent12_grasp(grasp, edge, stand_edge, deg)
        if shift <= DESCENT12_MAX_SHIFT:
            d = descent12_dir(edge, fwd, deg)
            return deg, g, shift, d, frame(d, [0., 0., 1.])
    return None


def descent12_setup(ctx, arm, chain, grasp, edge, fwd, stand_edge, q_flat, joints0, pull):
    d12 = dict(grasp=np.asarray(grasp, float), q=q_flat, grip=1.0, out=grasp+APPROACH_OUT*edge, edge=edge, fwd=fwd,
               stand_edge=stand_edge, joints0=joints0, chain0=chain[0], yaw=0., retried=False)
    rec = ctx.memory.setdefault('descent12', {})
    rec.update(mode=DESCENT12_MODE, grasp0=[round(float(v), 4) for v in grasp])
    if DESCENT12_MODE != 'yaw' or pull:
        return d12
    try:
        pick = descent12_pick(grasp, edge, fwd, stand_edge)
        if pick is None:
            rec['yaw_skip'] = 'stand'
            return d12
        deg, g, shift, d, q = pick
        out = descent12_out(g, d, edge)
        chain_a = [(out+[0., 0., 0.07], q), (out, q), (g, q), (g+[0., 0., 0.11], q), (chain[4][0], q)]+list(chain[5:])
        _, _, j0, ok = best_branch(ctx, arm, [('yaw', chain_a)])
        rec['yaw_branch'] = bool(ok)
        if ok and j0 is not None:
            d12.update(grasp=g, q=q, grip=DESCENT12_GRIP, out=out, joints0=wrap_near(ctx, arm, j0), chain0=chain_a[0],
                       yaw=deg)
            rec.update(yaw=deg, shift=round(shift, 4))
    except Exception as error:
        record_error(ctx, 'descent12_setup', error)
    return d12


def descent12_sweep(ctx, arm, start, end, n=16):
    kin = ctx.kinematics
    start, end = np.asarray(start, float), np.asarray(end, float)
    zs, lows = [], []
    for k in range(n+1):
        j = start+(end-start)*(k/float(n))
        zs.append(float(np.asarray(link_to_tcp(kin.forward(arm, j)), float)[2]))
        try:
            c, r = kin.collision_spheres(arm, j)[:2]
            c, r = np.asarray(c, float).reshape(-1, 3), np.asarray(r, float).ravel()
            lows.append(float(np.min(c[14:, 2]-r[14:])))
        except Exception:
            lows.append(9.)
    return dict(dip=round(min(zs[0], zs[-1])-min(zs), 4), zmin=round(min(zs), 4), low=round(min(lows), 4),
                low_ends=round(min(lows[0], lows[-1]), 4), travel=round(float(np.abs(end-start).max()), 3))


def descent12_bad(sw):
    return sw['dip'] > DESCENT12_DIP or (sw['low'] < DESCENT12_LOW and sw['low'] < sw['low_ends']-0.01)


def descent12_walk(ctx, arm, joints, p0, p1, q):
    kin = ctx.kinematics
    joints = np.asarray(joints, float)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    n = max(1, int(math.ceil(float(np.linalg.norm(p1-p0))/(3.*PATH_STEP_M))))
    ok = True
    for k in range(1, n+1):
        wp = p0+(p1-p0)*(k/float(n))
        r = kin.solve(arm, tcp_to_link(wp, q), current_joints=joints, position_tol=.002, rotation_tol=.02,
                      max_starts=3, max_nfev=120, max_joint_step=3.*PATH_JOINT_STEP)
        ok = ok and r['status'] == 'Success'
        joints = np.asarray(r['joint_value'], float)
    return joints, ok


def descent12_joint_approach5(ctx, arm, joints0, p0, q0, grip, rec):
    """Choose a joint-subset or raised path for changing IK branches without dipping.
    If no such sweep clears the table, approach chain[0] in the measured branch."""
    plan = None
    try:
        start = np.asarray(ctx.state[arm+'_arm_joint_state'], float).copy()
        j0 = np.asarray(joints0, float)
        sw = descent12_sweep(ctx, arm, start, j0)
        rec['sweep'] = sw
        if not descent12_bad(sw):
            plan = (None, None, [j0], 0., None)
        else:
            pose = np.asarray(ctx.kinematics.forward(arm, start), float)
            cur, cq = np.asarray(link_to_tcp(pose), float), pose[3:]
            ends = [(None, start, j0, 0., True)]
            for h in DESCENT12_VIA:
                z = max(float(cur[2]), float(p0[2]))+h
                a, b = np.r_[cur[:2], z], np.r_[np.asarray(p0, float)[:2], z]
                ja, oka = descent12_walk(ctx, arm, start, cur, a, cq)
                jb, okb = descent12_walk(ctx, arm, j0, p0, b, q0)
                ends.append((a, ja, jb, h, bool(oka and okb)))
            best, tries = None, []
            for a, ja, jb, h, ok in ends:
                if not ok:
                    continue
                for idx in (None,)+DESCENT12_SPLITS:
                    path = [ja, jb]
                    if idx is not None:
                        jm = np.asarray(ja, float).copy()
                        jm[list(idx)] = np.asarray(jb, float)[list(idx)]
                        path = [ja, jm, jb]
                    sc = descent12_score(descent12_sweep_path(ctx, arm, path))
                    tries.append([h, None if idx is None else list(idx), round(sc, 4)])
                    if best is None or sc > best[0]:
                        best = (sc, a, cq, path[1:], h, idx)
            rec['split_try'] = sorted(tries, key=lambda t: -t[2])[:4]
            if best is not None and best[0] >= 0.:
                plan = best[1:]
                rec['split'] = [best[4], None if best[5] is None else list(best[5])]
    except Exception as error:
        record_error(ctx, 'descent12_sweep5', error)
        plan = None
    stage = ctx.stage
    if plan is None:
        rec['stay'] = True
        ctx.stage = 'pinch_approach_stay'
        yield from ctx.move(arm, np.asarray(p0, float)+[0., 0., 0.06], q0, grip, 20)
        yield from ctx.move(arm, np.asarray(p0, float), q0, grip, 8)
        ctx.stage = stage
        return
    a, cq, joints, h, idx = plan
    if a is None and len(joints) == 1:
        yield from joint_move(ctx, arm, joints[0], grip, 16)
        return
    ctx.stage = 'pinch_approach_via'
    if a is not None:
        yield from ctx.move(arm, a, cq, grip, 12)
    for j in joints:
        yield from joint_move(ctx, arm, j, grip, 16)
    if a is not None:
        yield from ctx.move(arm, np.asarray(p0, float), q0, grip, 10)
    ctx.stage = stage


def descent12_joint_approach(ctx, arm, joints0, p0, q0, grip, rec):
    """IK-safe replacement of joint_move(joints0): if the linear joint sweep dips toward the table, rise in the current
    branch, change branch high above (joint move), then descend in the planned branch to chain[0]."""
    if DESCENT12_V5 and DESCENT12_SWEEP:
        yield from descent12_joint_approach5(ctx, arm, joints0, p0, q0, grip, rec)
        return
    plan = None
    if DESCENT12_SWEEP:
        try:
            start = np.asarray(ctx.state[arm+'_arm_joint_state'], float).copy()
            sw = descent12_sweep(ctx, arm, start, joints0)
            rec['sweep'] = sw
            if descent12_bad(sw):
                pose = np.asarray(ctx.kinematics.forward(arm, start), float)
                cur, cq = np.asarray(link_to_tcp(pose), float), pose[3:]
                best = (min(sw['low'], sw['zmin']-0.05), None)
                for h in DESCENT12_VIA:
                    z = max(float(cur[2]), float(p0[2]))+h
                    a, b = np.r_[cur[:2], z], np.r_[np.asarray(p0, float)[:2], z]
                    ja, oka = descent12_walk(ctx, arm, start, cur, a, cq)
                    jb, okb = descent12_walk(ctx, arm, joints0, p0, b, q0)
                    s2 = descent12_sweep(ctx, arm, ja, jb)
                    score = min(s2['low'], s2['zmin']-0.05)-(0. if oka and okb else 1.)
                    rec.setdefault('via_try', []).append(dict(h=h, ok=bool(oka and okb), sweep=s2))
                    if score > best[0]:
                        best = (score, (a, cq, jb, h))
                plan = best[1]
                if plan is not None:
                    rec['via'] = plan[3]
        except Exception as error:
            record_error(ctx, 'descent12_sweep', error)
            plan = None
    if plan is None:
        yield from joint_move(ctx, arm, joints0, grip, 16)
        return
    a, cq, jb, _ = plan
    stage = ctx.stage
    ctx.stage = 'pinch_approach_via'
    yield from ctx.move(arm, a, cq, grip, 12)
    yield from joint_move(ctx, arm, jb, grip, 16)
    yield from ctx.move(arm, np.asarray(p0, float), q0, grip, 10)
    ctx.stage = stage


def descent12_lag(ctx, arm, target):
    try:
        tcp = np.asarray(ctx.tcp(arm), float)
        return float(tcp[2]-float(target[2])), tcp
    except Exception as error:
        record_error(ctx, 'descent12_lag', error)
        return 0., None


def descent12_retry(ctx, arm, d12, tcp, rec):
    """Blocked descent: rise straight up off the clutter, yaw the hand toward -fwd at the high z, re-descend."""
    pick = descent12_pick(d12['grasp'], d12['edge'], d12['fwd'], d12['stand_edge'], descent12_rack(ctx), rec)
    if pick is None:
        rec['retry_skip'] = 'stand'
        return
    deg, g, shift, d, q = pick
    grip = DESCENT12_GRIP5 if DESCENT12_V5 else DESCENT12_GRIP
    out = descent12_out(g, d, d12['edge'])
    z = max(float(tcp[2])+DESCENT12_RISE, float(out[2])+0.10)
    ctx.stage = 'pinch_approach_retry'
    yield from ctx.move(arm, np.r_[tcp[:2], z], d12['q'], 1.0, 10)
    yield from ctx.move(arm, np.r_[out[:2], z], q, grip, 14)
    yield from ctx.move(arm, out, q, grip, 12)
    d12.update(grasp=g, q=q, grip=grip, out=out, yaw=deg, retried=True)
    rec.update(retry=deg, shift=round(shift, 4))
    yield from ctx.hold(2)
    lag, _ = descent12_lag(ctx, arm, out)
    rec['lag_retry'] = round(lag, 4)
    ctx.stage = 'pinch_approach'


def descent12_reach(ctx, arm, d12):
    """Approach joint move (IK-safe) + descent to the outboard point; reactive mode retries a blocked descent."""
    rec = ctx.memory.setdefault('descent12', {})
    try:
        if d12['joints0'] is not None:
            yield from descent12_joint_approach(ctx, arm, d12['joints0'], d12['chain0'][0], d12['chain0'][1],
                                                d12['grip'], rec)
        else:
            yield from ctx.move(arm, d12['chain0'][0], d12['q'], d12['grip'], 16)
        yield from ctx.move(arm, d12['out'], d12['q'], d12['grip'], 8)
        if DESCENT12_MODE == 'reactive':
            yield from ctx.hold(2)
            lag, tcp = descent12_lag(ctx, arm, d12['out'])
            rec['lag_down'] = round(lag, 4)
            if lag > DESCENT12_LAG_Z and tcp is not None:
                yield from descent12_retry(ctx, arm, d12, tcp, rec)
    except Exception as error:
        record_error(ctx, 'descent12_reach', error)


def descent12_in(ctx, arm, d12):
    """In-move to the pinch point + settle; reactive mode retries once if the TCP is still held high."""
    rec = ctx.memory.setdefault('descent12', {})
    yield from ctx.move(arm, d12['grasp'], d12['q'], d12['grip'], 10)
    yield from ctx.hold(PINCH_SETTLE)
    try:
        if DESCENT12_MODE == 'reactive' and not d12['retried']:
            lag, tcp = descent12_lag(ctx, arm, d12['grasp'])
            rec['lag_in'] = round(lag, 4)
            off = float(np.linalg.norm(tcp-d12['grasp'])) if tcp is not None else 0.
            rec['off_in'] = round(off, 4)
            if DESCENT12_FIX and not DESCENT12_V5 and tcp is not None and lag <= DESCENT12_LAG_Z and off > DESCENT12_LAG_IN:
                ctx.stage = 'pinch_approach_back'
                yield from ctx.move(arm, d12['out'], d12['q'], d12['grip'], 8)
                tcp = np.asarray(ctx.tcp(arm), float)
                lag = 1.
            elif DESCENT12_FIX and tcp is not None and lag > DESCENT12_LAG_Z:
                ctx.stage = 'pinch_approach_back'
                yield from ctx.move(arm, d12['out'], d12['q'], d12['grip'], 8)
                tcp = np.asarray(ctx.tcp(arm), float)
            if lag > DESCENT12_LAG_Z and tcp is not None:
                yield from descent12_retry(ctx, arm, d12, tcp, rec)
                if d12['retried']:
                    yield from ctx.move(arm, d12['grasp'], d12['q'], d12['grip'], 10)
                    yield from ctx.hold(PINCH_SETTLE)
    except Exception as error:
        record_error(ctx, 'descent12_in', error)
    try:
        tcp = np.asarray(ctx.tcp(arm), float)
        rec['close_err'] = [round(float(v), 4) for v in tcp-d12['grasp']]
        ctx.memory['store_plan']['grasp'] = [float(v) for v in d12['grasp']]
    except Exception as error:
        record_error(ctx, 'descent12_close', error)


# ----------------------------------------------------------------------------- lid regrasp
RECLOSE12_REV = 't1'
RECLOSE12_REGRASP = True
RECLOSE12_EMPTY = 0.006
RECLOSE12_REGRASPS = 2
RECLOSE12_MIN_DEG = 24.
RECLOSE12_BACK_DEG = 6.
RECLOSE12_DR = 0.010
RECLOSE12_OPEN = 0.5
RECLOSE12_ARC_SLOW = 0


def reclose12_jaw(ctx, arm='right'):
    try:
        return float(np.ravel(ctx.state[arm+'_ee_joint_state'])[0])
    except Exception:
        return 1.0


def reclose12_knots(label):
    for lab, knots in FRONT_VARIANTS:
        if lab == label:
            return knots
    return FRONT_VARIANTS[0][1]


def reclose12_arc(geo, theta, knots, r):
    """Arc waypoints (lid angle, (TCP, quat)) from theta (exclusive) to the arc end for pinch distance r."""
    end = math.degrees(math.asin(float(np.clip(FRONT_END_DZ/r, 0., 1.))))
    n = max(1, int(math.ceil((float(theta)-end)/FRONT_ARC_STEP)))
    return [(float(a), front_frame(geo, float(a), front_alpha(float(a), knots), r=r)[:2])
            for a in np.linspace(float(theta), end, n+1)[1:]]


def reclose12_regrasp(ctx, arm, geo, p_cur, q_cur, x_cur, theta, knots, r, rec, why):
    """Open part-way, slide the fingers out along their axis past the lid's +x side edge, re-insert at lid angle
    theta (r from the hinge) and shut.  Returns (TCP, quat, held)."""
    ctx.stage = 'reclose12_open'
    yield from ctx.move(arm, p_cur, q_cur, RECLOSE12_OPEN, 5)
    ctx.stage = 'reclose12_out'
    yield from ctx.move(arm, p_cur-FRONT_PRE*x_cur, q_cur, RECLOSE12_OPEN, 8)
    p, q, x = front_frame(geo, theta, front_alpha(theta, knots), r=r)
    ctx.stage = 'reclose12_pre'
    yield from ctx.move(arm, p-FRONT_PRE*x, q, RECLOSE12_OPEN, 8)
    ctx.stage = 'reclose12_insert'
    yield from ctx.move(arm, p, q, RECLOSE12_OPEN, 10)
    ctx.stage = 'reclose12_close'
    yield from ctx.grip(arm, 0.0, duration=11)
    yield from ctx.hold(3)
    w = reclose12_jaw(ctx, arm)
    rec.append(dict(why=why, k=int(ctx.steps), theta=round(float(theta), 1), r=round(float(r), 3), jaw=round(w, 4)))
    return p, q, w >= RECLOSE12_EMPTY


def reclose12_close_lid(ctx, geo):
    """Close the lid along the arc, with optional jaw-feedback regrasp and parallel-arm motion."""
    arm = 'right'
    start_angle = geo.get('lid_angle', ARC_START_DEG)
    variants = front_variants(geo, start_angle)
    alpha, poses, joints0, ok = front_select(ctx, arm, variants)
    ctx.memory['lid_plan'] = dict(alpha=alpha, branch_ok=ok, rev=FRONT7_REV, end_deg=round(front_arc_end_deg(), 2))
    mem = ctx.memory.setdefault('reclose12', {})
    rec = mem.setdefault('regrasp', [])
    knots = reclose12_knots(alpha)
    frames = FRONT_ARC_FRAMES
    if RECLOSE12_ARC_SLOW and int((ctx.memory.get('parallel') or {}).get('lid_start', -1)) == 0:
        frames = int(RECLOSE12_ARC_SLOW)
    mem['arc_frames'] = frames
    ctx.stage = 'lid_approach'
    if joints0 is not None:
        yield from joint_move(ctx, arm, joints0, 1.0, 20)
    else:
        yield from ctx.move(arm, poses[0][0], poses[0][1], 1.0, 20)
    yield from ctx.move(arm, poses[1][0], poses[1][1], 1.0, 9)
    ctx.stage = 'lid_insert'
    yield from ctx.move(arm, poses[2][0], poses[2][1], 1.0, 12)
    ctx.stage = 'lid_close_jaws'
    yield from ctx.grip(arm, 0.0, duration=11)
    yield from ctx.hold(3)
    p_cur, q_cur = poses[2]
    r = FRONT_R
    todo = list(zip(front_arc_angles(start_angle)[1:], poses[3:]))
    budget = RECLOSE12_REGRASPS if RECLOSE12_REGRASP else 0
    mem['jaw_close'] = round(reclose12_jaw(ctx, arm), 4)
    if budget and mem['jaw_close'] < RECLOSE12_EMPTY:
        theta = ARC_START_DEG+3. if abs(float(start_angle)-(ARC_START_DEG+3.)) > 5. else float(start_angle)-6.
        x_cur = front_frame(geo, float(start_angle), front_alpha(float(start_angle), knots))[2]
        p_cur, q_cur, _ = yield from reclose12_regrasp(ctx, arm, geo, p_cur, q_cur, x_cur, theta, knots, r, rec,
                                                       'close')
        budget -= 1
        todo = reclose12_arc(geo, theta, knots, r)
    ctx.stage = 'lid_arc'
    i = 0
    while i < len(todo):
        theta, (p, q) = todo[i]
        try:
            yield from ctx.move(arm, p, q, 0.0, frames)
        except Exception as error:
            ctx.memory.setdefault('arc_errors', []).append(repr(error)[:200])
        p_cur, q_cur = p, q
        i += 1
        if budget and theta >= RECLOSE12_MIN_DEG and i < len(todo) and reclose12_jaw(ctx, arm) < RECLOSE12_EMPTY:
            budget -= 1
            th = min(float(theta)+RECLOSE12_BACK_DEG, float(start_angle))
            x_cur = front_frame(geo, float(theta), front_alpha(float(theta), knots), r=r)[2]
            r = FRONT_R-RECLOSE12_DR
            p_cur, q_cur, _ = yield from reclose12_regrasp(ctx, arm, geo, p_cur, q_cur, x_cur, th, knots, r, rec,
                                                           'arc')
            ctx.stage = 'lid_arc'
            todo = reclose12_arc(geo, th, knots, r)
            i = 0
    yield from ctx.hold(4)
    ctx.stage = 'lid_hold_for_push'
    p_end, q_end = p_cur, q_cur
    ctx.memory['lid_hold'] = dict(position=np.asarray(p_end).tolist(), quaternion=np.asarray(q_end).tolist())
    try:
        meas = np.asarray(ctx.tcp(arm), float)
        ctx.memory['lid_hold']['measured'] = meas.round(4).tolist()
        ctx.memory['lid_hold']['err_mm'] = ((meas-np.asarray(p_end, float))*1000.).round(1).tolist()
    except Exception as error:
        record_error(ctx, 'lid_hold_measure', error)
    mem['jaw_hold'] = round(reclose12_jaw(ctx, arm), 4)












def reclose12_probe(ctx, actions):
    """Yield the supplied actions."""
    for action in actions:
        yield action


# ----------------------------------------------------------------------------- side-pinch recovery
PINCH13_REV = 't4'            # Default side-pinch mode.
PINCH13_REVS = dict(t0=dict(), t1=dict(repush=True), t2=dict(repinch=True), t3=dict(repush=True, repinch=True, safe=True),
                    t4=dict(repush=True, safe=True, keepyaw=True))
PINCH13_SCORE = 0.85          # wrist-fit contrast needed to act on a wide fit (= STILL_ABS_SCORE)
PINCH13_MAX_YAW = math.radians(40.)
PINCH13_MIN_OV = 0.020        # Minimum fitted overhang before the side pinch; re-push below this value.
PINCH13_PUSH_OUT = 0.040      # re-push start this far outside the fitted -x side edge
PINCH13_PUSH_MIN = 0.030
PINCH13_PUSH_MAX = 0.170
PINCH13_FIT_TOL = 0.020       # take a confident wide fit when its pinch point is this far from the pose
PINCH13_TILTS = (45., 60., 35.)
PINCH13_PUSH_Z = 0.861        # TCP height for the re-push.
PINCH13_BACK = 0.030


def pinch13_select(ctx):
    """Select a named side-pinch mode from the run directory, or keep the default."""
    global PINCH13_REV
    try:
        import os
        path = str(os.environ.get('COAP_EVIDENCE_DIR', ''))
        for rev in sorted(PINCH13_REVS):
            if 'laptop-dev-pinch13-'+rev+'-' in path:
                PINCH13_REV = rev
        ctx.memory.setdefault('pinch13', {})['rev'] = PINCH13_REV
    except Exception as error:
        record_error(ctx, 'pinch13_select', error)


def pinch13_on(key):
    return bool(PINCH13_REVS.get(PINCH13_REV, {}).get(key))


def pinch13_priors(ctx, geo):
    """Fit priors: current pose, right-TCP pose, pre-push pose (stalled push) and their midpoint."""
    lp = getattr(ctx, '_lpress', None)
    yaw0 = float(lp['yaw0']) if lp else float(geo['yaw'])
    priors = [('geo', float(geo['x_c']), float(geo['hinge_y'])-LAPTOP_DEPTH/2, float(geo['yaw']))]
    tcp = None
    if lp:
        tp = lp['tcp_pose']
        tcp = np.array([tp['x_c'], tp['hinge_y']-LAPTOP_DEPTH/2], float)
        priors.append(('tcp', float(tcp[0]), float(tcp[1]), yaw0))
    cmd = ctx.memory.get('geo_after_push_cmd')
    push = ctx.memory.get('push') or {}
    if cmd and push.get('delta') is not None:
        pre = np.array([cmd['x_c'], cmd['hinge_y']-LAPTOP_DEPTH/2], float)
        pre = pre-float(push['delta'])*np.array([math.cos(yaw0), math.sin(yaw0)])
        priors.append(('pre', float(pre[0]), float(pre[1]), yaw0))
        if tcp is not None:
            priors.append(('mid', float((pre[0]+tcp[0])/2), float((pre[1]+tcp[1])/2), yaw0))
    return priors


def pinch13_fit(ctx, geo, key, reuse=None):
    "Select the best left-wrist fit over the candidate starting poses."
    rec = ctx.memory.setdefault('pinch13', {}).setdefault('fit_'+key, {})
    cands, used = [], []
    if reuse is not None:
        cands.append(('reuse', reuse))
        used.append((reuse['x'], reuse['y'], reuse['yaw']))
        rec['reuse'] = [reuse['score'], reuse['x'], reuse['y'], round(math.degrees(reuse['yaw']), 1)]
    for name, x, y, a in pinch13_priors(ctx, geo):
        if any(math.hypot(x-u[0], y-u[1]) < 0.03 and abs(a-u[2]) < math.radians(10.) for u in used):
            continue
        used.append((x, y, a))
        f = None
        try:
            f = still_fit(ctx, (x, y, a))
        except Exception as error:
            record_error(ctx, 'pinch13_fit', error)
        rec[name] = None if f is None else [f['score'], f['x'], f['y'], round(math.degrees(f['yaw']), 1)]
        if f is not None:
            cands.append((name, f))
            used.append((f['x'], f['y'], f['yaw']))
    if not cands:
        return None
    name, f = max(cands, key=lambda c: c[1]['score'])
    ok = bool(f['score'] >= PINCH13_SCORE and abs(f['yaw']) < PINCH13_MAX_YAW)
    rec.update(best=name, ok=ok, step=int(ctx.steps))
    return dict(f, src=name) if ok else None


def pinch_slab_edges(ctx, geo, camera):
    """Find both outboard boundaries of the dark support surface in one synchronized image."""
    if camera not in ctx.vision:
        return [], []
    rgb = np.ascontiguousarray(ctx.vision[camera]['color'][..., :3], dtype=np.uint8)
    h, w = rgb.shape[:2]
    origin, rotation, fx, fy = ctx.perception.camera_geometry(camera, ctx.state, (h, w))
    detection = cv2.createLineSegmentDetector().detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[0]
    if detection is None:
        return [], []
    uv = detection[:, 0].reshape(-1, 2, 2)
    uv = uv[np.linalg.norm(uv[:, 1]-uv[:, 0], axis=1) > 9.]
    if not len(uv):
        return [], []
    rays = np.dstack(((uv[:,:,0]-w/2)/fx, -(uv[:,:,1]-h/2)/fy, -np.ones(uv.shape[:2]))) @ rotation.T
    sample_id = (int(ctx.steps), camera)
    def candidates(reference, sign):
        height, yaw, half_depth = STAND_TOP_Z, 0., .16
        # The pose prior gates the search; only measured line coordinates enter the result.
        good_rays = np.all(rays[:,:,2] < -0.05, axis=1)
        distance = np.divide(height-origin[2], rays[:,:,2], out=np.zeros(rays.shape[:2]),
                             where=np.abs(rays[:,:,2]) > 1e-6)
        ends = origin + rays*distance[:,:,None]
        delta = ends[:,1,:2]-ends[:,0,:2]
        slope = np.divide(delta[:,0], delta[:,1], out=np.full(len(delta), np.inf),
                          where=np.abs(delta[:,1]) > .012)
        with np.errstate(invalid='ignore'):
            at_y = ends[:,0,0] + slope*(reference[1]-ends[:,0,1])
        center = ends[:,:,:2].mean(axis=1)
        usable = (good_rays & np.all(distance > 0., axis=1) & (np.abs(at_y-reference[0]) < .065)
                  & (np.abs(np.arctan(slope) + yaw) < math.radians(20.))
                  & (np.abs(center[:,1]-reference[1]) < half_depth)
                  & (np.abs(delta[:,1]) < 2.4*half_depth))
        result = []
        for i in np.flatnonzero(usable):
            # Check inside/outside colour on both sides, along the visible part of the line.
            probe = ends[i,0] + np.array([.2, .4, .6, .8])[:,None]*(ends[i,1]-ends[i,0])
            normal = np.array([1., -slope[i], 0.])
            normal /= np.linalg.norm(normal)
            probes = np.concatenate([probe-sign*.006*normal, probe+sign*.006*normal])
            local = (probes-origin) @ rotation
            pixels = np.rint(np.column_stack((w/2-fx*local[:,0]/local[:,2],
                                              h/2+fy*local[:,1]/local[:,2]))).astype(int)
            if np.any(pixels < 0) or np.any(pixels >= [w,h]):
                continue
            if camera != 'cam_head' and np.any((pixels[:,1] > h*.48) &
                    (np.abs(pixels[:,0]-w/2) < (pixels[:,1]-h*.48)*.55+15)):
                continue
            inner, outer = np.split(rgb[pixels[:,1], pixels[:,0]].astype(float), 2)
            contrast = np.max(np.abs(inner-outer), axis=1)
            material = (inner.max(axis=1)<95) & (outer.max(axis=1)>inner.max(axis=1)+15)
            if np.count_nonzero(material & (contrast>20)) < 3:
                continue
            intercept = float(ends[i,0,0]-slope[i]*ends[i,0,1])
            result.append((sample_id, np.asarray(origin), float(slope[i]), intercept, abs(delta[i,1])))
        return result

    sy = float(geo['hinge_y'])-LAPTOP_DEPTH/2
    cx = float(geo['stand_x'])
    return candidates((cx-STAND_HALF_X, sy), -1), candidates((cx+STAND_HALF_X, sy), 1)


def pinch_slab_observe(ctx, geo):
    observations = getattr(ctx, '_pinch_slab', [])
    y = float(geo['hinge_y']-LAPTOP_DEPTH/2)
    for camera in ('cam_head','cam_left_wrist','cam_right_wrist'):
        left, right = pinch_slab_edges(ctx, geo, camera)
        for key, eye, rs, rb, rl in right:
            for _, _, ls, lb, ll in left:
                slope = (rs+ls)/2
                width = ((rs-ls)*y+rb-lb)/math.sqrt(1+slope*slope)
                if abs(width-2*STAND_HALF_X)>.025 or abs(math.atan(rs)-math.atan(ls))>.18:
                    continue
                # Balance both visible edges; fitting the known width suppresses
                # the side wall and its shadow when the surface ends are short.
                strength = min(rl,ll)/(1+abs(width-2*STAND_HALF_X)/.008)
                if strength>.008:
                    b = (rb + lb + 2*STAND_HALF_X*math.sqrt(1+slope*slope))/2
                    observations.append((key,eye,slope,b,strength))
    ctx._pinch_slab = observations


def pinch_edge_consensus(lines, y, multiview):
    """Fuse spatially agreeing segments, with at most one vote per camera and time."""
    best = None
    for _, _, slope, intercept, _ in lines:
        group = {}
        for key, origin, s, b, length in lines:
            if abs((s-slope)*y+b-intercept) > .009 or abs(np.arctan(s)-np.arctan(slope)) > .13:
                continue
            if key not in group or group[key][3] < length:
                group[key] = (origin, s, b, length)
        if multiview and len({frame for frame, _ in group}) < 2:
            continue
        votes = list(group.values())
        baseline = max(np.linalg.norm(a[0]-b[0]) for a in votes for b in votes)
        cameras = {camera for _, camera in group}
        if multiview and (len(cameras) < 2 or baseline < .04):
            continue
        if not multiview and 'cam_head' not in cameras and baseline < .04:
            continue
        weights = np.array([v[3] for v in votes])
        quality = (len(cameras), weights.sum())
        if best is None or quality > best[0]:
            params = np.average(np.array([(s,b) for _,s,b,_ in votes]), axis=0, weights=weights)
            best = quality, params
    return None if best is None else best[1]


def pinch_lid_marks(view):
    """Find small dark marks surrounded by smooth, contrasting cover material."""
    rgb, origin, rotation, fx, fy = view
    h,w=rgb.shape[:2]
    dark = np.ascontiguousarray((rgb.max(axis=2)<48).astype(np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(dark,8)
    result=[]
    for i,(x,y,width,height,area) in enumerate(stats[1:],1):
        if area<12 or width<3 or height<3 or min(x,y)<3 or x+width>w-3 or y+height>h-3:
            continue
        if not .32 < area/(width*height) or max(width,height)>max(h,w)*.14:
            continue
        pixels=np.array([centroids[i], [x,y], [x+width,y+height]])
        rays=np.column_stack(((pixels[:,0]-w/2)/fx,-(pixels[:,1]-h/2)/fy,-np.ones(3))) @ rotation.T
        if np.any(rays[:,2]>-.12):continue
        world=origin+rays*((STILL_Z-origin[2])/rays[:,2,None])
        diameter=np.linalg.norm(world[2,:2]-world[1,:2])
        if not .005 < diameter < .038:continue
        pad=max(2,int(.22*max(width,height)))
        xa,ya=max(x-pad,0),max(y-pad,0)
        xb,yb=min(x+width+pad,w),min(y+height+pad,h)
        patch=rgb[ya:yb,xa:xb]
        rim=np.ones(patch.shape[:2],bool)
        rim[y-ya:y-ya+height,x-xa:x-xa+width]=False
        color=np.median(patch[rim],axis=0)
        if color.max()<60 or np.median(np.max(np.abs(patch[rim]-color),axis=1))>22:
            continue
        result.append((world[0,:2],color,area))
    return result

def pinch_match_marks(cameras, lo, hi):
    """Triangulate matching cover features to set the observation plane and measure its appearance."""
    observations={}
    for camera,samples in cameras.items():
        view=samples[-1]
        marks=[]
        for xy,color,area in pinch_lid_marks(view):
            if np.all((xy>lo)&(xy<hi)):
                ray=np.r_[xy, STILL_Z]-view[1]
                ray/=np.linalg.norm(ray)
                marks.append((xy,color,area,ray,view[1]))
        observations[camera]=marks
    best=None
    for marks in observations.values():
        for seed,_,_,_,_ in marks:
            matches={}
            for camera,others in observations.items():
                near=[m for m in others if np.linalg.norm(m[0]-seed)<LAPTOP_DEPTH/4]
                if near:
                    matches[camera]=max(near,key=lambda m:m[2])
            if len(matches)<2: continue
            projections=[np.eye(3)-np.outer(m[3],m[3]) for m in matches.values()]
            normal=sum(projections)
            if np.linalg.cond(normal)>100: continue
            pt=np.linalg.solve(normal,sum(P@m[4] for P,m in zip(projections,matches.values())))
            distances=[np.linalg.norm(P@(pt-m[4])) for P,m in zip(projections,matches.values())]
            if max(distances)>.008 or abs(pt[2]-STILL_Z)>LAPTOP_DEPTH/4: continue
            quality=(len(matches),min(m[2] for m in matches.values()),-max(distances))
            if best is None or quality>best[0]:
                best=quality,pt,{k:m[1] for k,m in matches.items()}
    return (None,{}) if best is None else best[1:]


def pinch_views(ctx):
    views = {}
    for camera in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
        if camera in ctx.vision:
            image = np.asarray(ctx.vision[camera]['color'][..., :3], np.uint8)
            origin, rotation, fx, fy = ctx.perception.camera_geometry(camera, ctx.state, image.shape)
            views[camera] = (image.copy(), np.array(origin), np.array(rotation), fx, fy)
    return int(ctx.steps), views


def pinch_rectified(view, xyz):
    """Rectify the image onto the lid plane using the camera pose of this exposure."""
    image, origin, rotation, fx, fy = view
    local = (xyz-origin) @ rotation
    h, w = image.shape[:2]
    z = np.where(local[:,:,2] < -.015, local[:,:,2], np.nan)
    u, v = w/2-fx*local[:,:,0]/z, h/2+fy*local[:,:,1]/z
    valid = (u>=1) & (v>=1) & (u<w-2) & (v<h-2)
    rgb = cv2.remap(image, np.where(valid,u,-1).astype('f'), np.where(valid,v,-1).astype('f'), cv2.INTER_LINEAR)
    return rgb.astype('f'), valid


def pinch_side_scores(rgb, valid, axis, sign, half_span, center_offset, spacing, material):
    """Score an oriented rim from colour change across it and uniform material just inside it."""
    inner = np.roll(rgb, sign*2, axis=axis)
    deep = np.roll(rgb, sign*4, axis=axis)
    outer = np.roll(rgb, -sign*2, axis=axis)
    contrast = np.linalg.norm(inner-outer, axis=2)
    texture = np.linalg.norm(inner-deep, axis=2)
    score = np.clip((contrast-.65*texture)/80., 0., 1.)
    # The planar cover reflects ambient light; both light and dark finishes are valid.
    score *= np.clip(inner.max(axis=2)/35., 0., 1.)
    if material is not None:
        distance = np.max(np.abs(inner-material), axis=2)
        score *= np.clip(1.4-distance/70., 0., 1.)
    mask = valid & np.roll(valid,sign*4,axis=axis) & np.roll(valid,-sign*2,axis=axis)
    if axis == 0:
        mask[:4,:] = False
        mask[-4:,:] = False
    else:
        mask[:,:4] = False
        mask[:,-4:] = False
    size = 2*int(.82*half_span/spacing)+1
    kernel = (size,1) if axis == 0 else (1,size)
    def average(array):
        return cv2.boxFilter(array.astype('f'), -1, kernel, borderType=cv2.BORDER_CONSTANT)
    seen = average(mask)
    edge = average(score*mask)/np.maximum(seen, .35)
    edge[seen < .30] = 0
    offset = sign*int(round(center_offset/spacing))
    out = np.roll(edge, -offset, axis=axis)
    index = [slice(None), slice(None)]
    index[axis] = slice(-offset,None) if offset>0 else slice(None,-offset)
    out[tuple(index)] = 0
    return out


def pinch_cover_contrast(rgb, valid, material, spacing):
    """Check that the proposed footprint encloses observed cover colour instead of background."""
    if material is None:
        return np.zeros(valid.shape, dtype='f')
    diff = np.max(np.abs(rgb-material), axis=2)
    membership = np.clip(1.35-diff/65., 0., 1.)*valid
    half = np.array([LAPTOP_HALF_W, LAPTOP_DEPTH/2])
    def box_sum(values, margin):
        kernel = tuple(2*np.rint((half+margin)/spacing).astype(int)+1)
        return cv2.boxFilter(values.astype('f'),-1,kernel,normalize=False,borderType=cv2.BORDER_CONSTANT)
    inner = box_sum(membership, -.006)
    seen = box_sum(valid, -.006)
    outer = box_sum(membership, .019)-box_sum(membership, .004)
    ring = box_sum(valid, .019)-box_sum(valid, .004)
    return np.maximum(0.,inner/np.maximum(seen,150.) - outer/np.maximum(ring,100.))


def pinch_lid_pose(frames, geo, seeds):
    """Register the physical cover rectangle to edge evidence from independent optical centers."""
    cameras = {}
    for step, views in frames:
        for camera, view in views.items():
            cameras.setdefault(camera, []).append(view)
    if len({step for step,_ in frames}) < 2 or len(cameras) < 2:
        return None
    entries = list(cameras)
    if max(np.linalg.norm(cameras[a][-1][1]-cameras[b][-1][1]) for a in entries for b in entries) < .04:
        return None
    # Center bounds are the union of the observed/pushed poses and a physical half-width.
    # They gate the search only. Neither coordinates nor residuals from a seed are scores.
    seeds = np.array(seeds, float)
    lo = seeds[:,:2].min(axis=0) - [LAPTOP_HALF_W,.075]
    hi = seeds[:,:2].max(axis=0) + [LAPTOP_HALF_W,.075]
    mark, materials = pinch_match_marks(cameras, lo, hi)
    height = STILL_Z
    if mark is not None:
        height = mark[2]
        lo = np.maximum(lo, mark[:2]-[LAPTOP_HALF_W*.72,LAPTOP_DEPTH*.4])
        hi = np.minimum(hi, mark[:2]+[LAPTOP_HALF_W*.72,LAPTOP_DEPTH*.4])
    mid = (lo+hi)/2
    base_yaw = float(geo['yaw'])
    spacing = .003
    radius = float(np.linalg.norm(hi-lo)/2 + np.hypot(LAPTOP_HALF_W,LAPTOP_DEPTH/2)+.02)
    coord = np.arange(-radius, radius+spacing, spacing)
    x, y = np.meshgrid(coord, coord)
    local = np.dstack((x,y))
    def at_angle(yaw):
        xy = local @ still_rot(yaw).T + mid
        xyz = np.dstack((xy, np.full(x.shape, height)))
        scores, cover = [], []
        for name, samples in cameras.items():
            rects = [pinch_rectified(view, xyz) for view in samples]
            # Repeated exposures in the same optical pose count as one camera vote.
            rgb = np.median(np.stack([a for a,_ in rects]), axis=0).astype('f')
            valid = np.logical_and.reduce([b for _,b in rects])
            sides = [pinch_side_scores(rgb,valid,axis,sign,span,offset,spacing,materials.get(name))
                     for axis,span,offset in ((1,LAPTOP_DEPTH/2,LAPTOP_HALF_W),(0,LAPTOP_HALF_W,LAPTOP_DEPTH/2))
                     for sign in (-1,1)]
            scores.append(sides)
            cover.append(pinch_cover_contrast(rgb, valid, materials.get(name), spacing))
        scores = np.asarray(scores)
        ranked = np.sort(scores,axis=0)
        best_side = ranked[-1]
        # Two parallel edges identify one coordinate. Both orientations must be
        # supported, and independent cameras must observe part of the rectangle.
        supported = ((best_side[:2].max(axis=0)>.38) & (best_side[2:].max(axis=0)>.38) &
                     ((best_side>.34).sum(axis=0)>=3) & ((scores.max(axis=1)>.42).sum(axis=0)>=2) &
                     np.all((xy>=lo)&(xy<=hi),axis=2))
        if mark is None:
            # Without a triangulated material cue, require a complete rectangle
            # and independent support for two sides before acting on its pose.
            supported &= (best_side.min(axis=0)>.30) & ((ranked[-2]>.34).sum(axis=0)>=2)
        quality = best_side.sum(axis=0)+.65*ranked[-2].sum(axis=0)+2*np.sum(cover,axis=0)
        quality[~supported] = -1.
        v,u = np.unravel_index(quality.argmax(),quality.shape)
        return float(quality[v,u]), xy[v,u], yaw, scores[:,:,v,u]
    fits = [at_angle(a) for a in base_yaw+np.radians(np.arange(-32.,33.,4.))]
    best = max(fits,key=lambda item:item[0])
    if best[0] <= 0:
        return None
    quality, center, yaw, scores = max([best]+[at_angle(best[2]+math.radians(i)) for i in (-2.,-1.,1.,2.)],
                                      key=lambda item:item[0])
    detail = dict(lid_source='triangulated_mark_and_outline' if mark is not None else 'outline_only',
                  lid_plane_z=round(float(height),4), frame_steps=[step for step,_ in frames],
                  side_order=['left','right','front','back'],
                  side_scores={k:row.round(2).tolist() for k,row in zip(cameras,scores)})
    return quality, center, yaw, detail




def pinch_overhang_measure(ctx, geo, fit, rec):
    """Measure the two visible edges at the actual pinch orientation; the robot only supplies search seeds."""
    seeds = [[geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2, geo['yaw']]]
    for _, x, y, angle in pinch13_priors(ctx, geo):
        seeds.append([x, y, angle])
    if fit is not None:
        seeds.append([fit['x'],fit['y'],fit['yaw']])
    # The intended position after the first push is another coarse search region.
    # Its edge is never returned as a measurement.
    goal_center = geo['stand_x'] + STAND_HALF_X + PUSH_OVERHANG - LAPTOP_HALF_W
    seeds.append([goal_center, seeds[0][1], geo['yaw']])
    frames = []
    def capture():
        frames.append(pinch_views(ctx))
        pinch_slab_observe(ctx, geo)
    capture()
    yield from ctx.hold(1)
    capture()
    body = pinch_lid_pose(frames, geo, seeds)
    if body is None:
        rec['measurement'] = 'laptop_unresolved'
        return None
    quality, center, yaw, detail = body
    rec.update(lid_pose_score=round(quality,3), **detail)
    support = pinch_edge_consensus(ctx._pinch_slab, center[1], multiview=False)
    if support is None:
        rec['measurement'] = 'slab_unresolved'
        return None
    normal = np.array([math.cos(yaw), math.sin(yaw)])
    rim_center = center + LAPTOP_HALF_W*normal
    pinch = rim_center + (LAPTOP_DEPTH/2-geo.get('grasp_back', GRASP_BACK))*np.array([-normal[1],normal[0]])
    gap = float(pinch[0]-np.polyval(support, pinch[1]))
    mid_gap = rim_center[0]-np.polyval(support, rim_center[1])
    need = float((PUSH_OVERHANG-mid_gap)/max(.7,normal[0]-support[0]*normal[1]))
    geo['pinch_slab_line'] = support.tolist()
    rec.update(measurement='rgb_edges', support_line=support.tolist())
    return center, yaw, gap, need


def pinch_slab_x(geo, y):
    line = geo.get('pinch_slab_line')
    if line is not None:
        return float(np.polyval(line, y))
    return float(geo.get('stand_x', PRIOR['stand_x']))+STAND_HALF_X


def pinch13_set(geo, c, yaw):
    geo['x_c'] = float(c[0])
    geo['hinge_y'] = float(c[1]+LAPTOP_DEPTH/2)
    geo['yaw'] = float(yaw)


def pinch13_apply(geo, c, yaw, rec):
    """Take the fitted pose when its pinch point disagrees with the current pose (any yaw below PINCH13_MAX_YAW)."""
    gl = np.array([LAPTOP_HALF_W-GRASP_INSET, LAPTOP_DEPTH/2-GRASP_BACK])
    ct = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2], float)
    err = float(np.linalg.norm(c+still_rot(yaw) @ gl-(ct+still_rot(float(geo['yaw'])) @ gl)))
    rec['apply_err'] = round(err, 4)
    if err > PINCH13_FIT_TOL or abs(yaw-float(geo['yaw'])) > math.radians(8.):
        pinch13_set(geo, c, yaw)
        rec['applied'] = True


def pinch13_repush(ctx, geo, c, yaw, need, rec):
    """Left: leave the lid, push the fitted laptop along its own +x to the target overhang, press the lid again
    (re-lock) and re-fit from the new press pose."""
    lp = ctx._lpress
    t = tempo_state(ctx)
    R3 = rot_z(yaw)
    out = R3[:, 0]
    centre = np.array([c[0], c[1], 0.])
    delta = float(np.clip(need, PINCH13_PUSH_MIN, PINCH13_PUSH_MAX))
    start = centre+R3 @ np.array([-LAPTOP_HALF_W-PINCH13_PUSH_OUT, 0., 0.])
    start[2] = PINCH13_PUSH_Z if pinch13_on('safe') else 0.857
    end = start+(delta+PINCH13_PUSH_OUT)*out
    radial = centre[:2]-np.array([-0.30, -0.45])
    radial /= np.linalg.norm(radial)
    q_push = None
    for tilt in PINCH13_TILTS:
        tr = math.radians(tilt)
        q = quat_from_axes(np.r_[radial*math.cos(tr), -math.sin(tr)], np.r_[-radial[1], radial[0], 0.])
        if (reachable(ctx, 'left', start+[0., 0., 0.08], q) and reachable(ctx, 'left', start, q)
                and reachable(ctx, 'left', end, q)):
            q_push = q
            break
    c_new = centre[:2]+delta*out[:2]
    rad2 = c_new-np.array([-0.30, -0.45])
    rad2 /= np.linalg.norm(rad2)
    tp = math.radians(LPRESS_TILT)
    q_press = quat_from_axes(np.r_[rad2*math.cos(tp), -math.sin(tp)], np.r_[-rad2[1], rad2[0], 0.])
    point = c_new+still_rot(yaw) @ np.array([-LAPTOP_HALF_W+LPRESS_A, -LAPTOP_DEPTH/2+LPRESS_B])
    press = np.r_[point, LPRESS_TOP_Z+LPRESS_TIP-LPRESS_DEPTH]
    hover = press+[0., 0., LPRESS_CLEAR+0.01]
    lift = end-LPRESS_BACK*out
    lift[2] = hover[2]
    rp = rec.setdefault('repush', {})
    rp.update(delta=round(delta, 4), need=round(need, 4), start=start.round(4).tolist(), end=end.round(4).tolist(),
              tilt=None if q_push is None else tilt, step=int(ctx.steps))
    if q_push is None or not (reachable(ctx, 'left', hover, q_press) and reachable(ctx, 'left', press, q_press)):
        rp['status'] = 'unreachable'
        return False
    keep = ctx.stage
    lp['active'] = False
    t['overlay']['left'] = None
    dict.pop(t['lock'], 'left', None)
    try:
        ctx.stage = 'pinch13_repush_lift'
        tcp = np.asarray(ctx.tcp('left'), float)
        yield from ctx.move('left', tcp+[0., 0., 0.06], lp['q'], 0.0, 6)
        ctx.stage = 'pinch13_repush_over'
        yield from ctx.move('left', start+[0., 0., 0.08], q_push, 0.0, 14)
        yield from ctx.move('left', start, q_push, 0.0, 8)
        ctx.stage = 'pinch13_repush_slide'
        for fraction in (0.33, 0.66, 1.0):
            yield from ctx.move('left', start+(end-start)*fraction, q_push, 0.0, 12)
        yield from ctx.hold(2)
        pinch13_set(geo, c_new, yaw)
        ctx.stage = 'pinch13_repress'
        if pinch13_on('safe'):
            back = end-PINCH13_BACK*out
            yield from ctx.move('left', back, q_push, 0.0, 6)
            lift = back+[0., 0., 0.06]
        yield from ctx.move('left', lift, q_push, 0.0, 6)
        yield from ctx.move('left', hover, q_press, 0.0, 9)
        yield from ctx.move('left', press, q_press, 0.0, 6)
        dict.__setitem__(t['lock'], 'left', np.asarray(ctx.joint_targets['left'], float).copy())
        lp.update(q=q_press, q_push=q_push, lift=lift, hover=hover, touch=press, press=press, yaw0=float(yaw),
                  j_press=np.asarray(ctx.joint_targets['left'], float).copy(),
                  tcp_pose=dict(x_c=float(c_new[0]), hinge_y=float(c_new[1]+LAPTOP_DEPTH/2)))
        ctx.stage = keep
        lp['active'] = True
        rp['status'] = 'pressed'
    except Exception as error:
        record_error(ctx, 'pinch13_repush', error)
        rp['status'] = 'error'
        lp['active'] = False
        ctx.stage = keep
        yield from ctx.home('left', duration=16, grip=1.0)
        return False
    try:
        f = still_fit(ctx, (float(c_new[0]), float(c_new[1]), float(yaw)))
        rp['fit'] = None if f is None else [f['score'], f['x'], f['y'], round(math.degrees(f['yaw']), 1)]
        measured = yield from pinch_overhang_measure(ctx, geo, f, rp)
        if measured is not None:
            center, angle, _, _ = measured
            pinch13_apply(geo, center, angle, rp)
    except Exception as error:
        record_error(ctx, 'pinch13_refit', error)
    return True


def pinch13_precheck(ctx, geo):
    """Fit the laptop from several priors before the first pinch. Re-push a short overhang or take a confident updated fit."""
    rec = ctx.memory.setdefault('pinch13', {})
    lp = getattr(ctx, '_lpress', None)
    if not lp or not lp.get('active'):
        rec['pre'] = 'no_press'
        return
    f = pinch13_fit(ctx, geo, 'pre', reuse=(getattr(ctx, '_still', None) or {}).get('pinch'))
    pre = rec['pre'] = {}
    measured = yield from pinch_overhang_measure(ctx, geo, f, pre)
    if measured is None:
        pre.setdefault('measurement', 'no_fit')
        return
    c, yaw, ov, need = measured
    pre.update(ov=round(ov, 4), need=round(need, 4), c=c.round(4).tolist(), yaw_deg=round(math.degrees(yaw), 1))
    pushed = False
    if ov < PINCH13_MIN_OV:
        pushed = yield from pinch13_repush(ctx, geo, c, yaw, need, rec)
    if not pushed and (rec.get('repush') or {}).get('status') != 'error':
        if pinch13_on('keepyaw') and getattr(ctx, '_still_random', False):
            yaw = float(geo['yaw'])
        pinch13_apply(geo, c, yaw, rec['pre'])


def pinch13_repinch(ctx, geo, grasp, q_g, jaw_width):
    """After an empty close, rise, refit the laptop, and retry the side pinch while maintaining the lid press."""
    rec = ctx.memory.setdefault('pinch13', {})
    w = float(ctx.memory.get('pinch_width', 1.0))
    rec['first_pw'] = round(w, 4)
    if w >= REGRASP_WIDTH:
        return None
    arm = 'right'
    rec['repinch'] = 'start'
    try:
        ctx.stage = 'pinch_approach_p13open'
        yield from ctx.grip(arm, 1.0, duration=6)
        yield from ctx.move(arm, np.asarray(grasp, float)+[0.06, 0., 0.11], q_g, 1.0, 12)
        f = pinch13_fit(ctx, geo, 're')
        retry = rec['re'] = {}
        measured = yield from pinch_overhang_measure(ctx, geo, f, retry)
        if measured is not None:
            c, yaw, ov, need = measured
            retry.update(ov=round(ov, 4), need=round(need, 4), c=c.round(4).tolist(),
                         yaw_deg=round(math.degrees(yaw), 1))
            lp = getattr(ctx, '_lpress', None)
            pushed = False
            if ov < PINCH13_MIN_OV and lp and lp.get('active'):
                pushed = yield from pinch13_repush(ctx, geo, c, yaw, need, rec)
            if not pushed:
                pinch13_set(geo, c, yaw)
        R = rot_z(geo['yaw'])
        edge, fwd = R[:, 0], R[:, 1]
        centre = np.array([geo['x_c'], geo['hinge_y']-LAPTOP_DEPTH/2, 0.])
        back = float(geo.get('grasp_back', GRASP_BACK))
        g0 = centre+R @ np.array([LAPTOP_HALF_W-GRASP_INSET, LAPTOP_DEPTH/2-back, 0.])
        g0[2] = CLAMSHELL_Z
        stand_edge = pinch_slab_x(geo, g0[1])
        g0 = g0+max(0., stand_edge+STAND_CLEAR-float(g0[0]))/max(float(edge[0]), 0.5)*edge
        pick = descent12_pick(g0, edge, fwd, stand_edge, descent12_rack(ctx), rec.setdefault('pick', {}))
        if pick is not None:
            deg, g, shift, d, q = pick
            grip = DESCENT12_GRIP5 if DESCENT12_V5 else DESCENT12_GRIP
            out = descent12_out(g, d, edge)
        else:
            deg, g, q, grip = 0., g0, frame(-edge, [0., 0., 1.]), 1.0
            out = g0+APPROACH_OUT*edge
        ctx.stage = 'pinch_approach_p13'
        yield from ctx.move(arm, out+[0., 0., 0.08], q, grip, 14)
        yield from ctx.move(arm, out, q, grip, 8)
        yield from ctx.hold(2)
        yield from ctx.move(arm, g, q, grip, 10)
        yield from ctx.hold(PINCH_SETTLE)
        ctx.stage = 'pinch_close'
        yield from ctx.grip(arm, 0.0, duration=16)
        yield from ctx.hold(4)
        ctx.memory['pinch_width'] = round(jaw_width(), 4)
        rec['repinch'] = dict(yaw=float(deg), g=np.asarray(g, float).round(4).tolist(), pw=ctx.memory['pinch_width'])
        return np.asarray(g, float), q, edge, fwd
    except Exception as error:
        record_error(ctx, 'pinch13_repinch', error)
        rec['repinch'] = 'error'
        return None

# ----------------------------------------------------------------------------- storage of the held laptop
STORE13_REV = 't1'            # Default storage mode.
STORE13_REVS = dict(t0={}, t1=dict(low_tilt=True, fit_prior=True), t2=dict(low_tilt=True, arc=True),
                    t3=dict(low_tilt=True, fit_prior=True, arc=True))
STORE13_LOW_TILT_MAX = 40.     # Maximum tilt for accepting a level-hanging fit.
STORE13_LOW_TOL = 0.02         # ... lowest point within [model+PRIOR_DH-tol, model+tol] of the swing model
STORE13_FIT_SHORT = 0.06       # Retain the fitted tilt for partial outlines with a short side below INHAND_SHORT[0].
STORE13_FIT_SHIFT = (-0.009, 0.011)
STORE13_ARC_FROM = 0.4         # Start checking the camera after this fraction of the levelling arc.
STORE13_ARC_TILT = 6.          # ... a held laptop seen at most this tilt ...
STORE13_ARC_HIGH = 0.905       # ... with its top at least this high (seated top ~0.896) is lowered:
STORE13_TOP_GOAL = 0.896       # TCP down by top - goal + press
STORE13_ARC_PRESS = 0.008
STORE13_ARC_FRAMES = 8
STORE13 = {}                  # active revision flags (store13_select)


def store13_select(ctx):
    """Select a named storage mode from the run directory, or keep the default."""
    global STORE13_REV
    try:
        import os
        path = str(os.environ.get('COAP_EVIDENCE_DIR', ''))
        for rev in sorted(STORE13_REVS):
            if 'laptop-dev-store13-'+rev+'-' in path:
                STORE13_REV = rev
    except Exception as error:
        record_error(ctx, 'store13_select', error)
    STORE13.clear()
    STORE13.update(STORE13_REVS.get(STORE13_REV, {}))










def store13_probe(ctx, actions):
    """Yield the supplied actions."""
    for action in actions:
        yield action


def store13_inhand(ctx, info, tag):
    if not STORE13.get('low_tilt') or not isinstance(info, dict) or info.get('status') != 'implausible':
        return info
    try:
        dims = [float(d) for d in (info.get('rect_dims') or [0., 0.])[:2]]
        tilt = float(info.get('tilt_deg', -1.))
        low = [float(v) for v in (info.get('lowest_point') or [0., 0.])[:2]]
        centre = [float(v) for v in (info.get('front_centre_raw') or [0., 0.])[:2]]
        far = np.array([2.*LAPTOP_HALF_W-GRASP_INSET, -(LAPTOP_DEPTH-GRASP_BACK)])
        th = math.radians(tilt)
        model_h = float(-far[0]*math.sin(th)+far[1]*math.cos(th))
        ok = (INHAND_LONG[0] <= dims[0] <= INHAND_LONG[1] and INHAND_SHORT[0] <= dims[1] <= INHAND_SHORT[1] and
              0. <= tilt <= STORE13_LOW_TILT_MAX and -0.12 <= centre[0] <= 0.24 and
              model_h+PRIOR_DH-STORE13_LOW_TOL <= low[1] <= model_h+STORE13_LOW_TOL and
              (float(info.get('sigma', 1.)) < 0 or tilt < LEVEL_TILT_DEG))
        ctx.memory.setdefault('store13', {})['inhand_'+tag] = dict(
            step=int(ctx.steps), tilt=round(tilt, 1), low_h=round(low[1], 4), model_h=round(model_h, 4),
            dims=[round(d, 3) for d in dims], accepted=bool(ok))
        if ok:
            info = dict(info)
            info['status'] = 'ok'
            info['store13'] = 'low_tilt'
    except Exception as error:
        record_error(ctx, 'store13_inhand', error)
    return info


def store13_prior(geo, info):
    try:
        if not STORE13.get('fit_prior') or not isinstance(info, dict) or info.get('status') != 'implausible':
            return None
        dims = [float(d) for d in (info.get('rect_dims') or [0., 0.])[:2]]
        tilt = float(info.get('tilt_deg', -1.))
        low = [float(v) for v in (info.get('lowest_point') or [0., 0.])[:2]]
        centre = [float(v) for v in (info.get('front_centre_raw') or [0., 0.])[:2]]
        if not (INHAND_LONG[0] <= dims[0] <= INHAND_LONG[1] and STORE13_FIT_SHORT <= dims[1] < INHAND_SHORT[0] and
                20. <= tilt <= 80. and INHAND_LOW_H[0] <= low[1] <= INHAND_LOW_H[1] and -0.12 <= centre[0] <= 0.24
                and float(info.get('sigma', 1.)) < 0):
            return None
        back = float(geo.get('grasp_back', GRASP_BACK))
        far = np.array([2.*LAPTOP_HALF_W-GRASP_INSET, -(LAPTOP_DEPTH-back)])
        near = np.array([-GRASP_INSET, -(LAPTOP_DEPTH-back)])
        c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
        shift = np.array([0., PRIOR_DH])+np.asarray(STORE13_FIT_SHIFT, float)
        lo = np.array([far[0]*c+far[1]*s, -far[0]*s+far[1]*c])+shift
        hi = np.array([near[0]*c+near[1]*s, -near[0]*s+near[1]*c])+shift
        return dict(status='ok', low_corner=lo.tolist(), high_corner=hi.tolist(), front_centre=(0.5*(lo+hi)).tolist(),
                    tilt_deg=tilt, sigma=-1., source='fit_tilt')
    except Exception:
        return None


def store13_arc(ctx, geo, path, slot, q_up):
    "Returns True when it lowered (pinch_and_store then skips the rest)."
    rec = ctx.memory.setdefault('store13', {}).setdefault('arc', dict(i=0, checks=[]))
    rec['i'] += 1
    total = max(1, list(path.get('stages') or []).count('pivot_level'))
    if rec['i'] < STORE13_ARC_FROM*total or rec.get('decision'):
        return False
    check = dict(status='error')
    try:
        check = seat_check(ctx, geo, slot)
    except Exception as error:
        record_error(ctx, 'store13_arc', error)
    try:
        width = float(np.ravel(ctx.state['right_ee_joint_state'])[0])
    except Exception:
        width = 0.
    rec['checks'].append([int(ctx.steps), check.get('tilt_deg'), check.get('z_top'), round(width, 4)])
    if width <= HELD_GRIP or check.get('status') != 'ok':
        return False
    tilt, z_top = float(check['tilt_deg']), float(check['z_top'])
    if tilt > STORE13_ARC_TILT or z_top < STORE13_ARC_HIGH:
        return False
    drop = float(np.clip(z_top-STORE13_TOP_GOAL+STORE13_ARC_PRESS, 0.01, 0.06))
    target = np.asarray(ctx.tcp('right'), float)-[0., 0., drop]
    rec.update(decision='lower', step=int(ctx.steps), drop=round(drop, 4), tilt=tilt, z_top=z_top)
    mark(ctx, 'store13_lower')
    ctx.stage = 'store13_lower'
    yield from ctx.move('right', target, q_up, 0.0, STORE13_ARC_FRAMES)
    yield from ctx.hold(2)
    path['poses'] = [(target, STORE13_ARC_FRAMES)]
    return True
