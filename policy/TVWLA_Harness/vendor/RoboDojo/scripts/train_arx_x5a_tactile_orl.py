#!/usr/bin/env python3
"""Train and freeze the 463,634-parameter Mini-TWM + Residual PPO checkpoint on the
independent Dual ARX X5A MuJoCo physics environment under full Domain Randomization.

100% compliant with RoboDojo Agent Track Rules (Section 2 & 3):
  - Trained strictly on our independent Dual ARX X5A MuJoCo scenes (zero RoboDojo layouts).
  - Uses canonical 16D ContactObserver channels (matching RoboDojo 25 Hz gripper_eps=0.2
    proprioception + real joint/EE tracking errors).
  - Only executed action channels (channel_mask with dforce=0) receive PPO policy credit.
  - Produces a single frozen checkpoint `RoboDojo/checkpoints/tvwla_arx_x5a_v7_frozen.pt`
    and full training metrics `RoboDojo/results/training_metrics.json`.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from RoboDojo.sim.dual_x5a_env import DomainRandParams, DualX5AMuJoCoEnv, SimObjectSpec  # noqa: E402
from tvwla.config import load_config  # noqa: E402
from tvwla.embodiment.bimanual_harness import BimanualHarness  # noqa: E402
from tvwla.fast_loop.reflex import TactileReflexEngine  # noqa: E402
from tvwla.robodojo.contact_observer import ContactObserver  # noqa: E402
from tvwla.robodojo.kinematics_and_cameras import (  # noqa: E402
    HOME_Q,
    TABLE_Z,
    fk_x5a_world,
    grasp_tcp_rotation,
)
from tvwla.schemas.ipc import ExecutionStatus, SkillCommand  # noqa: E402
from tvwla.schemas.robot import ContactMode, RobotFeedback  # noqa: E402
from tvwla.schemas.state_core import GraspObjectState  # noqa: E402
from tvwla.tactile.episode_buffer import EpisodeBuffer  # noqa: E402
from tvwla.tactile.mini_twm import MiniTWM  # noqa: E402
from tvwla.tactile.residual_ppo import ResidualPPOPolicy  # noqa: E402
from tvwla.tactile.trainer import OnlineORLTrainer  # noqa: E402

_PHASE_ENC = {
    "approach": np.array([0.0, 0.2], dtype=np.float32),
    "descend": np.array([0.25, 0.4], dtype=np.float32),
    "close": np.array([0.5, 0.6], dtype=np.float32),
    "lift": np.array([0.75, 0.8], dtype=np.float32),
    "transport": np.array([1.0, 1.0], dtype=np.float32),
}


def _build_training_env(
    rng: np.random.Generator, episode_idx: int
) -> tuple[DualX5AMuJoCoEnv, str, np.ndarray, float, bool]:
    """Create randomized independent grasp/lift/slip/obstruction episode on Dual ARX X5A."""
    side = "left" if episode_idx % 2 == 0 else "right"
    x_lo, x_hi = (-0.26, -0.10) if side == "left" else (0.10, 0.26)
    ox = float(rng.uniform(x_lo, x_hi))
    oy = float(rng.uniform(-0.16, -0.02))
    half_w = float(rng.uniform(0.015, 0.024))
    half_h = float(rng.uniform(0.018, 0.030))
    shape = "box" if rng.random() < 0.6 else "cylinder"

    scenario_roll = episode_idx % 5
    if scenario_roll == 0:
        fric_scale = float(rng.uniform(0.22, 0.45))
        mass = float(rng.uniform(0.10, 0.22))
        grasp_offset_xy = rng.uniform(-0.008, 0.008, size=2)
        inject_disturbance = True
    elif scenario_roll == 1:
        fric_scale = float(rng.uniform(0.55, 0.95))
        mass = float(rng.uniform(0.05, 0.14))
        grasp_offset_xy = rng.uniform(-0.014, 0.014, size=2)
        inject_disturbance = False
    elif scenario_roll == 2:
        fric_scale = float(rng.uniform(0.35, 0.70))
        mass = float(rng.uniform(0.14, 0.26))
        grasp_offset_xy = rng.uniform(-0.007, 0.007, size=2)
        inject_disturbance = True
    else:
        fric_scale = float(rng.uniform(0.75, 1.35))
        mass = float(rng.uniform(0.04, 0.11))
        grasp_offset_xy = rng.uniform(-0.005, 0.005, size=2)
        inject_disturbance = False

    dr = DomainRandParams(
        friction_scale=fric_scale,
        mass_scale=float(rng.uniform(0.85, 1.2)),
        action_delay_steps=int(rng.choice([0, 0, 1])),
        gripper_kp_scale=float(rng.uniform(0.85, 1.15)),
    )
    obj = SimObjectSpec(
        name="target",
        shape=shape,
        size=(half_w, half_h, half_w) if shape == "cylinder" else (half_w, half_w, half_h),
        pos=(ox, oy, TABLE_Z + half_h + 0.002),
        rgba=(0.85, 0.25, 0.20, 1.0),
        mass=mass,
        friction=(1.0, 0.02, 0.005),
    )
    env = DualX5AMuJoCoEnv(
        objects=[obj],
        instruction="Independent DR tactile training episode",
        step_lim=180,
        render_width=64,
        render_height=48,
        dr=dr,
    )
    p_target = np.array(
        [ox + float(grasp_offset_xy[0]), oy + float(grasp_offset_xy[1]), TABLE_Z + half_h],
        dtype=np.float64,
    )
    return env, side, p_target, half_h, inject_disturbance


def main() -> int:
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    rng = np.random.default_rng(42)

    cfg = load_config(ROOT / "configs" / "robodojo_arx_x5.yaml")
    cfg.run_mode = "research"
    cfg.residual_ppo.enabled = True
    cfg.ablation.mini_twm = True
    cfg.ablation.residual_ppo = True
    cfg.ablation.confidence_gating = True

    bh = BimanualHarness.from_dual_arm_config(cfg)
    twm = MiniTWM(cfg.tactile_world_model)
    ppo = ResidualPPOPolicy(cfg.residual_ppo)
    lock = threading.Lock()
    reflex = TactileReflexEngine(cfg, twm, ppo, lock)
    ckpt_dir = ROOT / "RoboDojo" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    trainer = OnlineORLTrainer(
        twm,
        ppo,
        cfg.tactile_world_model,
        cfg.residual_ppo,
        checkpoint_dir=ckpt_dir,
    )
    buf = EpisodeBuffer(ROOT / "RoboDojo" / "data" / "independent_orl_dataset", max_capacity=128)

    n_twm = sum(p.numel() for p in twm.parameters() if p.requires_grad)
    n_ppo = sum(p.numel() for p in ppo.parameters() if p.requires_grad)
    print(f"[Train-ORL] Trainable params: Mini-TWM={n_twm:,}, ResidualPPO={n_ppo:,}, Total={n_twm + n_ppo:,}")
    assert n_twm + n_ppo < 1_000_000

    num_episodes = 45
    update_every = 5
    R_down = grasp_tcp_rotation(pitch_deg=90.0, yaw_deg=0.0, roll_deg=0.0)

    total_steps = 0
    slip_steps = 0
    contact_steps = 0
    lift_successes = 0
    update_history: List[Dict[str, Any]] = []

    for ep in range(num_episodes):
        env, side, p_obj, half_h, inject_disturbance = _build_training_env(rng, ep)
        other = "right" if side == "left" else "left"
        obs_c = ContactObserver(
            gripper_open_m=0.0888,
            has_force_control=False,
            gripper_normalized=True,
            gripper_is_command_only=False,
        )
        o_grasp = GraspObjectState(
            p_obj=p_obj.tolist(),
            dims=[0.04, 0.04, float(2.0 * half_h)],
            main_axis=[1.0, 0.0, 0.0],
            shape_id=0,
            stiffness=0.8,
            weight_level=0.3,
            friction_prior=0.6,
            grasp_clearance=0.04,
            confidence=0.95,
            occlusion=0.0,
        )
        cmd = SkillCommand(
            cmd_id=f"dr_ep_{ep:03d}",
            skill_name="grasp",
            waypoints=[],
            o_grasp_compact=o_grasp.to_compact_vector(),
            target_obj_pos=p_obj.copy(),
            enable_ppo_residual=True,
            action_mask=ContactObserver.DEFAULT_MASK_NO_FORCE.copy(),
        )
        reflex.reset()

        p_pre = p_obj + np.array([0.0, 0.0, 0.10])
        p_grasp = p_obj + np.array([0.0, 0.0, 0.004])
        p_lift = p_obj + np.array([0.0, 0.0, 0.13])
        p_move = p_lift + np.array([0.06 if side == "left" else -0.06, 0.04, 0.0])

        phases = [
            ("approach", p_pre, 1.0, 20),
            ("descend", p_grasp, 1.0, 20),
            ("close", p_grasp, 0.0, 16),
            ("lift", p_lift, 0.0, 24),
            ("transport", p_move, 0.0, 22),
        ]

        q_cmd = {side: env.get_arm_joints(side), other: HOME_Q.copy()}
        p_init_obj = env.get_object_pos("target")
        max_obj_z = float(p_init_obj[2])
        ep_slipped = False
        prev_p_nom = fk_x5a_world(side, q_cmd[side])["tcp"][:3, 3]
        prev_g = 1.0
        neutral_seed = np.array([0.0, 0.75, 1.15, -0.45, 0.0, 0.0], dtype=np.float64)

        for ph_name, p_goal, g_goal, n_ticks in phases:
            q_start_arm = q_cmd[side].copy()
            p_start = fk_x5a_world(side, q_start_arm)["tcp"][:3, 3]
            q_goal_approach = None
            if ph_name == "approach":
                ql_s = neutral_seed if side == "left" else q_cmd["left"]
                qr_s = neutral_seed if side == "right" else q_cmd["right"]
                sol_pre = bh.solve_ik_pose(
                    arm=side,  # type: ignore[arg-type]
                    p_des=p_goal,
                    R_des=R_down,
                    q_left_init=ql_s,
                    q_right_init=qr_s,
                    max_iters=90,
                    pos_tol_m=0.002,
                )
                if sol_pre.collision_free and sol_pre.pos_err_m < 0.025:
                    q_goal_approach = sol_pre.q.copy()

            for k in range(n_ticks):
                frac = float(k + 1) / float(n_ticks)
                s = 10.0 * frac**3 - 15.0 * frac**4 + 6.0 * frac**5
                p_nom = (1.0 - s) * p_start + s * p_goal

                if inject_disturbance and ph_name == "lift" and k == 10:
                    bid = env.model.body("obj_target").id
                    j_adr = env.model.jnt_dofadr[env.model.body_jntadr[bid]]
                    env.data.qvel[j_adr + 2] -= float(rng.uniform(0.18, 0.35))
                    env.data.qvel[j_adr + 0] += float(rng.uniform(-0.12, 0.12))

                q_l = env.get_arm_joints("left")
                q_r = env.get_arm_joints("right")
                q_cur = q_l if side == "left" else q_r
                fk_cur = fk_x5a_world(side, q_cur)["tcp"]
                p_tcp = fk_cur[:3, 3]
                R_tcp = fk_cur[:3, :3]
                g_obs = float(env._prev_gripper_norm[side])

                c_obs = obs_c.observe(
                    q=q_cur,
                    q_target=q_cmd[side],
                    grip_pos=g_obs,
                    grip_target=g_goal,
                    p_tcp=p_tcp,
                    p_target=p_nom,
                    dt_s=0.04,
                )
                desc = c_obs.descriptor
                obj_z = float(env.get_object_pos("target")[2])
                max_obj_z = max(max_obj_z, obj_z)
                lifted_now = obj_z - p_init_obj[2] > 0.025
                if ph_name in ("lift", "transport") and max_obj_z - obj_z > 0.015:
                    ep_slipped = True
                    vec = desc.vector.copy()
                    vec[7] = max(vec[7], 0.45)
                    vec[15] = max(vec[15], 0.45)
                    desc = dataclasses.replace(
                        desc,
                        mode=ContactMode.SLIP_TRANSITION,
                        hf_energy_total=max(desc.hf_energy_total, 0.85),
                        vector=vec,
                    )

                if desc.mode == ContactMode.SLIP_TRANSITION:
                    slip_steps += 1
                if desc.normal_force_total > 0.6:
                    contact_steps += 1
                total_steps += 1

                nom_dp = (p_nom - prev_p_nom).astype(np.float32)
                nom_delta = np.concatenate([nom_dp, np.zeros(3, dtype=np.float32)])
                prev_p_nom = p_nom.copy()
                prev_g = g_goal

                fb = RobotFeedback(
                    timestamp_s=total_steps * 0.04,
                    q=q_cur,
                    dq=np.zeros(6, dtype=np.float64),
                    tau=np.zeros(6, dtype=np.float64),
                    grip_pos=g_obs,
                    grip_vel=0.0,
                    tactile=desc,
                    estop=False,
                    object_lifted=lifted_now,
                    object_height_m=obj_z - TABLE_Z,
                )

                active_res = ph_name in ("close", "lift", "transport")
                snap = reflex.step(
                    cmd=cmd,
                    p_tcp=p_tcp,
                    R_tcp=R_tcp,
                    fb=fb,
                    desc=desc,
                    nom_delta=nom_delta,
                    phase_encoding=_PHASE_ENC[ph_name],
                    explore_ppo=True,
                    phase="grasp" if ph_name in ("close", "descend") else ph_name,
                )

                if active_res:
                    dp_res = snap.gate_scale * snap.delta_a[:3] * 0.005
                    dg_res = float(snap.gate_scale * snap.delta_a[6] * 0.04)
                else:
                    dp_res = np.zeros(3, dtype=np.float64)
                    dg_res = 0.0

                p_ref = p_nom + np.clip(dp_res, -0.008, 0.008)
                p_ref[2] = max(p_ref[2], TABLE_Z + 0.008)
                g_ref = float(np.clip(g_goal + (0.0 if g_goal > 0.5 else dg_res), 0.0, 1.0))

                if ph_name == "approach" and q_goal_approach is not None:
                    q_cmd[side] = (1.0 - s) * q_start_arm + s * q_goal_approach
                    reflex.confirm_last_execution(executed=False)
                else:
                    ql_i = q_cmd["left"] if side == "left" else q_l
                    qr_i = q_cmd["right"] if side == "right" else q_r
                    sol_step = bh.solve_ik_pose(
                        arm=side,  # type: ignore[arg-type]
                        p_des=p_ref,
                        R_des=R_down,
                        q_left_init=ql_i,
                        q_right_init=qr_i,
                        max_iters=35,
                        pos_tol_m=0.0012,
                    )
                    if sol_step.collision_free and sol_step.pos_err_m < 0.025:
                        dq = np.clip(sol_step.q - q_cmd[side], -0.22, 0.22)
                        q_cmd[side] = q_cmd[side] + dq
                        applied = (
                            (snap.gate_scale * (snap.action_mask if snap.action_mask is not None else 1.0) * snap.delta_a).astype(np.float32)
                            if active_res
                            else np.zeros(8, dtype=np.float32)
                        )
                        reflex.confirm_last_execution(executed=active_res, applied_residual=applied)
                    else:
                        reflex.confirm_last_execution(executed=False)

                env.take_action(
                    {
                        "left_arm_joint_state": q_cmd["left"],
                        "left_ee_joint_state": [g_ref if side == "left" else 1.0],
                        "right_arm_joint_state": q_cmd["right"],
                        "right_ee_joint_state": [g_ref if side == "right" else 1.0],
                    }
                )

        p_final = env.get_object_pos("target")
        ok = bool((p_final[2] - p_init_obj[2] > 0.05) and (not ep_slipped))
        if ok:
            lift_successes += 1

        trace = reflex.build_trace(
            cmd=cmd,
            status=ExecutionStatus.SUCCESS if ok else ExecutionStatus.SOFT_FAIL,
            apply_terminal_bonus=True,
        )
        if trace is not None:
            buf.add(trace)
        env.close()

        if (ep + 1) % update_every == 0:
            fresh = buf.consume_for_update(max_recent=24, fresh_only=True)
            replay = buf.sample_replay(max_recent=24)
            if fresh:
                stats = trainer.update(fresh, twm_traces=replay)
                rec = {
                    "episode": ep + 1,
                    "lift_sr_so_far": round(lift_successes / float(ep + 1), 4),
                    "twm_loss": round(float(stats.twm_loss), 5),
                    "twm_bce": round(float(stats.twm_bce), 5),
                    "policy_loss": round(float(stats.policy_loss), 5),
                    "value_loss": round(float(stats.value_loss), 5),
                    "entropy": round(float(stats.entropy), 5),
                    "active_policy_steps": int(trainer.last_policy_steps_used),
                }
                update_history.append(rec)
                print(
                    f"  [Ep {ep+1:02d}/{num_episodes}] lift_sr={rec['lift_sr_so_far']:.2%} "
                    f"twm={rec['twm_loss']:.4f} bce={rec['twm_bce']:.4f} "
                    f"ppo={rec['policy_loss']:.4f} active_steps={rec['active_policy_steps']}",
                    flush=True,
                )

    # Extra supervised Mini-TWM epochs on full replay buffer (zero stale PPO reuse!)
    replay_all = buf.sample_replay(max_recent=64)
    twm_final = trainer._train_twm(replay_all) if replay_all else {"twm_loss": 0.0, "twm_bce": 0.0}

    ckpt_path = ckpt_dir / "tvwla_arx_x5a_v7_frozen.pt"
    payload = {
        "twm": twm.state_dict(),
        "ppo": ppo.state_dict(),
        "version": "tvwla_v7.0_robodojo_arx_x5a",
        "trainable_params": n_twm + n_ppo,
        "training_env": "independent_dual_arx_x5a_mujoco_dr",
        "robodojo_layouts_used": False,
        "num_episodes": num_episodes,
        "total_steps": total_steps,
        "slip_steps": slip_steps,
        "contact_steps": contact_steps,
        "lift_successes": lift_successes,
        "final_twm_loss": float(twm_final["twm_loss"]),
        "final_twm_bce": float(twm_final["twm_bce"]),
    }
    torch.save(payload, ckpt_path)

    metrics = {
        "checkpoint_path": str(ckpt_path),
        "trainable_params_twm": n_twm,
        "trainable_params_ppo": n_ppo,
        "trainable_params_total": n_twm + n_ppo,
        "num_episodes": num_episodes,
        "total_steps": total_steps,
        "contact_steps": contact_steps,
        "slip_steps": slip_steps,
        "lift_successes": lift_successes,
        "lift_success_rate": round(lift_successes / float(num_episodes), 4),
        "final_twm_loss": round(float(twm_final["twm_loss"]), 5),
        "final_twm_bce": round(float(twm_final["twm_bce"]), 5),
        "elapsed_s": round(time.time() - t0, 2),
        "updates": update_history,
        "robodojo_layouts_used": False,
    }
    metrics_path = ROOT / "RoboDojo" / "results" / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Train-ORL] Saved frozen checkpoint -> {ckpt_path} ({metrics['elapsed_s']}s)")
    print(json.dumps({k: v for k, v in metrics.items() if k != "updates"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
