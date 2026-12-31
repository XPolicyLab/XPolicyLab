# Development log

This is the public development record for **KnowinAgent-Uni 1.1** (`KnowinAgent_Uni`, `knowin-agent` 1.1.0). The runtime, adapter, prompts, and tests in this tree are that release. See the accompanying technical report ([arXiv:2612.01893](https://arxiv.org/abs/2612.01893)) for architectural details.

## 1. Versions and evolution

All releases below share the same reasoning model, API protocol, and unmodified perception checkpoints (`Ruicheng/moge-3-vitg` and `facebook/sam3`, SHA-256 pinned in `docs/perception-services.md`), with zero model finetuning:

| Version | Milestone | Scope and task-agnostic changes |
| --- | --- | --- |
| `v0.1` | Phase 1 · 2026-10 | Early bimanual coding-agent prototype validating high-level planning with short closed-loop Python programs (archived; rewritten cleanly for `v0.2`). |
| `v0.2` | Phase 2 · 2026-10 | Clean-room modular architecture: read-only Docker container isolation, `t=0` proprioceptive base calibration, SO(3) interpolation, 6-link bimanual capsule collision checks, stereo/monocular scale calibration, and offline unit test suite. |
| `v0.3` | Phase 3 · 2026-11 | Analytical URDF self-occlusion filtering, zero-step 3D measurement primitives, contact resistance telemetry, clamping-margin grip/drop physics, tactile supported-release probing, dither insertion, dynamic strike, kinematic tracking, independent Visual Critic, and test-time RGB-only **video-to-skill** (`DemoVideoAnalyzer` + `synthesize_episode_skill` / `run_skill`). |
| `v1.0` | Phase 4 · 2026-12 | Frozen submission release (`knowin-agent` 1.0.0): clutter-safe support-plane calibration, flush fingertip clearance with IK surface-clip diagnostics, seated-hold release, planar outline geometry (`outline_landmarks`), synchronized dual-arm grippers (`set_grippers` / `both`), observation-only near-surface grip hints, and XPolicyLab adapter packaging (`test_config.json`, `services/omni_imgwin_gw.py`). |
| `v1.0` (compliance patch) | Phase 4 · 2026-12 | Post-freeze interface and rule-compliance update: removed all reads of evaluator step limits (`step_lim`), internal step counters (`take_action_cnt`), and internal flags (`end_flag`), replaced step-limit budgeting with a non-blocking, advisory execution pacing reference derived solely from official preview video duration (`1.2x` reference demo length `+ 4.0 s` fixed settle/homing overhead, zero action interception), and migrated episode execution from `deploy.py` into `model.py` (`RpcRoboDojoBackend`) over standard XPolicyLab `model_client` WebSocket RPC (`reset` / `update_obs` / `get_action` + `validate_action_chunk`). No SDK primitives, perception modules, or task logic were modified. |
| `v1.1` (`KnowinAgent-Uni`) | Phase 5 · 2026-12 | API invocation bug fixes and foundational SDK extensions (`knowin-agent` 1.1.0): fixed OpenAI-compatible Responses API upstream gateway handling (`OMNI_UPSTREAM_HOST`, multimodal request forwarding in `services/omni_imgwin_gw.py`), RPC session teardown/keepalive edge cases, and benign read-only sandbox SDK call introspection (`_SafeIntrospectionRewriter`); added general foundational SDK primitives including held-tool working-point binding (`bind_tool_point`, `move_feature`, `frame='tool'`), multi-waypoint continuous trajectories (`move_path`), circular-arc hinge actuation (`fold_hinge`), coaxial rotation (`turn_in_place`), reachability alternative search (`reachable_alternatives`), two-view visual servoing (`visual_servo_shift`), stereo region measurement (`measure_region`), de-skewed `zoom_view`, and 3D scene ledger visualization (`visualize_scene_ledger`), with expanded offline unit tests (`122 passed`). |

**Locked runtime configuration (`v1.1`)**: Codex CLI `0.177.3`, `gpt-6.3-astra` (`xhigh` reasoning) via an OpenAI-compatible Responses API (optionally through `services/omni_imgwin_gw.py`); `test_config.json` (`profile = robodojo-zero`, `action_mode = hybrid`, `perception.locate = stereo_first`, `image_side = 640`, `video_stride = 0`). Episode step limits are never read or exposed to the agent; wall-clock and decision limits in `test_config.json` act only as hang guards.

**Video-to-skill (`v0.3` – `v1.1`)**: Given read-only official RGB preview videos from Hugging Face `RoboDojo-Benchmark/RoboDojo` (revision `72891601`, `preview_video/*.mp4` only), `DemoVideoAnalyzer` (`knowin_agent/perception/demo_video.py`) decodes frames via OpenCV (`cv2.VideoCapture`) or `ffmpeg`, samples keyframes, locates changed regions, and builds visual inspection / comparison plates (`inspect_task_demo`, `zoom_task_demo`, `compare_with_demo_goal`). The agent may synthesize an episode-local helper with `synthesize_episode_skill` and invoke it with `run_skill`; its source is logged to `private/episode_skills_trace.jsonl` and wiped at episode exit. No trajectory or state files are ever read, and no demonstrated trajectory is copied, interpolated, or transformed.

## 2. General skill library and default parameters

The robotics SDK (`knowin_agent/program/sdk/`) and control stack form a single shared, task-agnostic library loaded identically on every episode; there is no per-task skill pack or task-name branching anywhere in the runtime. Numeric defaults across the SDK and kinematics/control modules — including `RETURN_CLEARANCE_M=0.14`, `TIP_SURFACE_MARGIN_M=-0.003`, `JOINT_SURFACE_MARGIN_M=0.015`, `release_supported` (`probe_dz_m=0.026`, `micro_open_delta=0.12`), `dither_insert` (`max_offset_m=0.0045`), `dynamic_strike` (`strike_step_m=0.048`), and `rotate_planar` (`radius_m=0.095`), as well as general primitives such as `thin_wall_pick` and `kinematic_track` — are engineering defaults set on our in-house bimanual simulation platform and **RoboTwin 2.0**. None were tuned on RoboDojo layouts, and SDK primitive parameters remain runtime-overridable by the agent from scene observations.

## 3. Development data and evaluation protocol

All development, calibration, ablation, and offline regression were conducted on our company’s in-house bimanual simulation platform and public **RoboTwin 2.0** environments, plus the deterministic offline unit test suite (`runtime/tests/`, `122 passed` via `pytest -q`).

Protocol: one isolated container per episode, zero cross-episode memory, zero training or weight finetuning. **No runs on RoboDojo layouts (local or official) were used during development, parameter tuning, or release selection.**

## 4. Development-time observations and general failure modes

The following general failure modes were observed during development on our in-house simulation platform and RoboTwin 2.0 (none derived from or fed back from RoboDojo runs):

- Open-vocabulary segmentation can miss small, low-contrast, or visually similar objects, shifting downstream 3D target localization.
- Contact-rich insertion or release can trigger slightly early or late under high friction or tight tolerances, causing slips or incomplete seating.
- Multi-object sequential manipulation can reach the episode horizon before final cleanup/placement completes.
- When no official preview RGB video is available or the preview is very short, video-to-skill provides limited guidance and the agent falls back to the base SDK alone.

## 5. Local evaluation of the frozen release

This section reports a **local, post-freeze verification run** of the frozen `v1.1` (`KnowinAgent-Uni`) runtime (`knowin-agent` 1.1.0, running `gpt-6.3-astra` with `xhigh` reasoning via Codex CLI `0.177.3`, standard XPolicyLab `model_client` WebSocket RPC over `deploy.py`/`model.py`, and zero reads of `step_lim`/`take_action_cnt`/`end_flag`). It is **not** an official leaderboard certification score; the run was executed strictly **after** code, prompts, and configuration were frozen, and zero results, failures, or traces from this run were fed back into development or release selection.

### 5.1 Provenance and runtime budget

- **Evaluation window (UTC)**: `2026-12-24 17:10 UTC` – `2026-12-24 19:37 UTC`
- **Simulator environment**: RoboDojo commit `a2bf7a7`, Assets version `2026.12.01` (`arx_x5`, `action_type=joint`, `eval_batch=false`).
- **Preview video input**: `KNOWIN_AGENT_DEMO_VIDEO_ROOT` enabled, pointing exclusively to official read-only RGB `.mp4` files from Hugging Face `RoboDojo-Benchmark/RoboDojo` (revision `72891601`, `204` `.mp4` files under `<task>/arx_x5/preview_video/`, zero trajectory/state files).
- **Episode coverage**: 34 official base tasks across the four evaluated dimensions × 5 episodes per base task (covering all 46 task configurations across layout banks `0/1/2`: `5` episodes each on the `22` `Precision`, `Long-Horizon`, and `Memory` tasks; `2` standard + `3` `_random` episodes on each of the `12` `Generalization` base tasks) = **170 episodes, all scored** (`0` crashes or unscored episodes).
- **Measured wall-clock runtime (170 episodes)**: mean **`8.0 min`** (`478.7 s`), median **`7.6 min`** (`453.4 s`), P90 **`12.1 min`** (`726.5 s`), P95 **`13.9 min`** (`833.8 s`), max **`23.2 min`** (`1392.5 s`; `wall_seconds = 10800` in `test_config.json` is an emergency hang guard only). At `24×` concurrency (`3×8×1`), projected total wall time is **`~9.4 hours` (`0.39 days`)** for `34 × 50 = 1,700` episodes and **`~12.7 hours` (`0.53 days`)** for `46 × 50 = 2,300` episodes — well within the 72-hour (3-day) official evaluation window.

### 5.2 Dimension summary

**34 official tasks × 5 episodes = 170 episodes (covering all 46 task configurations), all scored.** Task-equal mean **97.71**, success rate **97.06%** (`165/170`). Dimension-equal mean **98.25** (success rate **97.71%**). Thirty-one of the 34 base tasks (`42/46` task configurations; unweighted 46-configuration mean **96.73**, SR **95.94%**) scored 100 on every evaluated episode.

| Dimension | Tasks (Configs) | Episodes | Score | SR (%) |
| --- | ---: | ---: | ---: | ---: |
| Generalization | 12 (24) | 60 | 94.50 | 93.33 |
| Precision | 8 (8) | 40 | 100.00 | 100.00 |
| Long-Horizon | 8 (8) | 40 | 98.50 | 97.50 |
| Memory | 6 (6) | 30 | 100.00 | 100.00 |
| **Task-equal** | **34 (46)** | **170** | **97.71** | **97.06** |
| **Dimension-equal** | 4 | 170 | **98.25** | **97.71** |

### 5.3 Per-task results (46 task configurations, 170 episodes)

| Dimension | Task | Score | SR (%) | Episodes |
| --- | --- | ---: | ---: | --- |
| Generalization | arrange_largest_number | 100.00 | 100.00 | 100, 100 |
| Generalization | arrange_largest_number_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | fold_clothes | 100.00 | 100.00 | 100, 100 |
| Generalization | fold_clothes_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | hang_mugs | 100.00 | 100.00 | 100, 100 |
| Generalization | hang_mugs_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | make_toast | 100.00 | 100.00 | 100, 100 |
| Generalization | make_toast_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | pack_objects_into_box | 55.00 | 50.00 | 10, 100 |
| Generalization | pack_objects_into_box_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | pour_liquid_into_cup | 100.00 | 100.00 | 100, 100 |
| Generalization | pour_liquid_into_cup_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | push_T | 100.00 | 100.00 | 100, 100 |
| Generalization | push_T_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | sort_nesting_dolls_by_size | 100.00 | 100.00 | 100, 100 |
| Generalization | sort_nesting_dolls_by_size_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | stack_blocks | 100.00 | 100.00 | 100, 100 |
| Generalization | stack_blocks_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | stack_bowls | 100.00 | 100.00 | 100, 100 |
| Generalization | stack_bowls_random | 100.00 | 100.00 | 100, 100, 100 |
| Generalization | store_laptop_and_headphones | 60.00 | 50.00 | 100, 20 |
| Generalization | store_laptop_and_headphones_random | 46.67 | 33.33 | 100, 20, 20 |
| Generalization | sweep_blocks | 100.00 | 100.00 | 100, 100 |
| Generalization | sweep_blocks_random | 100.00 | 100.00 | 100, 100, 100 |
| Precision | build_tower | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Precision | deposit_coin | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Precision | fasten_screws | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Precision | insert_key | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Precision | insert_tubes | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Precision | play_Xylophone | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Precision | plug_in_charger | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Precision | pour_balls_into_vase | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Long-Horizon | classify_objects | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Long-Horizon | fill_egg_holder | 88.00 | 80.00 | 40, 100, 100, 100, 100 |
| Long-Horizon | fill_pen_holder | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Long-Horizon | make_kong | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Long-Horizon | organize_table | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Long-Horizon | play_stacking_toy | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Long-Horizon | play_tic_tac_toe | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Long-Horizon | put_bottles_into_dustbin | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Memory | cover_blocks | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Memory | imitate_sorting_sequence | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Memory | match_and_pick_from_conveyor | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Memory | press_by_number | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Memory | swap_T | 100.00 | 100.00 | 100, 100, 100, 100, 100 |
| Memory | swap_blocks | 100.00 | 100.00 | 100, 100, 100, 100, 100 |

## 6. This release vs. development history

The submitted `v1.1` (`KnowinAgent-Uni`) release builds linearly on `v1.0` (`v0.2` clean-room modular SDK and `v0.3` perception/contact/video-to-skill stack), adding only the API invocation bug fixes and general foundational SDK tools in §1 validated on our in-house platform, RoboTwin 2.0, and deterministic offline tests prior to freeze. The 170-episode local evaluation in §5 was run strictly after freeze for verification and reporting only.
