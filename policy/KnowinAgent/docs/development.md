# Development log

This is the public development record for **KnowinAgent 1.0** (`knowin-agent` 1.0.0). The runtime, adapter, prompts, and tests in this tree are that release. A technical report covering the architecture and evaluation is in preparation (planned arXiv release: **2026-12**).

## 1. Versions and evolution

All releases below share the same reasoning model, API protocol, and unmodified perception checkpoints (`Ruicheng/moge-3-vitg` and `facebook/sam3`, SHA-256 pinned in `docs/perception-services.md`), with zero model finetuning:

| Version | Milestone | Scope and task-agnostic changes |
| --- | --- | --- |
| `v0.1` | Phase 1 · 2026-10 | Early bimanual coding-agent prototype validating high-level planning with short closed-loop Python programs (archived; rewritten cleanly for `v0.2`). |
| `v0.2` | Phase 2 · 2026-10 | Clean-room modular architecture: read-only Docker container isolation, `t=0` proprioceptive base calibration, SO(3) interpolation, 6-link bimanual capsule collision checks, stereo/monocular scale calibration, and offline unit test suite. |
| `v0.3` | Phase 3 · 2026-11 | Analytical URDF self-occlusion filtering, zero-step 3D measurement primitives, contact resistance telemetry, clamping-margin grip/drop physics, tactile supported-release probing, dither insertion, dynamic strike, kinematic tracking, independent Visual Critic, and test-time RGB-only **video-to-skill** (`DemoVideoAnalyzer` + `synthesize_episode_skill` / `run_skill`). |
| `v1.0` | Phase 4 · 2026-12 | Frozen submission release (`knowin-agent` 1.0.0): clutter-safe support-plane calibration, flush fingertip clearance with IK surface-clip diagnostics, seated-hold release, planar outline geometry (`outline_landmarks`), synchronized dual-arm grippers (`set_grippers` / `both`), observation-only near-surface grip hints, and XPolicyLab adapter packaging (`test_config.json`, `services/omni_imgwin_gw.py`). |
| `v1.0` (compliance patch) | Phase 4 · 2026-12 | Post-freeze interface and rule-compliance update: removed all reads of evaluator step limits (`step_lim`), internal step counters (`take_action_cnt`), and internal flags (`end_flag`), replaced step-limit budgeting with a non-blocking, advisory execution pacing reference derived solely from official preview video duration (`1.2x` reference demo length `+ 4.0 s` fixed settle/homing overhead, zero action interception), and migrated episode execution from `deploy.py` into `model.py` (`RpcRoboDojoBackend`) over standard XPolicyLab `model_client` WebSocket RPC (`reset` / `update_obs` / `get_action` + `validate_action_chunk`). No SDK primitives, perception modules, or task logic were modified. |

**Locked runtime configuration (`v1.0`)**: Codex CLI `0.169.0`, `gpt-6.2-astra` (`xhigh` reasoning) via `services/omni_imgwin_gw.py` (OmniRouters Responses API); `test_config.json` (`profile = robodojo-zero`, `action_mode = hybrid`, `perception.locate = stereo_first`, `image_side = 640`, `video_stride = 0`). Episode step limits are never read or exposed to the agent; wall-clock and decision limits in `test_config.json` act only as hang guards.

**Video-to-skill (`v0.3` – `v1.0`)**: Given read-only official RGB preview videos from Hugging Face `RoboDojo-Benchmark/RoboDojo` (revision `72891601`, `preview_video/*.mp4` only), `DemoVideoAnalyzer` (`knowin_agent/perception/demo_video.py`) decodes frames via OpenCV (`cv2.VideoCapture`) or `ffmpeg`, samples keyframes, locates changed regions, and builds visual inspection / comparison plates (`inspect_task_demo`, `zoom_task_demo`, `compare_with_demo_goal`). The agent may synthesize an episode-local helper with `synthesize_episode_skill` and invoke it with `run_skill`; its source is logged to `private/episode_skills_trace.jsonl` and wiped at episode exit. No trajectory or state files are ever read, and no demonstrated trajectory is copied, interpolated, or transformed.

## 2. General skill library and default parameters

The robotics SDK (`knowin_agent/program/sdk/`) and control stack form a single shared, task-agnostic library loaded identically on every episode; there is no per-task skill pack or task-name branching anywhere in the runtime. Numeric defaults across the SDK and kinematics/control modules — including `RETURN_CLEARANCE_M=0.14`, `TIP_SURFACE_MARGIN_M=-0.003`, `JOINT_SURFACE_MARGIN_M=0.015`, `release_supported` (`probe_dz_m=0.026`, `micro_open_delta=0.12`), `dither_insert` (`max_offset_m=0.0045`), `dynamic_strike` (`strike_step_m=0.048`), and `rotate_planar` (`radius_m=0.095`), as well as general primitives such as `thin_wall_pick` and `kinematic_track` — are engineering defaults set on our in-house bimanual simulation platform and **RoboTwin 2.0**. None were tuned on RoboDojo layouts, and SDK primitive parameters remain runtime-overridable by the agent from scene observations.

## 3. Development data and evaluation protocol

All development, calibration, ablation, and offline regression were conducted on our company’s in-house bimanual simulation platform and public **RoboTwin 2.0** environments, plus the deterministic offline unit test suite (`runtime/tests/`, `92 passed` via `pytest -q`).

Protocol: one isolated container per episode, zero cross-episode memory, zero training or weight finetuning. **No runs on RoboDojo layouts (local or official) were used during development, parameter tuning, or release selection.**

## 4. Development-time observations and general failure modes

The following general failure modes were observed during development on our in-house simulation platform and RoboTwin 2.0 (none derived from or fed back from RoboDojo runs):

- Open-vocabulary segmentation can miss small, low-contrast, or visually similar objects, shifting downstream 3D target localization.
- Contact-rich insertion or release can trigger slightly early or late under high friction or tight tolerances, causing slips or incomplete seating.
- Multi-object sequential manipulation can reach the episode horizon before final cleanup/placement completes.
- When no official preview RGB video is available or the preview is very short, video-to-skill provides limited guidance and the agent falls back to the base SDK alone.

## 5. Local evaluation of the frozen release

This section reports a **local, post-freeze verification run** of the frozen `v1.0` runtime (`knowin-agent` 1.0.0) prior to the interface/compliance patch listed in §1 (removing `step_lim`/`take_action_cnt`/`end_flag` reads and routing actions through `model_client` WebSocket RPC). It is **not** an official leaderboard certification score; the run was executed strictly **after** code, prompts, and configuration were frozen, and zero results, failures, or traces from this run were fed back into development or release selection.

### 5.1 Provenance, runtime budget, and log archive

- **Evaluation window (UTC)**: `2026-12-06 06:05 UTC` – `2026-12-07 02:49 UTC`
- **Simulator environment**: RoboDojo commit `a2bf7a7`, Assets version `2026.12.01` (`arx_x5`, `action_type=joint`, `eval_batch=false`).
- **Preview video input**: `KNOWIN_AGENT_DEMO_VIDEO_ROOT` enabled, pointing exclusively to official read-only RGB `.mp4` files from Hugging Face `RoboDojo-Benchmark/RoboDojo` (revision `72891601`, `204` `.mp4` files under `<task>/arx_x5/preview_video/`, zero trajectory/state files).
- **Episode coverage**: 46 task configurations across the four evaluated dimensions × 9 episodes per task (3 layout banks `0/1/2` × 3 layouts per bank) = **414 episodes, all scored**. On `fill_egg_holder` bank `0` ordinal `0`, RoboDojo’s native stability check raised `UnStableError` (`eval_env.py:316`), so evaluation advanced to bank `0` ordinal `2` per official `src/eval_client/main.py`.
- **Measured wall-clock runtime (414 episodes)**: mean **`9.0 min`** (`542.6 s`), median **`7.7 min`** (`460.0 s`), P90 **`15.6 min`** (`936.2 s`), P95 **`17.7 min`** (`1064.1 s`), max **`72.5 min`** (`4352.1 s`; `wall_seconds = 10800` in `test_config.json` is an emergency hang guard only). At `24×` concurrency (`3×8×1`), projected total wall time is **`~10.7 hours` (`0.44 days`)** for `34 × 50 = 1,700` episodes and **`~14.4 hours` (`0.60 days`)** for `46 × 50 = 2,300` episodes — well within the 72-hour (3-day) official evaluation window.
- **Sanitized evaluation log archive**: `knowin-agent-v1.0-eval-logs-414.tar.gz` (`8.30 MB`, SHA-256 `45449329b5f38eb9bb2321ced4c666a000c716a9d945a131e37f28123fa3c2e2`), containing `summary.json`, `episodes_manifest.json`, and all 414 per-episode `result.json`, `tool_calls.jsonl`, and `episode_skills_trace.jsonl` files (scrubbed of host paths and credentials; public download URL attached with the official PR submission).

### 5.2 Dimension summary

**46 tasks × 9 episodes = 414 episodes, all scored.** Task-equal mean **83.06**, success rate **79.23%**. Dimension-equal mean **85.88** (success rate **83.10%**). Twenty-two of the 46 tasks scored 100 on all nine episodes.

| Dimension | Tasks | Episodes | Score | SR (%) |
| --- | ---: | ---: | ---: | ---: |
| Generalization | 24 | 216 | 78.63 | 73.15 |
| Precision | 8 | 72 | 90.56 | 88.89 |
| Long-Horizon | 8 | 72 | 81.46 | 77.78 |
| Memory | 6 | 54 | 92.87 | 92.59 |
| **Task-equal** | **46** | **414** | **83.06** | **79.23** |
| **Dimension-equal** | 4 | 414 | **85.88** | **83.10** |

### 5.3 Per-task results (9 episodes each)

| Dimension | Task | Score | SR (%) | Episodes |
| --- | --- | ---: | ---: | --- |
| Generalization | arrange_largest_number | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | arrange_largest_number_random | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | fold_clothes | 35.56 | 22.22 | 0, 100, 20, 20, 100, 20, 20, 20, 20 |
| Generalization | fold_clothes_random | 71.11 | 66.67 | 20, 20, 100, 0, 100, 100, 100, 100, 100 |
| Generalization | hang_mugs | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | hang_mugs_random | 86.67 | 77.78 | 100, 100, 100, 100, 40, 100, 100, 100, 40 |
| Generalization | make_toast | 77.78 | 66.67 | 100, 100, 100, 0, 100, 100, 50, 100, 50 |
| Generalization | make_toast_random | 80.56 | 66.67 | 100, 50, 25, 100, 50, 100, 100, 100, 100 |
| Generalization | pack_objects_into_box | 32.78 | 11.11 | 25, 25, 100, 25, 50, 25, 10, 10, 25 |
| Generalization | pack_objects_into_box_random | 24.44 | 0.00 | 50, 25, 25, 25, 25, 10, 25, 10, 25 |
| Generalization | pour_liquid_into_cup | 55.56 | 55.56 | 0, 100, 100, 100, 0, 0, 100, 100, 0 |
| Generalization | pour_liquid_into_cup_random | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | push_T | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | push_T_random | 88.89 | 88.89 | 100, 100, 100, 100, 100, 100, 100, 100, 0 |
| Generalization | sort_nesting_dolls_by_size | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | sort_nesting_dolls_by_size_random | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | stack_blocks | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | stack_blocks_random | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | stack_bowls | 81.11 | 77.78 | 100, 100, 15, 100, 100, 100, 15, 100, 100 |
| Generalization | stack_bowls_random | 90.56 | 88.89 | 100, 100, 100, 100, 100, 100, 100, 100, 15 |
| Generalization | store_laptop_and_headphones | 53.33 | 44.44 | 60, 100, 100, 0, 100, 20, 0, 100, 0 |
| Generalization | store_laptop_and_headphones_random | 31.11 | 11.11 | 20, 20, 20, 0, 20, 20, 60, 20, 100 |
| Generalization | sweep_blocks | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Generalization | sweep_blocks_random | 77.78 | 77.78 | 100, 100, 100, 0, 100, 0, 100, 100, 100 |
| Precision | build_tower | 82.22 | 77.78 | 100, 100, 100, 10, 100, 30, 100, 100, 100 |
| Precision | deposit_coin | 91.11 | 88.89 | 100, 100, 100, 100, 100, 100, 100, 20, 100 |
| Precision | fasten_screws | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Precision | insert_key | 62.22 | 55.56 | 100, 100, 100, 15, 100, 100, 15, 15, 15 |
| Precision | insert_tubes | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Precision | play_Xylophone | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Precision | plug_in_charger | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Precision | pour_balls_into_vase | 88.89 | 88.89 | 100, 100, 100, 100, 0, 100, 100, 100, 100 |
| Long-Horizon | classify_objects | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Long-Horizon | fill_egg_holder | 16.11 | 0.00 | 25, 10, 25, 0, 10, 0, 10, 25, 40 |
| Long-Horizon | fill_pen_holder | 86.67 | 77.78 | 100, 100, 100, 100, 100, 40, 100, 100, 40 |
| Long-Horizon | make_kong | 55.56 | 55.56 | 0, 100, 0, 0, 100, 100, 100, 0, 100 |
| Long-Horizon | organize_table | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Long-Horizon | play_stacking_toy | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Long-Horizon | play_tic_tac_toe | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Long-Horizon | put_bottles_into_dustbin | 93.33 | 88.89 | 40, 100, 100, 100, 100, 100, 100, 100, 100 |
| Memory | cover_blocks | 68.33 | 66.67 | 100, 5, 100, 5, 100, 100, 100, 100, 5 |
| Memory | imitate_sorting_sequence | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Memory | match_and_pick_from_conveyor | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Memory | press_by_number | 88.89 | 88.89 | 100, 100, 100, 100, 0, 100, 100, 100, 100 |
| Memory | swap_T | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |
| Memory | swap_blocks | 100.00 | 100.00 | 100, 100, 100, 100, 100, 100, 100, 100, 100 |

## 6. This release vs. development history

The submitted `v1.0` release builds linearly on the `v0.2` clean-room modular SDK and `v0.3` perception/contact/video-to-skill stack, adding only general geometry and control fixes validated on our in-house platform, RoboTwin 2.0, and deterministic offline tests prior to freeze. The 414-episode local evaluation in §5 was run strictly after freeze for verification and reporting only.
