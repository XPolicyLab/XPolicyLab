# BetaHarness: Notes for the RoboDojo Agent Track Review

This document summarizes the architectural, operational, and disclosure items requested by **Section 7 of the RoboDojo Agent Track Rules** (and the Evaluation Protocol): the fixed harness, tool and memory boundaries, task-conditioned text sources, general-purpose capability inventory, external foundation model configuration, and development-history disclosure.

Release `0.2.1rc7` · executable source `0c3d8d5d6fd3719f876ea0d961953f4582d840da` · wheel SHA-256 `3247fcd02f056c7be305c3b0d52f3fbae25ca2cf31f2ed01d38903d40f8b71f8`. The final packaging commit is recorded below in the submission ZIP.

---

## 1. System Overview in One Page

BetaHarness is a single, fixed, task-agnostic Python-executing robot agent for RoboDojo (`arx_x5`, `joint` actions, RGB-only observations). One dedicated policy server process and one isolated episode worker serve exactly one evaluation episode, starting from fresh Python and model memory.

```text
RoboDojo EvalEnv (single env, eval_batch=false)
   │  get_obs() [RGB + joint state + detailed_instruction]
   │  take_action(joint_target) / is_episode_end()
   ▼
policy/BetaHarness/deploy.py                (evaluator-side client loop; zero reward/success access)
   │  WebSocket (per-episode authenticated binding via episode_launcher.py)
   ▼
policy/BetaHarness/model.py                 (StagedAdapter + observation projection)
   │  filters depth; enforces public RGB + joint schema; no simulator GT
   ▼
episode_worker                              (isolated subprocess per episode)
   ├─ staged_runtime.py                     (GPT-6.2 Astra via Codex CLI or OpenAI-compatible API)
   ├─ staged_context.py / staged_history.py (episode-local plan, phase, notes, image freshness)
   ├─ staged_cells.py / tool_protocol.py    (persistent episode-local Python session + finish tool)
   ├─ fieldguide/x5.md                      (single resident task-agnostic operating guide)
   ├─ x5_adapter.py + robodojo_kinematics.py(ARX X5 FK/IK, Cartesian line/auto planner, gripper)
   └─ trajectory_preview.py                 (read-only yellow-outline preview with agent-supplied 3D boxes)
```

### Episode Execution Flow
1. **Observation projection (`staged_adapter.py::project`):** Extracts only `obs["extra_info"]["detailed_instruction"]`, 3 public RGB camera views (`cam_head`, `cam_left_wrist`, `cam_right_wrist`), and proprioceptive joint states (`left/right_arm_joint_state`, `left/right_ee_joint_state`). Simulator depth and any privileged fields are excluded.
2. **Staged planning and execution:** On each turn, the model runs numerical Python code in an episode-local persistent session (`python` tool) to inspect images, update its episode-local plan/phase/notes, optionally preview a planned trajectory against its own visually estimated 3D obstacle boxes, and execute robot primitives that emit standard `arx_x5` joint targets.
3. **Episode termination (Section 6 compliant):**
   - If RoboDojo naturally terminates (`TASK_ENV.is_episode_end() == True`), the worker retires cleanly and the episode ends immediately.
   - If the runtime accepts `finish(status, summary)` before native termination, the model worker retires immediately (zero further LLM calls) and `deploy.py` sends stationary hold actions (current measured arm joints + last commanded gripper values) via `TASK_ENV.take_action()` until `TASK_ENV.is_episode_end()` becomes `True`. `deploy.py` never accesses `reward_manager`, `env.success`, `env.end_flag`, or `final_check`.

---

## 2. Task-Conditioned Input and General-Purpose Boundary

| Boundary | Implementation in BetaHarness |
| --- | --- |
| **Only task-conditioned text** | `obs["extra_info"]["detailed_instruction"]` supplied by the official evaluator for the current episode. |
| **System / operating prompt** | Single fixed resident guide `src/betaharness/fieldguide/x5.md` (SHA-256 `a4d8c04cd9fe994a444abd70dec877f7d34d5e7231a296b4e934acb161a8f29e`), loaded identically for all tasks. |
| **Task-name routing** | **None.** No module in `src/betaharness/` branches on `task_name`, selects per-task prompts/tools/controllers, or loads task-specific notes/recipes. |
| **Checker / scoring details** | **None.** No hidden tolerances, return-to-origin thresholds, gripper-opening cutoffs, or reward formulas are included in `x5.md` or prompts. |
| **Cross-episode memory** | **None.** Every episode spawns a fresh server, fresh worker process, fresh Python namespace, and fresh model context. No episode writes to any shared knowledge store. |
| **Privileged assets / GT** | **None.** No `.usdz`/CAD task object assets, simulator depth, or oracle object poses are read at runtime. |

---

## 3. General-Purpose Tool and Skill Inventory

All tasks share the exact same 2 MCP tools and `robo` API surface:

1. **`python` tool (`staged_cells.py`, `tool_protocol.py`):** Persistent episode-local numerical Python session (`robo`, `np`, `math`, `time`) with episode-local plan/phase/note tracking (`staged_context.py`).
2. **`finish` tool (`tool_protocol.py`):** Explicit model stop signal (`status` in `{"success", "failure", "stuck"}`, `summary`). A success claim can receive a fixed verification reminder. An accepted finish retires the worker and starts stationary hold-to-native-end in `deploy.py`.
3. **General-purpose `robo` primitives (`x5_adapter.py`, `hosts/robodojo_kinematics.py`, `trajectory_preview.py`):**
   - Observation & kinematics: `robo.task`, `robo.state()`, `robo.tcp_pose(arm)`, `robo.image(camera)`, `robo.back_project(...)`, optional `robo.locate(...)` (when external SAM3 service is enabled; disabled in base config).
   - Motion & gripping: `robo.move_to(xyz, arm, gripper, pitch, yaw, roll, path)`, `robo.set_gripper(arm, direction, opening)`, `robo.home(arm)`, `robo.joints(...)`.
   - Read-only trajectory preview: `robo.preview_trajectory(...)` (renders yellow arm outlines against agent-estimated 3D obstacle boxes and payload extent) and `robo.execute_preview(plan_id)` (executes the exact previewed waypoint sequence).

---

## 4. External Foundation Model and Deployment Configuration

- **Model:** `gpt-6.2-astra` (OpenAI), `reasoning_effort = "medium"`, `service_tier = "ordinary"`.
- **Open-Source Artifact Exception (Section 7):** `gpt-6.2-astra` is a third-party closed-source foundation model accessed via API/CLI; all team-authored harness, prompt (`x5.md`), kinematics, preview, and adapter code are included in full.
- **Model Access Options:**
  1. **Codex CLI transport (used in 50-layout local run):** `BETAHARNESS_CODEX_BIN` pointing to checksum-verified `rust-v0.167.0` binary + evaluator-configured credentials.
  2. **OpenAI-compatible HTTP endpoint (supported by runtime):** Configured via `BETAHARNESS_BASE_URL` and `BETAHARNESS_API_KEY_ENV` (`runtime: openai` in `deploy.yml`).
  - No API keys or account credentials are committed anywhere in this repository.
- **Deployment Mode & Concurrency:**
  - Qualified entry: same-host `eval.sh` (`eval_batch: false`, 1 environment per bound policy process, 3,000 s episode budget).
  - Compatible with RoboDojo's default concurrency schedule (`3 × 8 × 1`) subject to model API rate limits; please confirm preferred model transport (OpenAI-compatible API vs. Codex CLI) and concurrency with the submitting team prior to evaluation.
- **Eval-Only Exception:** BetaHarness has no local neural policy training or dataset conversion stage. `process_data.sh` and `train.sh` explicitly report that training is inapplicable; there are no unreleased training weights or checkpoints.

---

## 5. Development Log & Technical Report Plan

- **Development and Evaluation Log:** Version history, upstream attribution (`PyRUA-Lean` / `RPent`, Apache-2.0), verification receipts, and aggregate local evaluation records for the frozen source snapshot (`57dbfb4b`) are documented in [`development_log.md`](development_log.md) and [`local_seed0_summarize.md`](local_seed0_summarize.md). All runtime artifacts are frozen and task-agnostic.
- **Technical Report Plan:** A technical report detailing BetaHarness's staged context management, trajectory-preview commitment, and empirical analysis across 34 RoboDojo tasks is scheduled for public release by **December 28, 2026**.
- **Contact:** Xibei Chen (`chengpeip` / BetaHarness Team) · `xibeichen@u.nus.edu`

Packaged Git revision: `3e539301ad18d19253109f997d6eae19d216c255`.
