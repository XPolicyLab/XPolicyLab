# riemann-rua-harness — RoboDojo Compliance & Submission Disclosure

This document provides the complete technical and compliance disclosure for the eval-only **Riemann-RUA** inference repository (`https://github.com/bl-wang1/Riemann-RUA`) and its self-contained **XPolicyLab** policy adapter ([`policy/Riemann-RUA/`](../)) under the official **RoboDojo** and **XPolicyLab** evaluation protocols.

---

## 1. Submission Overview & Classification

- **Repository / Branch**: `https://github.com/bl-wang1/Riemann-RUA` (strictly eval-only RoboDojo inference harness & self-contained XPolicyLab policy adapter; zero training code, zero non-RoboDojo adapters, zero oracle hooks)
- **Model Type**: **Single Frozen Fine-Tuned Vision-Language Policy (`Riemann-RUA-27B`)**. A single frozen **`Riemann-RUA-27B`** (BF16) checkpoint is shared identically across all 42 RoboDojo tasks (no task-specific checkpoint switching, no trajectory replay).
- **Self-Contained Adapter Interface**: Standard **XPolicyLab** WebSocket/MsgPack policy adapter at [`policy/Riemann-RUA/`](../) with the eval-only runtime vendored under [`runtime/`](../runtime/). Supports both local auto-launched BF16 `vLLM` serving (from `ckpt_name` on `policy_gpu_id`, auto-sizing `--tensor-parallel-size`) and explicit external OpenAI-compatible `vLLM` endpoints (`RIEMANN_RUA_API_BASE`).
- **Concurrency & Episode Isolation**: Runs under XPolicyLab's standard single-environment loop (`eval_batch: false`, `protocol: ws`), stateless across episodes (fresh `HarnessEpisode`, `Scene`, `Driver`, and sandboxed Python `Worker` per episode; zero cross-episode memory writes or shared cache).
- **Model, Weights & Training Release Disclosure**:
  - **Model Provider & Runtime**: Self-hosted OpenAI-compatible `vLLM` server (verified on `vLLM 0.34.0`, `transformers 5.22.2`, BF16; standalone serving guide in [`docs/riemann_rua_27b_serving.md`](riemann_rua_27b_serving.md)).
  - **Model**: `Riemann-RUA-27B` (BF16, ~51 GB)
  - **Evaluated Frozen Checkpoint**: [`bolwang/Riemann-RUA-27B`](https://huggingface.co/bolwang/Riemann-RUA-27B) @ `1274c2f9a678e8e8528a687b63132db5fcdd86d4` (Public) — single frozen checkpoint shared identically across all 42 tasks (download helper: [`download_checkpoint.sh`](../download_checkpoint.sh); verified SHA-256 manifest in [`docs/riemann_rua_27b_serving.md`](riemann_rua_27b_serving.md)).
  - **Training Code Release Plan**: Maintained separately from this eval-only inference adapter (training release ETA: TBD).
  - **Model Training & Inference Boundary Disclosure**: `Riemann-RUA-27B` is a single frozen 27B BF16 vision-language coding-agent checkpoint fine-tuned on multi-turn pure-RGB manipulation code-generation trajectories under the same static system prompt and native `640×480` image resolution contract. At evaluation time, this single frozen checkpoint is shared identically across all 42 RoboDojo tasks with zero per-task weight switching, zero demonstration replay, zero cross-episode memory, and zero test-time weight updates.
  - **Local Seed-0 Reference Evaluation**: Evaluated via `XPolicyLab` on Seed-0 official evaluation layouts across all 42 canonical RoboDojo tasks (2,100 episodes), `Riemann-RUA-27B` achieves **`52.08%` Strict SR / `61.09` Score** across all **5 dimensions** (Generalization, Precision, Long-Horizon, Memory, Open) and **`52.92%` Strict SR / `61.99` Score** on **4-Dim w/o Open** (full per-task tables in [`docs/summary.md`](summary.md)). Official leaderboard scoring is verified by the RoboDojo Committee through `XPolicyLab` on official public and hidden evaluation layouts.
  - **Inference & `vLLM` Serving Parameters** (aligned with [`deploy.yml`](../deploy.yml) and [`setup_eval_policy_server.sh`](../setup_eval_policy_server.sh)):
    - `vLLM` (`>=0.19`), `--dtype bfloat16`, `--kv-cache-dtype auto`, `--max-model-len 65536`, `--max-num-seqs 8`, `--gpu-memory-utilization 0.88`, `--limit-mm-per-prompt '{"image":16,"video":0}'`, `--mm-processor-kwargs '{"min_pixels":65536,"max_pixels":327680}'` (native `640×480` zero-downscaling), `--chat-template-content-format openai`, `--no-enable-prefix-caching`, `--mamba-cache-mode align` (when supported), `--reasoning-parser qwen3`, `--enable-auto-tool-choice`, `--tool-call-parser qwen3_coder`, `--default-chat-template-kwargs '{"enable_thinking":true}'`, `VLLM_USE_FLASHINFER_SAMPLER=0`.
    - Client sampling & context: `temperature: 0.0`, `max_tokens: 24576`, `context_window_tokens: 65536`, `images_max: 16`, `images_low: 12`, `max_turns: 80`, `budget_s: 1800.0`, `request_timeout_s: 600.0`, `stream: false`, `history_reasoning: false`, `tool_choice: required`, `compact_progress_history: true`, `deduplicate_images: true`.
  - **External Services**: Only the local or configured OpenAI-compatible `vLLM` server serving the frozen `Riemann-RUA-27B` checkpoint. No external SAM server, no external database, and no internet access during evaluation episodes. Local pure-RGB segmentation runs strictly on the current episode's RGB frames (`local_seg: true`).

---

## 2. System Architecture & Execution Flow

```text
RoboDojo Simulator (TASK_ENV)
  └─ policy/Riemann-RUA/deploy.py          (stdlib-only client; calls ONLY is_episode_end, get_obs, take_action)
       ↕ WebSocket + MsgPack (stock XPolicyLab transport)
  └─ policy/Riemann-RUA/model.py           (ModelTemplate subclass; exposes ./runtime/src, delegates to PolicyHost)
       └─ riemann_rua.adapters.robodojo.xpl.PolicyHost
            └─ riemann_rua.adapters.robodojo.xpl.RoboDojoSession (clean/state.py parse_obs strict whitelist)
                 └─ riemann_rua.harness.HarnessEpisode
                      ├─ riemann_rua.core.agent.AgentLoop  ──► vLLM Server (Riemann-RUA-27B, native 640×480)
                      └─ riemann_rua.core.runtime.Kernel / Worker (Landlock + seccomp Python sandbox)
                           ├─ robot  (clean/proxy.py -> clean/host.py -> clean/{driver,ik,scene,segmenter}.py
                           │          + static robot/{control/{rig,chain},perception/{cameras,vlm_geom,overlay,spots,robotmask,rgb/}})
                           └─ np / math (sandboxed numeric stdlib only; no cross-episode memory or per-task skills)
```

Every episode starts with a brand-new `HarnessEpisode`, fresh `Scene`, fresh `Driver`, and fresh sandboxed Python `Worker`. Nothing learned or observed during one episode is persisted or read by any subsequent episode.

---

## 3. Compliance Against Official RoboDojo Evaluation Rules

### Section 1 — Official Task Specification

- **Task-Conditioned Input**: The only task-conditioned natural-language text supplied to the agent comes strictly from the current episode's official public `TASK_ENV.get_obs()` fields:
  - `obs["instruction"]` (official per-episode language instruction; explicitly required by language-conditioned tasks such as `pour_by_language`, `stack_blocks_by_language`, and `classify_objects_by_language`).
  - `obs["extra_info"]["detailed_instruction"]` (official Detail Description, when present and distinct from `obs["instruction"]`, persisted across subsequent frames of the same episode).
- **Context Assembly (`runtime/src/riemann_rua/harness/prompts.py:task_card`)**: Builds a task-agnostic initial turn containing only:
  1. The literal official `obs["instruction"]` and, when present and distinct, `## Official Detail Description` from `obs["extra_info"]["detailed_instruction"]`.
  2. Current factual joint/end-effector telemetry (`left` and `right` grasp points, Euler angles, gripper readings) from the first observation.
  3. The initial 3 RGB camera frames (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) at native `640×480` resolution.
  4. Official RoboDojo XPolicyLab cells expose only `robot`, `np`, `math`, and robot exception types (no per-task skills or cross-episode memory).
- **Removed Prohibited Additions**:
  - Zero skill library or per-task recipes (`runtime/skills/` does not exist).
  - Zero task scoring ladders (`runtime/prompts/ladders/` does not exist).
  - Zero `Task: {task_name}` headers, `Step budget` / `steps_left` counters, or evaluator-termination hints (`[PEAR Status: ...]`, `"still receiving observations (task NOT complete yet)"`).

### Section 2 — Permitted Information & Test-Time Boundaries

- **Episode-Local Computation Only**: All 3D scene measurements (`robot.find`, `robot.measure`, `robot.to_world`, `robot.goto_points`, `robot.rotate_around_pivot`) and Python worker variables live strictly inside the current episode's process memory and are discarded on episode termination.
- **No Training Pipelines, Oracle Hooks, or Demonstration Replay**: This eval-only inference repository removes all training directories (`projects/`), all legacy native/oracle runners (`backend.py`, `launcher.py`), all scripted execution modules (`script.py`), and all non-RoboDojo adapters. It does not read demonstration files at test time, does not store or query cross-episode memories, and contains zero oracle hooks or per-task policy programs.

### Section 3 & Section 4 — Task-Agnostic System & General Skill Library

- **Static System Prompt Inventory (`runtime/prompts/robodojo/`)**: Identical across all tasks (SHA-256 `53d8f65e174e172212a8194682c480a6dc23f56304c14a1b26963c0bf4da062b`); contains zero task names, zero object-specific recipes, zero scoring details, and zero rollout-tuned thresholds:
  - [`runtime/prompts/robodojo/01_rules.md`](../runtime/prompts/robodojo/01_rules.md) — Python sandbox runtime contract and public observation boundary.
  - [`runtime/prompts/robodojo/02_world.md`](../runtime/prompts/robodojo/02_world.md) — Static ARX X5 dual-arm coordinate frame, link/camera geometry, and workspace bounds.
  - [`runtime/prompts/robodojo/03_api.md`](../runtime/prompts/robodojo/03_api.md) — Public `robot.*` method signatures and factual receipt formats.
  - [`runtime/prompts/robodojo/04_seeing.md`](../runtime/prompts/robodojo/04_seeing.md) — First-principles projective geometry, ray-plane intersection, and two-view triangulation.
  - [`runtime/prompts/robodojo/05_acting.md`](../runtime/prompts/robodojo/05_acting.md) — General kinematic motion, IK reachability, and gripper sequencing principles.
  - [`runtime/prompts/robodojo/06_checking.md`](../runtime/prompts/robodojo/06_checking.md) — Visual verification and finish discipline.
- **Tool Schema Inventory (`runtime/src/riemann_rua/adapters/robodojo/xpl/session.py`)**:
  - `python(code: str)` — Execute a Python cell in the isolated `Worker` subprocess.
  - `finish(status: "done" | "keep_partial" | "stuck", summary: str)` — Signal episode completion from the agent loop (neutral task-agnostic statuses; does not terminate the simulator; see Section 6 below).
- **Skill Library**:
  - **None** — this eval-only release removes `runtime/skills/` and `riemann_rua.skills` completely (`skills: false` in `deploy.yml`; zero general or per-task skills are loaded or injected into the RoboDojo Python worker namespace).

### Section 5 — Open Development and Evaluation Logs

- Full chronological revision history and compliance audit trail are published in [`docs/development_log.md`](development_log.md).
- Episode runtime artifacts (`events.jsonl`, `cells.jsonl`, `states.jsonl`, `pictures/`, `result.json`) record only public observations, agent tool calls, executed joint commands, and factual receipts — never simulator ground truth or hidden evaluator state.

### Section 6 — Observation and Execution Boundaries

| Boundary | Exact Implementation |
| --- | --- |
| `TASK_ENV` methods called by `policy/Riemann-RUA/deploy.py` | **Only** `TASK_ENV.is_episode_end()`, `TASK_ENV.get_obs()`, and `TASK_ENV.take_action(action)` |
| `TASK_ENV` attributes never accessed | `success`, `reward_manager`, `get_score`, `step_lim`, `take_action_cnt`, `task_name`, `eval_seed`, `env_seeds`, `layout` |
| `trial_end` payload | `obs={}` (empty dict; never forwards evaluator verdict or score) |
| Early agent `finish()` handling | `PolicyHost` returns an empty action chunk; `policy/Riemann-RUA/deploy.py` passively holds the last validated observed `left_arm_joint_state`, `left_ee_joint_state`, `right_arm_joint_state`, `right_ee_joint_state` via `TASK_ENV.take_action(...)` until `TASK_ENV.is_episode_end()` returns `True` (in `EVAL_ENV_TYPE=debug` mode, `PolicyHost.get_action()` returns `hold_still(last_obs)` as finite `np.float32` arrays directly) |
| Observation whitelist (`runtime/src/riemann_rua/adapters/robodojo/clean/state.py:parse_obs`) | Reads **only** `instruction`, `extra_info.detailed_instruction`, `state.{left,right}_{arm_joint_state,ee_pose,ee_joint_state}`, and `vision.cam_{head,left_wrist,right_wrist}.color`. Explicitly ignores `additional_info`, `step_limit`, `task_name`, `eval_seed`, `layout`, `depth`, `success`, and `score`. |
| Action format & dimensions | Dict of 4 finite float joint-target vectors (`left_arm_joint_state` [6], `left_ee_joint_state` [1], `right_arm_joint_state` [6], `right_ee_joint_state` [1]; `np.float32` from policy server, `list[float]` from stdlib client passive hold) validated against `XPolicyLab.utils.process_data.get_robot_action_dim_info("arx_x5")` (`6, 1, 6, 1`). |
| Image handling in `policy/Riemann-RUA/` | Zero image decoding, zero BGR/RGB channel swapping, and zero raw JPEG re-encoding anywhere in `policy/Riemann-RUA/`; stock XPolicyLab `uint8` RGB arrays are passed directly. |

---

## 4. Static Robot Parameters vs. Removed Rollout-Tuned Heuristics

In accordance with the official RoboDojo evaluation compliance rules, every parameter retained in this branch is a **static mechanical/kinematic/camera parameter** of the ARX X5 robot and RoboDojo workspace, whereas all rollout-tuned reflexes, speed profiles, and legacy multi-benchmark code have been removed:

### Retained Static Physical & Interface Parameters

- **URDF / Link Geometry**: `runtime/src/riemann_rua/robot/assets/X5A.urdf` and `runtime/src/riemann_rua/robot/assets/robot_model.npz` (ARX X5 robot description).
- **Static Calibration (`runtime/src/riemann_rua/robot/control/{rig,chain}.py`, `runtime/src/riemann_rua/robot/perception/{cameras,vlm_geom}.py`)**: Exact static ARX X5 arm base poses (`(-0.30, -0.45, 0.765)` / `(+0.30, -0.45, 0.765)`, heading `π/2`), URDF joint limits, link6-to-grasp-point (`0.145 m`) and fingertip (`0.158 m`) offsets, linear URDF parallel-jaw opening span (`2 × 0.044 m = 0.088 m`, static mechanical jam bound `0.90`), head/wrist pinhole camera models, and nominal tabletop bounds (`z = 0.765 m`).
- **Uniform Motion Rate (`runtime/src/riemann_rua/adapters/robodojo/clean/ik.py`)**: Single static `Speed` profile (`v1`: `0.15 rad/step` per joint, `8` max settle steps, `0.02 m` / `8°` interpolation step).

### Removed Rollout-Tuned Heuristics, Training Pipelines & Privileged Access

In this eval-only inference release, all legacy `R0–R3` driver/IK/scene files, training scripts (`projects/`), native oracle runners (`backend.py`), and non-RoboDojo adapters have been physically deleted:

| Component | Compliance State (`Riemann-RUA` Eval-Only) | Reason |
| --- | --- | --- |
| `projects/`, `adapters/robodojo/backend.py`, `core/models/script.py` | **Deleted from branch** | Sections 2 & 6: Zero training code, zero oracle hooks, zero scripted replay on eval-only submission branch |
| `policy/Riemann-RUA/{deploy,model}.py` & `xpl/{adapter,session}.py` | Strict 3-method `TASK_ENV` boundary (`is_episode_end`, `get_obs`, `take_action`), `{}` in `trial_end`, passive hold on early finish, `step_limit=None`, disabled `script`/`RIEMANN_RUA_SCRIPT`, direct `XPolicyLab.model_template.ModelTemplate` inheritance, neutral `finish(status: done \| keep_partial \| stuck)` tool schema | Sections 2, 4, 6: Zero evaluator/budget leakage; official XPolicyLab interface |
| `runtime/src/riemann_rua/adapters/robodojo/clean/driver.py` | Isolated clean driver with all `R0–R3` tuned reflexes removed (`SLIP_PITCH`, `OPEN_RAISE_LAG_M`, `SUSPECT_LAG_MM`, `PRESSED_HOLD_M`, `HELD_SHIFT_M`, `THIN_HOLD_M`, `FREE_GAP_M`, `RELEASE_SHORT`, `DROP_READING`, `STOP_LAG_M`, `RAISE_LAG_M`, `CLEAR_RAISE_M`, `NEAR_MISS_M`, `FLIP_PITCH`, `SWING_OFF_M`, `OTHER_PUSH_M`, `CONFIRMED_MIN`) | Sections 3 & 8: Exact planned IK/joint execution with factual `Move`/`Grip` receipts only |
| `runtime/src/riemann_rua/adapters/robodojo/clean/ik.py` & `runtime/src/riemann_rua/robot/control/rig.py` | Single uniform static velocity profile (`SPEEDS = {"v1": Speed()}`), exact `π/2` base heading, linear `0.088 m` URDF jaw span, and static mechanical jam bound `0.90` (no `v2`/`v3`, no `0.78`, no re-fitted curves) | Section 3: Eliminate rollout-tuned motion and gripper heuristics |
| `runtime/src/riemann_rua/adapters/robodojo/clean/{segmenter,scene,host}.py` | Pure-RGB task-agnostic segmentation and multi-view geometry with zero object-word branches, zero `R0–R3` hover/height heuristics, and fixed `riemann_rua.robot.perception.vlm_geom` import for `goto_points` / `rotate_around_pivot` | Section 3: Task-agnostic RGB geometry without broken imports or hidden heuristics |
| `runtime/prompts/robodojo/01–06`, `harness/{prompts,episode}.py` | Single static prompt shared across all tasks; surfaces official `obs["instruction"]` and `obs["extra_info"]["detailed_instruction"]` verbatim; zero `[PEAR Status: ...]`, `"still receiving observations"`, premature-`finish()` refusals, or `"step X of None"` | Sections 1, 2, 3, 6: Pure static guidance and clean observation/termination contract |
| `runtime/skills/` & `runtime/prompts/ladders/` | Deleted from branch; `skills: false` by default | Sections 1 & 4: Zero skill library or scoring ladders |

---

## 5. Verification Status

- **Static, Unit & Linux Submission Verification**: Verified via `PYTHONPATH=policy/Riemann-RUA/runtime/src python -m riemann_rua.cli check`, `bash -n policy/Riemann-RUA/*.sh`, `python -m py_compile policy/Riemann-RUA/model.py policy/Riemann-RUA/deploy.py`, zero-hit XPolicyLab adapter-check greps, standalone-directory copy simulation test, wheel packaging check, sensitive-data scan, local `pytest` (76 passed + 36 subtests), Linux `unittest` (61/61 passed incl. `sys.modules` isolation), Linux Landlock/seccomp sandbox verification (`tests/engine/test_sandbox.py`, 6/6 escapes blocked), official `EVAL_ENV_TYPE=debug` (plain + `DEBUG_OBS_ENCODED=1`), and official `EVAL_ENV_TYPE=sim` (local BF16 27B vLLM TP=4 + Isaac Sim).
- **XPolicyLab Debug & Simulator Closed Loop**: Verified on Linux with official `XPolicyLab` under `EVAL_ENV_TYPE=debug` (both plain RGB arrays and `DEBUG_OBS_ENCODED=1`, 10×20 steps to `[MAIN] eval finished`) and `EVAL_ENV_TYPE=sim` (local auto-launched BF16 27B `vLLM` TP=4 + RoboDojo Isaac Sim on `stack_bowls`, `seed=0`, `EVAL_NUM=1`, exit code `0`, clean GPU release).
- **RoboDojo Evaluation Summary**: Seed-0 2,100-episode evaluation results for `Riemann-RUA-27B` are recorded in [`docs/summary.md`](summary.md).
