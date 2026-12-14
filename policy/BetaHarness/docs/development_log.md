# BetaHarness: Development and Evaluation Log

This document provides the public development and evaluation summary requested by **Section 5 of the RoboDojo Agent Track Rules**: component versions, changes to task-agnostic modules and their rationale, development data sources and procedures, aggregate local evaluation observations, and how the submitted release relates to the development history.

The complete episode-level records behind the local results summarized here (per-episode context, executed Python cells, action counts, native client receipts, and videos) are retained by the submitting team and can be provided to the RoboDojo Committee upon request (sanitized of credentials and without privileged simulator state).

> **Important notice:** No benchmark score in this file is an official RoboDojo leaderboard result. All reported numbers come from local evaluations on our own hardware using the RoboDojo simulator client. The submitted package is a frozen, single-system, task-agnostic agent; no historical logs, scores, or trajectories are supplied as runtime inputs.

Release `0.2.1rc7` · executable source `0c3d8d5d6fd3719f876ea0d961953f4582d840da` · wheel SHA-256 `3247fcd02f056c7be305c3b0d52f3fbae25ca2cf31f2ed01d38903d40f8b71f8`. The final packaging commit is recorded below in the submission ZIP.

---

## 1. Version History and Evolution

| Date | Version / Commit | Summary of State | Reason for Change |
| --- | --- | --- | --- |
| 2026-11-20 to 11-22 | Upstream baseline (`PyRUA-Lean` `6013f1fa`) → early staged harness (`dae42ac5` → `dc27b32a`) | Built on `PyRUA-Lean` and `RPent` (Apache-2.0; see `NOTICE`). Reworked the harness into a staged episode-local context manager (explicit plan, phase, notes, observation freshness), removed internal checker tolerances from operating guides (e.g., return-to-origin `0.15 m / 20°`, gripper `>0.8/0.9`, upright liquid checks), and unified operating instructions into a single task-agnostic resident guide (`fieldguide/x5.md`). | Align with the 2026-11-14 Agent Track Rules (remove checker disclosures and task-specific rules), restore full numerical Python and X5 TCP control parity, and isolate per-episode state. |
| 2026-11-22 to 11-23 | General-purpose capability development (`297e0458` → `73be6395` → `2275a60d` → `23a6744d` → `72906325` → `efe507d4` → `226a4cb6` → `a889ef15`) | Added general-purpose capabilities applied identically across all tasks: workspace centering heuristics (`L11`), clearance verification and 3D agent-supplied obstacle-box trajectory preview (`L70`, `trajectory_preview.py`), preview-and-execute waypoint commitment (`preview_trajectory` / `execute_preview`), side-grasp alignment (`L134`), and dual-arm handoff/staging coordination (`L75`). | Improve general-purpose collision avoidance, grasp stability, and dual-arm coordination across the full task suite. |
| 2026-11-24 to 11-30 | Evaluated frozen snapshot (`57dbfb4b`) | Frozen single-system configuration used for the 34-task × 50-layout local evaluation (`gpt-6.2-astra`, medium reasoning, ordinary tier, RGB + joint state, 3,000 s episode budget, seed 0). | Measure the frozen general system across all 34 non-Open base tasks (plus applicable `_random` variants). |
| 2026-11-27 to 12-01 | Submission preparation releases (`0.2.1rc1` `4f9491f8` → `0.2.1rc2` `887612c` → `0.2.1rc3` `d24573b`) | Exported `57dbfb4b` into a clean standalone preparation repository without runtime research archives; removed retired multi-benchmark runners, obsolete `knowledge/` files, and legacy wrappers (runtime source shrunk from 75 to 39 files, wheel shrunk ~66%); preserved `fieldguide/x5.md`, control, IK, and preview identically. Qualified clean installation and plain/encoded official debug on XPolicyLab `e17e8b0`. | Packaging hygiene, dependency reproducibility, and XPolicyLab adapter qualification. |
| 2026-12-04 to 12-05 | Submission candidate (`BetaHarness`, `0.2.1rc7`) | **Section 6 compliance:** Removed `_finalize_policy_finish` (zero access to `reward_manager`, `env.success`, `env.end_flag`, `get_obs_batch`); replaced with worker retirement + stationary hold actions until native `TASK_ENV.is_episode_end()`. **Host & engineering:** Merged mid-run `unstable` layout exclusion accounting (`2955b94`), removed `success_nums`/`fail_nums` reads from `episode_client.py`, decoupled `eval_env.py` from X5 robot geometry registration in `release_check.py`, aligned `frozen/xpolicylab.json` / `xpolicylab.sha256` (36 files including `utils/action_chunks.py`) to `XPolicyLab/main@6c6fb8ec5d6ab7851f06bf73cd159dc3f85f23e1`, and unified package/CLI/env naming under `BetaHarness` (`betaharness` / `BETAHARNESS_*`). | Full Section 6 evaluator-boundary compliance, mid-run unstable layout robustness, X5 geometry compatibility on RoboDojo `87c8315`, and self-contained packaging for `XPolicyLab/main`. |

---

## 2. Software, Model, and Configuration Versions

| Component | Version / Value |
| --- | --- |
| Adapter / Package | `betaharness` `0.2.1rc7` (`policy/BetaHarness/`, wheel `betaharness-0.2.1rc7-py3-none-any.whl`) |
| Evaluated Source Snapshot | `57dbfb4baa31b1cdd95151f42f81d1758dff3898` |
| Resident Guide (`fieldguide/x5.md`, stripped of comment markers) | SHA-256 `a4d8c04cd9fe994a444abd70dec877f7d34d5e7231a296b4e934acb161a8f29e` |
| Foundation Model | `gpt-6.2-astra` (reasoning effort: `medium`, service tier: `ordinary`) |
| Model Runtime | Codex CLI `rust-v0.167.0` (SHA-256 `cdcb45aaa01d0f14e298985e09465aebccd47f64ecd298aea44814af7b62bbda`) or OpenAI-compatible API endpoint (`BETAHARNESS_BASE_URL`) |
| Embodiment / Action Space | `arx_x5` / `joint` (2 × 6 arm joints + 2 × 1 gripper commands), RGB-only (depth filtered) |
| Episode Budget | 3,000 seconds wall-clock per episode; fresh Python session & model context per episode |
| VLA / Local Policy Weights | None (inference-only agent; optional SAM3 segmentation weights are external and not required by the base launcher) |
| XPolicyLab Pin | `6c6fb8ec5d6ab7851f06bf73cd159dc3f85f23e1` (36 files locked including `utils/action_chunks.py`; historical profile retained for compatibility) |
| Python / OS | CPython 3.11 / Linux x86_64 |

---

## 3. Development Data Sources and System Boundaries

1. **Upstream Code Attribution:** BetaHarness builds on `PyRUA-Lean` (Apache-2.0) and `RPent` (Apache-2.0, arXiv:2607.08448). Upstream notices and copyright headers are preserved in `NOTICE` and source headers.
2. **Task-Agnostic & Inference-Only Design:**
   - The submitted system is a single frozen, task-agnostic agent (`fieldguide/x5.md` + general kinematics and trajectory-preview tools) applied identically across all tasks.
   - No task-specific prompts, task-name routing, task-specific scripts, checker tolerances, or cross-episode memory stores exist in the submitted system.
   - No local VLA/policy weights are trained or switched per task.
3. **No Privileged Simulator Access:** The runtime uses only official RGB images, proprioceptive joint state, and the official `obs["extra_info"]["detailed_instruction"]`. No simulator depth, USD/CAD object meshes, oracle object states, or internal reward/checker states are exposed to the agent.

---

## 4. Aggregate Local Evaluation Summary (Source Snapshot `57dbfb4b`)

The frozen snapshot `57dbfb4b` was evaluated locally on the 34 non-Open RoboDojo base tasks (`eval_seed=0`, `gpt-6.2-astra` medium/ordinary, 3,000 s budget, including applicable `_random` variants). Following RoboDojo's official sequential backfill loop for environment-excluded `unstable` layouts, we completed 14 supplemental valid episodes (`deposit_coin` L51–55 after L50 was confirmed `unstable`, `fill_egg_holder` L50–52, `imitate_sorting_sequence` L50–55; 7 success, 7 failure) to reach a full **50 valid episodes per task (1,700 valid episodes total)**.

- **Coverage (official sequential backfill protocol):** **1,700 / 1,700 valid episodes** (**1,318 success**, **382 failure**; 50 valid episodes per base task).
- **Aggregation formula:** Agent Track standard — per-task average over valid episodes (merging base + `_random` variants of the same base task), equal task weighting within each dimension, equal weighting across the 4 non-Open dimensions.

| Dimension | Valid / Quota | SR (%) | Score |
| --- | ---: | ---: | ---: |
| Generalization (12 tasks) | 600 / 600 | 74.50% | 78.87 |
| Precision (8 tasks) | 400 / 400 | 75.50% | 79.46 |
| Long-Horizon (8 tasks) | 400 / 400 | 73.25% | 80.68 |
| Memory (6 tasks) | 300 / 300 | 92.00% | 92.17 |
| **Overall (4-dim equal weight, w/o Open)** | **1,700 / 1,700** | **78.81%** | **82.79** |

### Principal Failure Concentration (Diagnostic Observation Only)
Failures were concentrated in fine-tolerance insertion/placement and tight-clearance manipulation:
- `fill_egg_holder` (0/50), `store_laptop_and_headphones` (3/50), `insert_key` (5/50) — 142 failures combined (37.2% of all 382 failures);
- `pour_liquid_into_cup` (18/50), `hang_mugs` (24/50), `make_kong` (29/50).

These failure analyses were recorded strictly for post-hoc transparency and were **not** used to further tune the submitted release.

### Operational Notes on Local Batch Collection
- Initial valid scored outcomes (both successes and failures) were preserved without cherry-picking retries; both successes and failures occupy task quota.
- In the original batch, 38 positions that lacked scores due to infrastructure/unscored interruptions were re-run once each under the identical frozen strategy (`57dbfb4b`) and logged separately.
- For the 14 layouts confirmed `unstable` by the simulator, sequential backfill advanced to the next public layout indices (`deposit_coin` L50 also confirmed `unstable` → L51–55; `fill_egg_holder` L50–52; `imitate_sorting_sequence` L50–55), matching RoboDojo's official evaluation loop.
- Note that the 50-layout local run used the pre-Phase-1 `deploy.py` active-finish hook (`_finalize_policy_finish`). Phase 1 replaces that hook with stationary hold-to-native-end for strict Section 6 compliance; official evaluation will measure the final submitted package directly.

---

## 5. Historical verification of the Phase 2 package (`0.2.1rc5` / `b8d2909`)

- **Unit & Integration Tests:** `python -m pytest -q` → **250 passed, 0 skipped, 0 failed** (including Section 6 hold-to-native-end tests and 24 `unstable` layout exclusion tests covering 8 end-to-end scenarios: normal, pre-lease exclusion, mid-run exclusion, all pre-lease excluded, all excluded during Hold, post-retirement exclusion + next episode Hold-to-end).
- **Release Integrity:** `python tools/build_release.py` and `python tools/verify_release.py` → **PASS** (historical rc5 wheel SHA-256 `ae031886df30d6dec64b2bce915f2afc6d139d7750b0ec12b61342b11dcfc7f6`).
- **Clean Installation:** Isolated Python 3.11 venv `bash install.sh`, `host_check.py`, and `pip check` → **PASS**.
- **Official Debug Client (`XPolicyLab/main@6c6fb8ec5d6ab7851f06bf73cd159dc3f85f23e1`, local model fixture):**
  - Standard Debug (`DEBUG_OBS_ENCODED=0` and `1`): **10/10 episodes each, 200 native actions each, `[MAIN] eval finished`**.
  - Early-finish Hold Debug (`DEBUG_OBS_ENCODED=0` and `1`): **10/10 episodes each** (5 policy actions + 195 Hold actions per mode, all passing `validate_action_chunk` and `validate_robot_state_dict`).
  - Historical host compatibility suite: **13/13 passed**.
- **Technical Report Publication Plan:** A technical report detailing BetaHarness's staged context management, trajectory-preview commitment, and empirical analysis across 34 RoboDojo tasks is scheduled for public release by **December 28, 2026**.

Packaged Git revision: `3e539301ad18d19253109f997d6eae19d216c255`.
