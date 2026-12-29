# BetaHarness Development and Evaluation Log

**Release candidate (2026-12-29):** Clean-Verify on BaseCtrlExec · `0.2.1rc7+v2.s0.2.basectrl.1.clean.1.verify.2.2` · wheel build `1transport`\
**Bundled wheel SHA-256:** `4f7f68be1ded1b2f901d9780ac7627348a9b8b3a043aa35e43de45879fbd22f7`\
**Previous PR #281 head:** [7dba5fb](https://github.com/chengpeip/XPolicyLab/tree/7dba5fb111c7d186d4de256733de458b0bc2e9c3/policy/BetaHarness)

Local measurements reported below are self-evaluation and ablation records for the frozen package; they are not official RoboDojo leaderboard scores.

## Summary of updates since PR #281 (`7dba5fb`)

This revision replaces the earlier adapter (`0.2.1rc7`) to address every review finding raised on PR #281 and align cleanly with XPolicyLab and RoboDojo Agent Track conventions:

1. **Zero evaluator probing or finish hinting:** Removed `eval_env.py` hashing (`xpolicylab.sha256` / `host_check.py`) and removed `finish(status="success")` reminder injection (`NATIVE_SUCCESS_REMINDER`). `release_check.py` checks only BetaHarness's own wheel and pinned CLI binary; `deploy.py` calls only `get_obs`, `take_action`, and `is_episode_end`.
2. **Zero simulator-measured object or scene priors:** Removed task-object dimensions (`3.5 cm` cube), hardcoded table bounds (`TABLE_X/Y`, `scene/default.yml` references), and empirical `joint5`/IK lookup tables from `fieldguide/x5.md` and kinematics. Robot kinematics, joint limits, and link geometry derive strictly from public specifications (`X5A.urdf`, `dual_x5.yml`, ARX5 SDK `config.h`, and public STL meshes).
3. **Standard public XPolicyLab integration:** Replaced the earlier research-only runner path with standard `reset` / `update_obs` / `get_action` callbacks, built-in official preview video loading (`episode_runtime.py`, `download_assets.sh`), and a bounded in-process HTTP finish-review client (`review_gateway.py`).

### Development and verification methodology

Core control (`BaseCtrlExec`), 3D CAD trajectory preview (`Preview v2`), and visual verification (`Verify v2.2`) were implemented and verified on independent MuJoCo fixtures, synthetic visual/replay test suites, and 294 Linux software regression tests. Prompts, tools, and verification rules are completely task-general with zero per-task branches or hidden evaluator inputs. Multi-condition local RoboDojo evaluations were used to run paired ablations and a frozen 34-task seed-0 measurement; no online RL, parameter search, or automated rollout-optimization loop is present in the submitted system.

## Version changelog

| Period (2026) | Scope and engineering changes | Verification |
|---|---|---|
| Nov | Initial `BetaHarness` coding-agent architecture (persistent per-episode numerical cells, dual-arm kinematics, motion planning; third-party attributions in [NOTICE](../NOTICE) and [sources.md](sources.md)), leading to the earlier `0.2.1rc7` PR #281 baseline (`7dba5fb`). | Historical baseline retained at [7dba5fb](https://github.com/chengpeip/XPolicyLab/tree/7dba5fb111c7d186d4de256733de458b0bc2e9c3/policy/BetaHarness). |
| Dec 24–27 | **Compliance cleanup & core module rebuild:** Stripped legacy evaluator probes, finish hints, scene/table/object-size priors, and unused experimental helpers. Engineered `3D Preview v2` (CAD wireframe/mesh overlay and nominal swept-clearance inspection) and `BaseCtrlExec` (unified command ledger, bounded endpoint settling, interpolated home motion). | Verified on independent MuJoCo motion fixtures, synthetic CAD/overlay tests, and 294 Linux unit/regression tests. |
| Dec 28 | **Verify v2.2 & package freeze:** Integrated official preview-video comparison boards (`inspect_demo`), episode-local withdrawal-frame ring buffer, bounded historical RGB lookup (`view_history`), structured landmark/orientation verification, and a 120-second review timeout guard with task-general prompts and rules. Froze the `Clean-Verify` wheel (`57a6c121...`). | Verified on offline visual/replay unit fixtures (zero object-level false rejections on verified success fixtures), schema/hash checks, and 294 regression tests. |
| Dec 28–29 | **Post-freeze local evaluations and XPolicyLab adapter:** Evaluated the frozen wheel on an 8-task diagnostic ablation panel and a 34-task seed-0 study (`339` scored positions), then integrated standard XPolicyLab public callbacks (`deploy.py`, `model.py`, `review_gateway.py`, `episode_runtime.py`). | 17 adapter tests passed on PR head & upstream XPolicyLab; 102 official demo MP4s verified & decoded; 50 official `EVAL_ENV_TYPE=debug` episodes passed across RGB, encoded JPEG, integrated, and split modes (see [compatibility.md](compatibility.md)). |
| Dec 29 | **Responses transport build.** Pinned initial views and episode-local caching, batched image replacement, review wait handling, proxy and CA support, and passive backend metadata. The adapter now forwards same-frame public calibration and validates commands against the host schema. | 294 Linux policy tests, 26 adapter tests per host revision, 50 Debug episodes and a 45-request synthetic tool and review sequence passed. |

## Post-freeze local ablation (eight tasks)

Executed after freezing the `Clean-Verify` wheel (`57a6c121...`) as a diagnostic component comparison across eight tasks × five positions (40 paired positions per condition, retaining all 40 native scores per condition) under the same nominal hosted model profile (`gpt-6.3-astra`, high reasoning):

| Condition | Successes | Mean score | Mean policy steps |
|---|---:|---:|---:|
| Bare (no preview, no visual review) | 26/40 | 70.625 | 415.775 |
| Bare + separate grasp-helper prototype (unshipped) | 25/40 | 73.500 | 389.450 |
| **Clean-Verify** (`BaseCtrlExec` + `3D Preview v2` + `Verify v2.2`, frozen) | **32/40** | **82.000** | **354.950** |

The study’s `Clean-Verify` wheel (`57a6c121...`) was frozen prior to this comparison; no code, prompt, or parameter changes were made from these runs.

## Frozen 34-task local evaluation (seed 0)

- **Coverage:** All 34 simulated non-Open tasks (12 generalization tasks with 5 regular + 5 random positions each; 22 other tasks with 10 regular positions each; 340 planned positions across 10 interleaved rounds, 328 distinct layout file digests, disjoint from the immediately preceding 40-position panel).
- **Frozen runtime settings:** Study `Clean-Verify` wheel (`57a6c121...`), `gpt-6.3-astra`, `reasoning_effort: high`, default tier, 3,000 s per-episode wall-clock budget, native host limits, official RoboDojo dataset revision `7289160159f99f9a65d3dc56921b053e14676326`. Single trial per position; no retry selection.
- **Transport note:** This study used the original frozen wheel via a local Codex app-server evaluation runner. The public XPolicyLab adapter uses the transport build above with the same prompts, planner, demo reader and review schemas.
- **Primary count:** **308 successes across 339 scored positions** (1 unstable simulator episode had no native score and remains missing; 1 episode with an anomalous joint observation remained in the primary count as a 50-point failure). Equal-weighted aggregation averages scored positions per task, tasks equally per dimension, and the four dimensions equally (pooled success rate: 90.86%; sensitivity bounds treating the 1 missing entry as 0 or 100: score `92.41–92.83`, SR `91.35–91.77%`). Per-task metrics are provided in [research_34.csv](research_34.csv).

| Dimension | Tasks | Successes / scored | Mean score | Success rate |
|---|---:|---:|---:|---:|
| Precision | 8 | 73/80 | 91.8750 | 91.2500% |
| Long-horizon | 8 | 70/80 | 89.0625 | 87.5000% |
| Memory | 6 | 59/59 | 100.0000 | 100.0000% |
| Generalization | 12 | 106/120 | 90.3750 | 88.3333% |
| **Equal dimension weights** | **34** | **308/339** | **92.8281** | **91.7708%** |

### Runtime cost and tool usage (339 scored episodes)

- **Mean cost per episode:** 464.02 policy steps, 842.70 s wall time, 7.64M total tokens (including cached input tokens).
- **Aggregate tool activity:** 19,225 preview calls, 17,446 generated plans, 13,824 confirmed plan executions; official video triplets loaded in 339/339 episodes, with 489 reference boards inspected across 269 episodes.
- **Finish verification activity:** 27 active `finish(status="success")` claims across 26 episodes produced 13 acceptances, 9 rejections across 8 episodes (7 followed by further physical actions, 1 reaching native success), and 5 unvalidated/fail-open outcomes. Host-terminated episodes complete directly without retrospective review.

### Descriptive failure breakdown (31 unsuccessful episodes)

Based strictly on public episode recordings and logs (no hidden grader state):

- **Occlusion or orientation ambiguity (7):** Target orientation or seated contact remained partially occluded from available camera views.
- **Temporal or repeated-contact limits (5):** Sequential/contact-order requirements lacked unambiguous visual confirmation.
- **Policy step-limit exhaustion (7):** Reached native step budget before declaring completion.
- **Step limit reached during rework (6):** Post-rejection or late-stage adjustments ran out of steps.
- **Earlier visible object loss/drop (4):** Object fell out of reach or workspace earlier in execution.
- **Visual misidentification (1)** and **anomalous joint observation (1)**.

## Official evaluation status

No official leaderboard evaluation has been run on this revision yet. Upon official evaluation, the evaluated Git commit, wheel and dependency SHA-256 digests, provider model metadata, and authorized official results will be preserved per Sections 5 and 7 of the RoboDojo Agent Track Rules.
