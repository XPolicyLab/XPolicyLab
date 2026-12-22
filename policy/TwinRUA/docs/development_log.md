# TwinRUA development and evaluation log

TwinRUA embeds `twin-rua 0.2.0` in [policy/TwinRUA/runtime/](../runtime/). All tasks use the
same prompts, controller and general skills, including guidance on push direction. The planner
receives RoboDojo's short and detailed instructions without task-specific supplements.

## Engineering history

| Stage | Engineering work | Behavior |
| --- | --- | --- |
| v0.1 | Split the Operator and Maintainer roles | The Operator selects actions. The Maintainer updates the object inventory for the current episode. |
| v0.2 | Added ARX-X5 kinematics, FCL collision checks and gripper primitives | The controller checks motion against robot geometry and supports grasp, release, hold and press actions. |
| v0.3 | Added multi-view fitting with SAM3, object tracking and wrist alignment | The agent fits objects to segmentation masks from calibrated head and wrist cameras and tracks them across observations. |
| v0.4 | Added a stateless Visual Critic | Each review uses the supplied visual evidence without conversation history. The Critic checks scene state or assesses task completion against the instruction. |
| v0.5 | Integrated the native RoboDojo `EvalEnv` | The adapter uses GPU cuRobo v2, calibrated RGB and measured arm and gripper proprioception. The supervised planner receives the API key through stdin and keeps it only in memory. Separate Landlock policies isolate the Operator and Maintainer on supported kernels. |
| v0.6 | Moved episode control and GPU cuRobo v2 to the WebSocket policy server | The client uses only `is_episode_end`, `get_obs` and `take_action`. Public joint and link6 readings drive FK, URDF and pinhole camera calibration, and deadband-aware gripper estimates. The planner receives the public instructions without a task name or layout. |

### v0.6 verification on 2026-12-22

Local checks against the working tree based on `f81a7f60` used recorded Isaac observations,
real GPU IK, a simulated evaluator and a stand-in planner. See the [submission boundary](submission_compliance.md).

| UTC | Duration | Check and result |
| --- | --- | --- |
| 14:30:31–14:30:53 | 22 s | In-process GPU solves passed. The worker exposed a cross-version NumPy pickle error. |
| 14:31:36–14:31:48 | 12 s | Both GPU modes passed after converting pipe payloads to numeric lists. |
| 14:36:34–14:36:44 | 10 s | Raw and encoded RGB debug launches passed. |
| 14:39:03–14:39:12 | 9 s | The shared decoder rejected an invalid extra camera in the test input. Supplied valid RGB for the unused camera. |
| 14:39:26–14:39:37 | 11 s | Startup exceeded the poll budget and shutdown interrupted finish. Shortened polling and allowed the planner to drain. |
| 14:40:48–14:41:09 | 21 s | The worker passed four WebSocket scenarios. |
| 14:42:06–14:42:28 | 22 s | In-process IK passed the same scenarios including a pose step. |
| 14:46:48–14:48:00 | 72 s | Reference transforms and configuration, 32/128-seed GPU solves, rollout checks, both WebSocket modes and both debug launches passed. |
| 15:20:46–15:21:53 | 67 s | With the thin-grasp reviews enabled, reference math, GPU solves, both WebSocket modes and both debug launches passed. |
| 15:23:47–15:23:54 | 7 s | All 19 existing unit tests and 17 thin-grasp tests passed with a stand-in critic provider. |

Caching the level base at reset reduced maximum root matrix error from 8.91e-7 to 8.43e-8
across 60 snapshots. Maximum camera translation error was 0.150 µm and focal error was
1.446e-6 pixels. FK passed every check, with maximum position error of 0.389 µm and
rotation error of 1.192 µrad on a moving arm. All 19 unit tests passed, including direct
closure onto a 1.9 mm coin or 2.4 mm cloth, a missed 40 mm block and a dropped 30 mm block.

The v0.6 working tree on `f81a7f60` adds wrist pad zooms to `visual_audit` because the closed
reading cannot distinguish an empty grasp from a thin pinch. At 640 × 480 both wrists project
the grasp site to (319.497, 311.331) at 77.569 mm optical depth. Both calibrated and fallback
crops contained the pad surfaces across the deadband. A 20 mm lift after the coin grasp
triggered one advisory comparison. The block miss triggered none. The Operator retained the
summary in oversized receipts. Empty verdicts and provider failures left Twin holds unchanged.

### Final compliance checks on 2026-12-23

The working tree based on `f81a7f60` uses both public fields from `TASK_ENV.get_obs()`,
`obs["instruction"]` and `obs["extra_info"]["detailed_instruction"]`. The planner receives
the detailed text when it is present and distinct. The runtime switches in
[submission.py](../submission.py) are task-agnostic engineering defaults fixed identically
across all tasks and episodes.

| Change | Purpose and verification |
| --- | --- |
| Validated single and batch responses before dispatch and preserved failures during cleanup | All five TwinRUA deployment tests passed. An empty chunk raises `ValueError`. A deliberate `finish` permits `[{"twin_rua": "hold"}]` to repeat the last command or the validated observed joints. |
| Separated a finish request from service completion | A planner crash, exit without finish, timeout or stall during an active episode now raises `RuntimeError` through `get_action`. Local planner subprocesses exercised these outcomes and confirmed deliberate completion. |
| Checked SAM3 before launching the planner in twin mode | Missing and unreachable URLs failed immediately. HTTP 404 on GET confirmed reachability. |
| Replaced three PNG encoders with direct RGB encoding | Wrist orientation, Twin crops and direction overlays all preserved every RGB pixel in roundtrip tests. |
| Prioritized configured GPU workers, added interpreter discovery and staged X5 assets, and filtered planner overrides | Tests passed for explicit selection, CPU-only fallback, staged assets and removal of task, seed, skill and harness variables. Bounded worker shutdown and planner process group cleanup on SIGTERM passed. |
| Recorded provider identity in metrics-only mode | JSON and streamed responses supplied `model` (recorded as `upstream_model`) and `system_fingerprint`. Both survived exchange cleanup in session telemetry. The fingerprint stayed out of the Codex response. |
| Removed the duplicate skill tree and its manifest entry after comparing all files | The skill tools read all 19 packaged files across namespaces and the doctor confirmed the same resource directory. |

The final local unit run on 2026-12-22 from 16:54:18 to 16:54:41 UTC took 23 seconds.
All 47 tests passed, including 17 new compliance checks, 17 thin-grasp and VisualCritic
checks, 8 gripper checks, 3 camera and FK checks across 60 recorded snapshots, and 2 native
reference checks. Both plain and encoded RGB WebSocket debug runs finished without tracebacks.
Shell syntax, Python compilation, deployment keys, image handling checks and diff whitespace
passed. The policy environment supplied PyYAML for the configuration check. All five shared deployment-loop contract checks passed for TwinRUA.


## Official evaluation record

No official success rate is recorded here. The [RoboDojo leaderboard](https://robodojo-benchmark.com/LeaderBoard)
is the source for published results. The evaluation record will include the run dates, provider
metadata, evaluator summary and rollout archive. Local checks verify integration only.
