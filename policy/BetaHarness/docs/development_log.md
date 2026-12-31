# BetaHarness Development and Evaluation Log

**Release candidate (2026-12-31):** Clean-Verify · `0.2.1rc7+v2.s0.2.basectrl.1.clean.1.verify.2.2` · wheel build `3receipt`\
**Bundled wheel SHA-256:** `a473cd3d331c08682b19bf88725ff73f40ab170e63384a06db97cdba96ee1bc5`\
**Previous PR #281 revisions:** [7dba5fb](https://github.com/chengpeip/XPolicyLab/tree/7dba5fb111c7d186d4de256733de458b0bc2e9c3/policy/BetaHarness) → [26dabd8](https://github.com/chengpeip/XPolicyLab/tree/26dabd8cd8219ee4ef66d456f623813b05449c0f/policy/BetaHarness)

Local bench and entry checks reported below are engineering verification records for the frozen package; they are not official RoboDojo leaderboard scores.

## Architecture and compliance summary

This submission (`3receipt / a473cd3d`) packages a self-contained, evaluation-only hosted-model agent behind standard XPolicyLab public callbacks:

1. **First-principles ARX X5 motion control:** `hosts/robodojo_tools.py`, `x5_constants.py`, and `x5_adapter.py` implement a task-agnostic motion layer built strictly from public ARX X5 mechanical/SDK specifications and uniform numerical contracts — with exact requested-pose IK execution, unified endpoint tracking feedback, verbatim confirmed-command gripper holding, explicit opt-in wrist symmetry (`symmetric=False` by default), and synchronized smooth dual-arm homing.
2. **Strict public observation & evaluator boundaries:** `deploy.py` invokes only `get_obs`, `take_action`, and `is_episode_end` on `TASK_ENV`, and `reset`, `update_obs`, and `get_action` on the policy client. `release_check.py` verifies only BetaHarness's own bundled wheel and pinned Codex CLI binary. No hidden evaluator state, step budget, seed, or task-specific prior enters any prompt or controller path.
3. **Public robot, camera & software provenance:** All kinematic chains, link geometry, speed references, gripper span, and fallback camera constants derive strictly from public specifications (`X5A.urdf`, `Assets/Robots/x5/robot_config.yml`, `env_cfg/robot/dual_x5.yml`, `env_cfg/camera/camera_config.yml`, `env_cfg/camera/template.py`, `env_cfg/arx_x5.yml`, ARX5 SDK `config.h`, and 9 public link STL meshes), while general software engineering parameters (`robodojo_tools.py`, `demo_reference.py`, `history_review.py`, `fieldguide/x5.md`) are itemized separately in [sources.md](sources.md).
4. **General-purpose perception preview & finish review:** Combines `3D Preview v2` (nominal CAD trajectory overlay and swept clearance, tagged explicitly as `"preview"` attachments distinct from live camera frames), optional official demo video boards (`inspect_demo` from pinned public MP4s), and bounded zero-history public-evidence finish verification (`Verify v2.2`).

## Control-layer design & parameter provenance (`3receipt / a473cd3d`)

Every control parameter in `hosts/robodojo_tools.py`, `x5_constants.py`, and `x5_adapter.py` is either a published ARX X5 mechanical/SDK specification or a general, task-agnostic software engineering parameter validated solely on standalone MuJoCo fixtures:

| Component | Implementation (`3receipt / a473cd3d`) | Parameter provenance |
|---|---|---|
| **Motion subdivision & speed bounds** | Synchronous per-axis joint subdivision bounded by `_JOINT_STRIDE = JOINT_SPEED_RAD_S * COMMAND_INTERVAL_S`, plus straight-line IK waypoints (`path='line'` / `'auto'`) | Per-axis speeds `(5.0, 5.0, 5.5, 5.5, 5.0, 5.0) rad/s` from public ARX5 SDK `config.h` (`L100–L110`); `COMMAND_INTERVAL_S = 0.055 s` is an independent nominal bench sampling interval |
| **Unified endpoint feedback** | Uniform command-target tracking check across two consecutive observations (`_FEEDBACK_SAMPLES = 2` max verification repeats, merged with caller-specified `settle=0..21`) | Numerical resolution matches the IK solver defaults (`POSITION_M = 0.002 m`, `ROTATION_DEG = 1.0°`); `_FEEDBACK_SAMPLES = 2` is a general closed-loop verification choice |
| **Factual execution receipts** | Separately reports `reached`, `settled`, `tracking`, `hold_complete`, `dist_to_target_m`, `orientation_error_deg`, `tracking_lag_m`, `frame_delta_m`, `frame_delta_deg`, and `dq_rad` | Pure FK/joint telemetry against requested target; no inferred obstruction or contact-classification branches |
| **Gripper hold (`_keep`)** | Re-emits the last confirmed gripper target verbatim (or validates the `[0, 1]` public command echo when no prior command exists) | Exact command-state preservation; zero empirical thresholds |
| **IK reachability & diagnostics** | Solves only the exact requested target pose; unreachable targets execute `0` steps and return factual `nearest_pose` position/orientation residuals | Existing multi-seed numerical IK solver (`robodojo_kinematics.py`); no automatic target substitution |
| **Tool-axis wrist symmetry** | Strictly executes the requested orientation by default (`symmetric=False`); evaluates the local `Rx(π)` half-turn equivalent only on explicit `symmetric=True` | Pure rigid-body symmetry about link6's pointing axis |
| **Synchronized dual-arm home** | Shared-clock linear joint interpolation smoothed by two 2-sample unit-area averages, bounded by `_JOINT_STRIDE` and `_TCP_STRIDE` (`0.6 m/s × 0.055 s = 33 mm`), with optional vertical lift `OPEN_WIDTH_M / 2` (`44 mm`) when `lift=True` (zero-step refusal with arm name and explicit `lift=False` guidance if unavailable) and unified `max_steps` accounting | `0.6 m/s` translational reference and `0.088 m` jaw span from ARX5 SDK `config.h` (`L100–L110`); `HOME_JOINT_RAD = radians(1°)/6` (`~0.002909 rad`), half-span vertical lift scale, and 2-sample moving-average smoothing are independent design choices (`HOME_TOL_RAD = 0.01` is retained in `x5_constants.py` solely for observation-only history/review reporting) |

## Version changelog

| Period (2026) | Scope and engineering changes | Verification |
|---|---|---|
| Nov | Initial `BetaHarness` coding-agent architecture (persistent per-episode numerical cells, dual-arm kinematics, motion planning; third-party attributions in [NOTICE](../NOTICE) and [sources.md](sources.md)), establishing PR #281 baseline `7dba5fb`. | Baseline retained at [7dba5fb](https://github.com/chengpeip/XPolicyLab/tree/7dba5fb111c7d186d4de256733de458b0bc2e9c3/policy/BetaHarness). |
| Dec 24–29 | Built `3D Preview v2` (CAD wireframe/mesh overlay and nominal swept-clearance inspection), `Verify v2.2` (official preview-video comparison boards, episode-local withdrawal-frame ring buffer, bounded `view_history`, structured finish review), and standard XPolicyLab Responses transport (`deploy.py`, `model.py`, `review_gateway.py`, `episode_runtime.py`, `26dabd8`). | Verified via independent MuJoCo fixtures, synthetic CAD/review suites, 26 adapter tests per host revision, 102 official demo MP4s verified & decoded, and official `EVAL_ENV_TYPE=debug` runs. |
| Dec 30–31 | **First-principles control refactor & receipt hardening (`3receipt / a473cd3d`):** Rewrote `hosts/robodojo_tools.py`, `x5_constants.py`, and `x5_adapter.py` around public ARX5 SDK speed bounds, unified endpoint feedback, verbatim gripper hold, exact IK reporting, explicit `symmetric` opt-in, and synchronized smooth homing; synchronized `staged_cells.py`, `trajectory_preview.py`, `public_receipt.py`, `fieldguide/x5.md`, `field_guide.py`, `v2/prompt.py`, and `model.py` (separating `"preview"` attachments from live camera observations and recording explicit `adapter_failed` / `reset` / `execution_unknown` retirement reasons in `standard.json`). | Verified strictly on standalone MuJoCo control fixtures (byte-identical trajectories), **395/395** Linux policy regression and boundary tests (362 core + 33 targeted), **26/26** adapter tests (20 subtests) per host revision, plus 30 official `EVAL_ENV_TYPE=debug` episodes and 2 post-freeze `EVAL_ENV_TYPE=sim` protocol checks on the identical motion/transport baseline (see [compatibility.md](compatibility.md)). |

## Independent MuJoCo control verification (`3receipt / a473cd3d`)

All control engineering and verification for `3receipt / a473cd3d` were conducted exclusively on standalone, deterministic MuJoCo single- and dual-arm fixtures constructed from public ARX X5 specifications (`X5A.urdf`, ARX5 SDK `config.h`), without RoboDojo layout rollout feedback:

| Standalone MuJoCo fixture suite | Result (`a473cd3d`) | Verification scope |
|---|---|---|
| Reciprocating contact cycles (explicit `settle=2`) | **54/54** sequences (**306/306** cycles, 6 steps/cycle) | Timely actuation and full reset across all three frequency tiers |
| 20–40 cm free-space cruise trajectories | **72/72** reached (1,099 steps) | Exact target arrival across full workspace sweep |
| Light-load carry-to-release trajectories | **48/48** completed (262 steps) | Zero premature surface contact and zero pre-release drops |
| Single- and dual-arm synchronized home | **6/6** collision-free (111 steps) | Exact waypoint parity across preview, preview-execute, and direct home; max path deviation 4.545 mm, max final error 0.047 mm |

## Official evaluation status

No official leaderboard evaluation has been run on `3receipt / a473cd3d` yet. Upon official evaluation, the evaluated Git commit, wheel and dependency SHA-256 digests, provider model metadata, and authorized official results will be preserved per Sections 5 and 7 of the RoboDojo Agent Track Rules.
