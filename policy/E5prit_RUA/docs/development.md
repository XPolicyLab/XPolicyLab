# Development log

This is the public development record for **E5prit_RUA** (`e5prit-rua` `0.1.0`). The runtime, adapter, prompts, and tests in this tree correspond to this release.

## 1. Versions and evolution

| Version | Milestone | Scope and task-agnostic changes |
| --- | --- | --- |
| `v0.1` | Phase 1 · 2026-09 | Trained the **4D geometric autoencoder** on 4D robot manipulation data from **RoboTwin**, **VLABench**, **LIBERO-Plus**, and real-robot platforms. |
| `v0.2` | Phase 2 · 2026-10 | Trained and froze a single task-agnostic **4D-WAM** checkpoint ([`E5prit/e5prit_4dwam`](https://huggingface.co/E5prit/e5prit_4dwam), revision `69e3a35a56260fe00714560c682dbf71c4a164e8`) strictly on published official **RoboDojo** demonstration data (`RoboDojo-Benchmark/RoboDojo/tree/main/data`, zero rollout feedback). |
| `v0.3` | Phase 3 · 2026-11 | Accumulated task-execution experience across those three benchmarks and real robots. |
| `v1.0` | Phase 4 · 2026-12 | Built **E5prit_RUA** (`e5prit-rua` `0.1.0`) on **RoboDojo** with cross-episode isolation and official XPolicyLab WebSocket support. |

**Locked runtime configuration (`deploy.yml`)**: Codex CLI `0.177.3`, `protocol: ws`, `eval_batch: false`, `action_type: joint`, `env_cfg_type: arx_x5`, `isolation.kind: host` (pure-UUID `ep-<uuid12>` trace directories, ephemeral empty `ws-<uuid>` working directory, `codex --sandbox read-only`, and built-in `shell_tool` / `unified_exec` / `unified_exec_tty` / `view_image` / `shell_snapshot` disabled; optional `--internal` Docker container isolation via `E5PRIT_RUA_ISOLATION_JSON`). Default `deploy.yml` locks `agent.model: "gpt-6.3-astra"`, `agent.effort: xhigh`, `critic.enabled: true`, `critic.model: "gpt-6.3-astra"`, `critic.effort: high`, `limits.wall_seconds: 10800.0`, `limits.max_executions: 240`, `limits.max_task_decisions: 400`, `limits.max_resumes: 8`, auto-discovers staged read-only official RGB `weights/preview_videos`, and connects to local SAM 3.1 (`:8035`), MoGe-3 (`:8034`), and 4D-WAM (`:8036`) services on a single 8× RTX 4090 host (see [reproduction.md](reproduction.md) and [agent_submission.md](agent_submission.md)).

## 2. General skill library

The runtime exposes a single shared, task-agnostic interface loaded identically on every episode: **8 MCP tools** (`run_code`, `browse_reference_clip`, `sample_reference_window`, `verify_goal_visual`, `register_macro`, `magnify_view_roi`, `read_ops_guide`, `complete_episode`) and **80 sandboxed SDK callables** (`e5prit_rua/core/ops/`, full list in [reference.md](../e5prit_rua/core/ops/guides/reference.md)), with zero per-task skill packs or task-name branching:

- **Kinematics & motion planning** (`e5prit_rua/core/robot/arx_kinematics.py`, `e5prit_rua/core/ops/grasp_motion.py`): analytical IK, obstacle-avoiding single- and dual-arm trajectories, and surface/bimanual clearance checks.
- **Manipulation & contact primitives** (`e5prit_rua/core/ops/grasp_motion.py`, `contact_force.py`, `spatial_math.py`): general grasping, contact-aware release, compliant insertion/probing, pouring, planar turning, impact strokes, and projective geometry helpers.
- **4D-WAM execution** (`e5prit_rua/core/engine/wam_guard.py`, `e5prit_rua/core/link/wam_client.py`): 0-tick kinematic/clearance action screening (`wam_propose`) and short-horizon execution (`wam_act`) with per-step kinematic/clearance checks, idle-arm locking, and stall abort configured in `deploy.yml`.
- **Zero-tick visual servoing** (`e5prit_rua/core/ops/visual_servo.py`, `scripts/generate_wrist_silhouettes.py`): classical CV segmentation, template matching, visual-hull carving, wrist jaw-gap sensing using `wrist_finger_silhouettes.npz` (derived offline from public ARX-X5 URDF/STL/camera specs), and IK-alternative suggestions.

All motion, contact, and safety defaults are task-agnostic engineering settings derived from static ARX-X5 hardware specs and open-source upstream defaults (see [NOTICE.md](../third_party/NOTICE.md)), with zero tuning on RoboDojo evaluation layouts; every primitive argument remains runtime-overridable from live episode observations.

## 3. Development data and isolation protocol

- **4D geometric autoencoder training**: 4D robot manipulation data collected from **RoboTwin**, **VLABench**, **LIBERO-Plus**, and real-robot platforms.
- **4D-WAM training**: Strictly on published official **RoboDojo** demonstration data (`https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data`). No RoboDojo evaluation layout rollout feedback, rewards, failures, or execution logs were used for 4D-WAM training.
- **Episode isolation protocol**: One fresh process, pure-UUID trace directory (`ep-<uuid12>`), ephemeral empty working directory (`ws-<uuid>`), and fresh `CODEX_HOME` per episode; zero cross-episode memory or shared writable cache.

## 4. Post-freeze end-to-end verification

No RoboDojo rollout results were used for development, parameter tuning, or release selection; official benchmark scores are determined solely by the RoboDojo Committee evaluation. After freezing the release, the following checks were executed to verify isolation, official XPolicyLab WebSocket transport, service wiring, and runtime completion:

| Check | Command / Scope | Result |
| --- | --- | --- |
| Isolation & contract unit tests | `tests/test_host_isolation.py` | **12 passed** (pure-UUID `ep-<uuid12>` trace dirs, ephemeral `ws-<uuid>`, `codex-cli 0.177.3` built-in tool lockdown, `deploy.yml` defaults, `CODEX_HOME`/`auth.json` resolution, preview-video auto-discovery/symlink rejection, rollout token accounting, 4D-WAM SHA-256/strict-identity and stateless-reset checks). |
| Official WebSocket debug closed loop (`EVAL_ENV_TYPE=debug`) | `EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls default arx_x5 joint 0 0 0 <policy_env> <eval_env>` (both plain RGB and `DEBUG_OBS_ENCODED=1`) | **Passed** (`10/10` episodes to `[MAIN] eval finished` with `[E5prit_RUA][DEBUG] wiring ok: mcp=8 sdk=80 cad=wrist_finger_silhouettes.npz`). |
| Single-layout simulator end-to-end verification (`EVAL_ENV_TYPE=sim`) | Official XPolicyLab WebSocket loop on one standard `stack_bowls` layout (`arx_x5`, `action_type=joint`, `eval_batch=false`, `gpt-6.3-astra` `xhigh` / critic `high`, local SAM 3.1 + MoGe-3 + 4D-WAM verified via `services/verify_services.py --strict-identity`, read-only `weights/preview_videos` auto-discovered) | **Completed cleanly** (`368` simulation steps, `35` tool calls, `~10.8 min` wall-clock, score `100.0`, zero technical errors, complete rollout token accounting, pure-UUID trace directory). |

This single-layout verification confirms end-to-end XPolicyLab WebSocket transport, local service health, episode isolation, and runtime completion; it is **not** an official leaderboard score. Complete verification records are retained by the contributor and are available to the RoboDojo Committee upon request.
