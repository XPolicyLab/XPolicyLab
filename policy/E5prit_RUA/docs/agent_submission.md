# Agent Track Submission Boundaries

This document summarizes the execution, context, model, and isolation boundaries of **E5prit_RUA** (`e5prit-rua` `0.1.0`) under RoboDojo Agent Track Rules Section 7. All components are task-agnostic and reset completely between episodes.

## 1. Official RPC & Observation Boundary (`deploy.py`, `model.py`, `core/link/env_bridge.py`)

- **Evaluator contract**: `deploy.py` calls only `TASK_ENV.is_episode_end()`, `TASK_ENV.get_obs()`, and `TASK_ENV.take_action()` over stock XPolicyLab WebSocket transport (`protocol: ws`, `eval_batch: false`), validating every chunk with `validate_action_chunk` and emitting `{"wait": True}` keepalives during reasoning turns. `model.py` and `deploy.py` perform no image decoding or channel swaps.
- **Observation allowlist & static hardware constants (RoboDojo Issue #102 Q9)**: Consumes only 3 RGB camera views (`head`, `left_wrist`, `right_wrist`), proprioceptive arm/gripper joint and EE state, optional camera intrinsics/extrinsics, and the single task-conditioned text channel `obs["extra_info"]["detailed_instruction"]`. When the evaluator omits camera matrices, the runtime falls back strictly to public static ARX-X5 constants in `core/robot/arx_rig.json` paired with online `t=0` proprioceptive base calibration, table-plane geometry, and CAD-derived `wrist_finger_silhouettes.npz`. Never accesses `step_lim`, `take_action_cnt`, `reward_manager`, `success`, or hidden simulator state.

## 2. Context Assembly, Tools & General Skill Library (`core/orchestrator/`, `core/ops/`)

- **Fixed prompts & task text**: Task-agnostic system instructions (`templates/principles.md` + `templates/session_policy.md`) are identical across all tasks. The only task-conditioned inputs are verbatim `obs["extra_info"]["detailed_instruction"]` and optional read-only official RGB `preview_video/*.mp4` comparison (`ReferenceClipAnalyzer`, which never reads trajectory/state files or replays demonstration actions).
- **8 MCP tools** (`tool_router.py`): `run_code`, `browse_reference_clip`, `sample_reference_window`, `verify_goal_visual`, `register_macro`, `magnify_view_roi`, `read_ops_guide`, `complete_episode`.
- **80 sandboxed SDK callables** (`core/ops/`, full list in [reference.md](../e5prit_rua/core/ops/guides/reference.md)): organized into `grasp_motion`, `contact_force`, `spatial_math`, `visual_servo`, `world_state`, `wam_guard`, and `registry`. Zero task-name, seed, or layout branching exists anywhere in `core/`.

## 3. External Models & Local Services (`deploy.yml`, `policy/E5prit_RUA/services/`)

- **Reasoning & visual critic API**: Codex CLI (`0.177.3`) configured in `deploy.yml` with `agent.model: "gpt-6.3-astra"` (`xhigh`) and `critic.model: "gpt-6.3-astra"` (`high`) authenticated via a private Codex `auth.json` or any OpenAI-compatible Responses API endpoint (resolved from `E5PRIT_RUA_CODEX_HOME`, `CODEX_HOME`, or `~/.codex`; see [reproduction.md](reproduction.md)).
- **Single frozen 4D-WAM (`:8036`)**: [`E5prit/e5prit_4dwam`](https://huggingface.co/E5prit/e5prit_4dwam) (revision `69e3a35a56260fe00714560c682dbf71c4a164e8`) served locally via `services/wam4d_service.py` as one frozen checkpoint shared identically across all tasks, with startup SHA-256 verification of all three weight files, per-call stateless model reset (plus `POST /reset` on episode cleanup), and invocation through `wam_propose` (0-tick kinematic/clearance screening) and `wam_act` (short-horizon execution configured in `deploy.yml`).
- **Verified perception & action services**: Unmodified `facebook/sam3.1` (`services/sam3_service.py`, `:8035`), `Ruicheng/moge-3-vitg` (`services/moge3_service.py`, `:8034`), and 4D-WAM (`services/wam4d_service.py`, `:8036`) served over loopback HTTP and validated via `services/verify_services.py --strict-identity` (SHA-256, revision, statelessness, and non-mock checks across all three services).

## 4. Episode Isolation & Containment (`core/link/session_host.py`, `tests/test_host_isolation.py`)

- **Per-episode sandboxing (`host` vs optional `docker`)**: Every episode generates a pure-UUID trace directory (`ep-<uuid12>` under `E5PRIT_RUA_TRACE_DIR`, ignoring external `episode_dir` overrides), runs Codex inside a fresh ephemeral empty working directory (`ws-<uuid>`) in default `host` mode (`--sandbox read-only`), and uses a freshly populated `CODEX_HOME` stripped of credentials on exit. Stricter `--internal` Docker container isolation with an allowlisted CONNECT proxy is also supported via `E5PRIT_RUA_ISOLATION_JSON`.
- **Disabled built-in tools & zero cross-episode state**: Disables `shell_tool`, `unified_exec`, `unified_exec_tty`, `view_image`, `shell_snapshot`, `plugins`, `apps`, `multi_agent`, and `skill_mcp_dependency_install`. Episode-local `register_macro` helpers and in-memory scene state are wiped unconditionally at episode exit; rollout-level token usage is snapshotted to `token_usage.json` before `CODEX_HOME` cleanup.
- **Automated verification**: Verified by unit tests (`tests/test_host_isolation.py`, covering wire-level `codex-cli` tool lockdown, pure-UUID trace paths, `deploy.yml` lock, preview-video safety, and mid-turn token accounting).
