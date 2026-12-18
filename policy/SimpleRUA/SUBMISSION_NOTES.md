# SimpleRUA Submission Disclosures (`v1.3.0`)

- **Policy / Method Name**: `SimpleRUA` (strict 8-tool MCP Agent Track submission; does **not** include the separate experimental `SimpleDive` streaming runtime)
- **Contributor**: `HITSZ PHANES Lab`
- **Pinned Open-Source Runtime**: [`https://github.com/zhanxch/SimpleRUA/tree/2f024512565430be5667ddfb9a88da96ff876dbb`](https://github.com/zhanxch/SimpleRUA/tree/2f024512565430be5667ddfb9a88da96ff876dbb) (`submit/robodojo-agent-track`, MIT License; legacy URL `zhanxch/RUI` redirects here; the separate `SimpleDive` codebase lives on branch `simpledive`)
- **Upstream Foundation Model**: `gpt-6.3-astra` with `reasoning_effort: xhigh` (supports both Codex CLI MCP broker via `RUI_CODEX_BROKER_URL` and standard OpenAI-compatible `/chat/completions` via `OPENAI_BASE_URL` + `OPENAI_API_KEY`)

## 1. Compliance Remediation Summary (Addressing Committee Review)

All three items raised in the Committee compliance review have been resolved in `v1.3.0` (`2f024512565430be5667ddfb9a88da96ff876dbb`):

1. **Zero `step_limit` reads or usage**: Removed all `step_limit`, `step_lim`, and `episode_step_limit` reads from `ari` and `deploy.py`. Episode termination is governed strictly by the evaluator's public `TASK_ENV.is_episode_end()` signal; step counts are tracked only locally for executed actions.
2. **Zero RoboDojo-iterated guardrail tuning or tool pruning**: Removed `DecoupledIKContinuityGuard` (`0.25/0.25 -> 0.35/0.55 rad`), Cartesian `auto_bisect`, and all Round 1 replay/ablation-derived heuristics. Replaced with pure hardware-derived ARX-X5 URDF joint limits, a generic `> pi/2 rad` IK branch-flip check (`guardrails: "on"`), and the full uniform 8-tool MCP surface (`observe`, `zoom_inspect`, `measure_geometry`, `check_reach`, `execute_chunk`, `execute_joint_hold`, `pick_and_verify`, `place_and_release`).
3. **Strict public `TASK_ENV` interface & zero evaluator state mutation**: Removed all writes to `TASK_ENV.success` / `TASK_ENV.end_flag` (deleted `_fail_unfinished_environment()`) and removed all internal manager access (`robot_manager`, `camera_manager`, `reward_manager`, `take_action_cnt`, `get_detailed_instruction`). Runtime interaction with `TASK_ENV` uses exclusively its three public methods: `get_obs()`, `take_action()`, and `is_episode_end()`, backed by pure-CPU ARX-X5 URDF FK/IK and static robot/camera hardware calibration (`ari/adapters/robodojo/x5_embodiment.py`).

## 2. Frozen Implementation & Eval-Only Scope

All executable Python modules, shell entry points, and `deploy.yml` defaults in `policy/SimpleRUA/` match `deploy/robodojo_xpolicylab/` at commit `2f024512565430be5667ddfb9a88da96ff876dbb`. `download_runtime.sh` installs the exact pinned `ari` (`robot-use-interface`) runtime from that commit.

`SimpleRUA` is an eval-only, zero-training Agent Track submission: no demonstration dataset conversion (`process_data.sh`), training pipeline (`train.sh`), or downloadable VLA weights exist. Every RoboDojo task executes under the identical generic system prompt, the evaluator's live official Detail Description (`obs["extra_info"]["detailed_instruction"]`, failing closed if absent), identical 8-tool MCP surface, strict GT-free observations, and zero cross-episode memory (`experience_mode: none`).

## 3. Foundation Model Runner & Audit Logging

`SimpleRUA` supports running `gpt-6.3-astra` (`reasoning_effort: xhigh`) either via the Codex CLI MCP broker (`codex_broker_client.py`, enabled by `RUI_CODEX_BROKER_URL`) or via an OpenAI-compatible `/chat/completions` endpoint (`pure_api_runner.py`, configured via `OPENAI_BASE_URL` and `OPENAI_API_KEY`). No credentials are stored in repository files or per-episode logs. Every episode automatically writes redacted `api-raw-qa.jsonl` (`schema: "raw_api_qa.v1"`), `messages.json`, exact system and task prompts, write-ahead `commands.jsonl`, 25 Hz `actions.jsonl`, and `xpolicylab_episode_summary.json` under `results/simplerua/`. Redacted evaluation logs and required public artifacts will be released within 3 days of official leaderboard listing.
