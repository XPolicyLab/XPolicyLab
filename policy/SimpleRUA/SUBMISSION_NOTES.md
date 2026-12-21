# SimpleRUA Submission Notes

- **Policy / Method Name**: `SimpleRUA`
- **Contributor**: `HITSZ PHANES Lab`
- **Pinned Runtime**: [`https://github.com/zhanxch/SimpleRUA/tree/45d14e6b6d9e4add8373a3229b3463b68f004f09`](https://github.com/zhanxch/SimpleRUA/tree/45d14e6b6d9e4add8373a3229b3463b68f004f09) (`submit/robodojo-agent-track`, MIT License)
- **Upstream Foundation Model**: `gpt-6.3-astra` with `reasoning_effort: xhigh` via official Codex CLI (`@openai/codex`)

## 1. Eval-Only Architecture

All executable Python modules, shell entry points, and `deploy.yml` defaults in `policy/SimpleRUA/` match `deploy/robodojo_xpolicylab/` at commit `45d14e6b6d9e4add8373a3229b3463b68f004f09`. `download_runtime.sh` installs the exact pinned `ari` (`robot-use-interface`) runtime from that commit.

`SimpleRUA` is an eval-only, zero-training Agent Track submission with no demonstration dataset conversion (`process_data.sh`), training pipeline (`train.sh`), offline task description cache, or downloadable VLA weights. Every RoboDojo task executes under the same frozen system prompt, the evaluator's live official Detail Description (`obs["extra_info"]["detailed_instruction"]`), the 8-tool MCP interface (`observe`, `zoom_inspect`, `measure_geometry`, `check_reach`, `execute_chunk`, `execute_joint_hold`, `pick_and_verify`, `place_and_release`), public `TASK_ENV` methods (`get_obs`, `take_action`, `is_episode_end`), pure-CPU ARX-X5 URDF kinematics and static hardware camera calibration, and zero cross-episode memory (`experience_mode: none`).

## 2. Model Execution & Audit Logging

`SimpleRUA` runs `gpt-6.3-astra` (`reasoning_effort: xhigh`) through the self-contained local Codex CLI runner (`ari/runner/codex_runner.py`), invoking isolated ephemeral `codex exec` processes with all non-MCP built-in tools disabled and authenticated via environment variables (`OPENAI_API_KEY` + optional `OPENAI_BASE_URL`) or `CODEX_HOME`. No credentials are stored in repository files or per-episode logs. Every episode writes redacted `codex-events.jsonl`, `api-raw-qa.jsonl` (`schema: "raw_api_qa.v1"`), `messages.json`, prompts, `commands.jsonl`, `actions.jsonl`, and `xpolicylab_episode_summary.json` under `results/simplerua/`.
