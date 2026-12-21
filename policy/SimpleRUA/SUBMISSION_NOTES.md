# SimpleRUA Submission Notes

- **Policy / Method Name**: `SimpleRUA`
- **Contributor**: `HITSZ PHANES Lab`
- **Pinned Runtime**: [`https://github.com/zhanxch/SimpleRUA/tree/1e2d8e23ceb468b56c83f15aedd65ffa3fbb27dd`](https://github.com/zhanxch/SimpleRUA/tree/1e2d8e23ceb468b56c83f15aedd65ffa3fbb27dd) (`submit/robodojo-agent-track`, MIT License)
- **Upstream Foundation Model**: `gpt-6.3-astra` with `reasoning_effort: xhigh`

## 1. Eval-Only Architecture

All executable Python modules, shell entry points, and `deploy.yml` defaults in `policy/SimpleRUA/` match `deploy/robodojo_xpolicylab/` at commit `1e2d8e23ceb468b56c83f15aedd65ffa3fbb27dd`. `download_runtime.sh` installs the exact pinned `ari` (`robot-use-interface`) runtime from that commit.

`SimpleRUA` is an eval-only, zero-training Agent Track submission with no demonstration dataset conversion (`process_data.sh`), training pipeline (`train.sh`), offline task description cache, or downloadable VLA weights. Every RoboDojo task executes under the same frozen system prompt, the evaluator's live official Detail Description (`obs["extra_info"]["detailed_instruction"]`), the 8-tool MCP interface (`observe`, `zoom_inspect`, `measure_geometry`, `check_reach`, `execute_chunk`, `execute_joint_hold`, `pick_and_verify`, `place_and_release`), public `TASK_ENV` methods (`get_obs`, `take_action`, `is_episode_end`), pure-CPU ARX-X5 URDF kinematics and static hardware camera calibration, and zero cross-episode memory (`experience_mode: none`).

## 2. Model Execution & Audit Logging

`SimpleRUA` supports running `gpt-6.3-astra` (`reasoning_effort: xhigh`) via either the Codex CLI MCP broker (`codex_broker_client.py`, enabled by `RUI_CODEX_BROKER_URL`) or an OpenAI-compatible `/chat/completions` endpoint (`pure_api_runner.py`, configured via `OPENAI_BASE_URL` and `OPENAI_API_KEY`). No credentials are stored in repository files or per-episode logs. Every episode automatically writes redacted `api-raw-qa.jsonl` (`schema: "raw_api_qa.v1"`), `messages.json`, prompts, `commands.jsonl`, `actions.jsonl`, and `xpolicylab_episode_summary.json` under `results/simplerua/`. Redacted evaluation logs and required artifacts will be released within 3 days of official leaderboard listing.
