# SimpleRUA Submission Disclosures

- **Policy / Method Name**: `SimpleRUA`
- **Contributor**: `HITSZ PHANES Lab`
- **Pinned Open-Source Runtime**: [`https://github.com/zhanxch/RUI/tree/d13e9635688ab6af7e5d8986cf32bb4c4a14ad11`](https://github.com/zhanxch/RUI/tree/d13e9635688ab6af7e5d8986cf32bb4c4a14ad11) (`submit/robodojo-agent-track`, MIT License)
- **Upstream Closed-Source Foundation Model API**: `gpt-6.3-astra` with `reasoning_effort: xhigh`

## 1. Frozen Implementation & Eval-Only Scope

All executable Python modules, shell entry points, and `deploy.yml` defaults in `policy/SimpleRUA/` match `deploy/robodojo_xpolicylab/` at commit `d13e9635688ab6af7e5d8986cf32bb4c4a14ad11`. `download_runtime.sh` installs the exact pinned `ari` (`robot-use-interface`) runtime from that commit.

`SimpleRUA` is an eval-only, zero-training Agent Track submission: no demonstration dataset conversion (`process_data.sh`), training pipeline (`train.sh`), or downloadable VLA weights exist. Every RoboDojo task executes under the identical generic system prompt, the evaluator's live official Detail Description (`obs["extra_info"]["detailed_instruction"]`, failing closed if absent), identical 8-tool MCP surface (`observe`, `zoom_inspect`, `measure_geometry`, `check_reach`, `execute_chunk`, `execute_joint_hold`, `pick_and_verify`, `place_and_release`), strict GT-free observations, and zero cross-episode memory (`experience_mode: none`).

## 2. Closed-Source Foundation Model API & Consistency

`SimpleRUA` invokes an external closed-source reasoning VLM (`model: gpt-6.3-astra`, `reasoning_effort: xhigh`) over an OpenAI-compatible `/chat/completions` endpoint configured at runtime via `OPENAI_BASE_URL` and `OPENAI_API_KEY` in the environment-client shell. No credentials are stored in repository files or per-episode logs. We request the RoboDojo Agent Track third-party closed-source foundation-model API and eval-only exception, and will coordinate callable API access, endpoint/version metadata disclosures, and evaluation scheduling with the RoboDojo Committee.

## 3. Audit Logging & Post-Listing Artifact Commitment

Every episode automatically writes redacted `api-raw-qa.jsonl` (`schema: "raw_api_qa.v1"`), `messages.json`, exact system and task prompts, write-ahead `commands.jsonl`, 25 Hz `actions.jsonl`, and `xpolicylab_episode_summary.json` under `results/simplerua/`. Prior kinematic continuity guardrail design (`0.35 / 0.55 rad` decoupled thresholds) and reasoning-model validation history are documented transparently for Committee review; redacted evaluation/development logs and required public artifacts will be released within 3 days of official leaderboard listing.
