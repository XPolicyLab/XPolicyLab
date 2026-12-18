# SimpleRUA

**Contributor:** HITSZ PHANES Lab | **Paper:** Coming soon | **arXiv:** N/A | **Original code:** https://github.com/zhanxch/RUI/tree/submit/robodojo-agent-track

SimpleRUA is a zero-training, RGB-only, ground-truth-free (GT-free), task-agnostic dual-arm manipulation agent built by pairing a closed-source reasoning vision-language model (`gpt-6.3-astra`, `reasoning_effort=xhigh`) with an eight-tool verifiable Robot-Use Interface (RUI) over MCP. It executes on the environment-client side through `deploy.eval_one_episode(TASK_ENV, model_client)` while the policy-server `Model` answers XPolicyLab's WebSocket transport and `EVAL_ENV_TYPE=debug` contract. Supported: `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Install XPolicyLab and the SimpleRUA (`robot-use-interface`) package into the policy-server Python environment and the RoboDojo environment-client Python environment (the simulator environment must already provide Isaac Sim and RoboDojo dependencies):

```bash
cd XPolicyLab/policy/SimpleRUA
# Template (when download_runtime.sh is present in the XPolicyLab policy directory):
bash download_runtime.sh /path/to/environment/bin/python

# Or install directly from a local checkout or pinned Git revision:
bash install.sh /opt/venvs/simplerua-policy/bin/python git+https://github.com/zhanxch/RUI.git@submit/robodojo-agent-track
bash install.sh /opt/conda/envs/RoboDojo/bin/python git+https://github.com/zhanxch/RUI.git@submit/robodojo-agent-track
```

Scored simulation requires `OPENAI_API_KEY` and `OPENAI_BASE_URL` exported in the **environment-client shell** (never stored in configuration files). Optional: `RUI_MCP_PYTHON` selects the clean Python interpreter for the local MCP server subprocess (defaults to the client Python).

## Data Processing

Not applicable: SimpleRUA is an eval-only, zero-training agent that consumes no demonstration dataset or offline conversion; `process_data.sh` is omitted.

## Training

Not applicable: SimpleRUA uses zero learned VLA weights or fine-tuning; `train.sh` is omitted under the XPolicyLab eval-only and RoboDojo third-party closed-source foundation-model API exception (`gpt-6.3-astra`, `reasoning_effort=xhigh`). Pass the model tag (`gpt-6.3-astra`) as `<ckpt_name>` during evaluation.

## Evaluation

Standard 10-argument XPolicyLab entry point:

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env_or_python_path> <eval_env_conda_env>

# Offline wiring check (no GPU, simulator, or API key needed):
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls gpt-6.3-astra arx_x5 joint 0 0 0 /opt/venvs/simplerua-policy RoboDojo
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls gpt-6.3-astra arx_x5 joint 0 0 0 /opt/venvs/simplerua-policy RoboDojo

# Native simulator evaluation (with OPENAI_API_KEY and OPENAI_BASE_URL exported in the client shell):
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls gpt-6.3-astra arx_x5 joint 0 0 0 /opt/venvs/simplerua-policy RoboDojo
```

From the RoboDojo root:

```bash
bash scripts/robodojo.sh benchmark \
  --policy-dir XPolicyLab/policy/SimpleRUA \
  --ckpt gpt-6.3-astra --env-cfg arx_x5 --action-type joint --seed 0 \
  --dimension generalization,precision,long-horizon,memory --eval-num native \
  --policy-env /opt/venvs/simplerua-policy --eval-env RoboDojo
```

## Model Assets

No downloadable VLA checkpoint exists. Team-authored runtime code is installed via `download_runtime.sh` / `install.sh` from the pinned MIT-licensed repository; closed-source model inference (`gpt-6.3-astra` with `reasoning_effort=xhigh`) is served through an OpenAI-compatible `/chat/completions` endpoint configured via `OPENAI_BASE_URL` and `OPENAI_API_KEY`.

## Configuration

Extra keys in `deploy.yml` beyond the standard XPolicyLab set:

| Key | Default | Env Override | Meaning |
| --- | --- | --- | --- |
| `obs_transform_pipeline` | `"xspark-v1.0"` | — | Observation pipeline tag |
| `policy_uv_env_path` | `"."` | — | Relative uv/venv lookup directory when `<policy_env>` is `uv` |
| `result_dir` | `"./results/simplerua/"` | `RUI_RESULT_DIR` | Output directory for per-episode audit logs |
| `version` | `"1.3.0"` | — | Runtime package version |
| `protocol_version` | `"robodojo-agent-track-2026-12"` | — | Target RoboDojo Agent Track protocol tag |
| `agent_track_compliant` | `true` | — | Enforces task-agnostic 8-tool runtime mode |
| `experience_mode` | `none` | — | Disables cross-episode memory/retrieval |
| `model` | `gpt-6.3-astra` | `RUI_MODEL` | Upstream closed-source VLM identifier |
| `reasoning_effort` | `xhigh` | `RUI_EFFORT` | Reasoning effort level sent to the API |
| `api_key_env` | `OPENAI_API_KEY` | — | Environment variable name holding the API key |
| `api_base_url_env` | `OPENAI_BASE_URL` | — | Environment variable name holding the API base URL |
| `control_freq_hz` | `25` | — | Dual-arm control frequency (Hz) |
| `robot` | `arx_x5_dual_arm_14dof` | — | Embodiment kinematics profile |
| `guardrails` | `"on"` | — | Hardware URDF joint limits, `> π/2 rad` branch-flip check, and `>4 cm` TCP watchdog |
| `obs_reuse` | `"on"` | — | Reuses static camera calibration across turns |
| `require_plan` | `"off"` | — | No mandatory planning gate tool |
| `max_turns` | `200` | — | Maximum VLM tool-calling turns per episode |
| `max_wall_seconds` | `7200` | — | Hard episode wall-clock timeout (seconds) |
| `require_live_detail_description` | `true` | — | Fails closed if `obs["extra_info"]["detailed_instruction"]` is missing |
| `request_timeout` | `300` | `RUI_REQUEST_TIMEOUT` | Per-request HTTP/SSE read timeout (seconds) |
| `max_retries` | `8` | `RUI_MAX_RETRIES` | Retries for transient HTTP 429/5xx or stream interruptions |
| `max_images_in_context` | `6` | — | Recent images retained after batch pruning |
| `image_prune_trigger` | `18` | — | Image threshold triggering `18->6` hysteresis pruning |
| `raw_api_qa_log` | `api-raw-qa.jsonl` | — | Per-episode redacted raw API request/response log filename |

Optional Codex CLI MCP runner override: set `RUI_CODEX_BROKER_URL` to delegate episodes to a local Codex CLI MCP broker via `codex_broker_client.py` (otherwise uses the built-in OpenAI-compatible HTTP runner `pure_api_runner.py`).

## Notes

- `deploy.py` runs the VLM/MCP agent client-side inside `eval_one_episode(TASK_ENV, model_client)` with an isolated MCP subprocess, interacting with `TASK_ENV` strictly through its three public methods (`get_obs`, `take_action`, `is_episode_end`) — zero `step_limit` reads, zero `TASK_ENV.success`/`end_flag` mutations, and zero internal manager access. `SimpleRUA` is listed in `tests/test_adapter_deploy_loops.py::CUSTOM_LOOPS`.
- Every episode runs under the identical frozen system prompt, the evaluator's live official Detail Description (`obs["extra_info"]["detailed_instruction"]`), and the same 8 MCP tools (`observe`, `zoom_inspect`, `measure_geometry`, `check_reach`, `execute_chunk`, `execute_joint_hold`, `pick_and_verify`, `place_and_release`), writing redacted `api-raw-qa.jsonl` (`raw_api_qa.v1`), `messages.json`, exact prompts, `commands.jsonl`, `actions.jsonl`, and `xpolicylab_episode_summary.json`.
