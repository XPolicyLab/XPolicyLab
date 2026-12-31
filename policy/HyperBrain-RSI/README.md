# HyperBrain-RSI

**Original code:** [maoningge/HyperBrain-RSI](https://github.com/maoningge/HyperBrain-RSI) | **Project Page (HyperBrain-RSI-Preview):** [English](https://maoningge.github.io/hyperbrain-rsi-preview/) · [中文](https://maoningge.github.io/hyperbrain-rsi-preview/index-zh.html) | **Leaderboard:** [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard)

HyperBrain-RSI is an LLM agent for RoboDojo simulation: for each episode a model (GPT-6.2 Astra at reasoning effort xhigh, over an OpenAI chat endpoint) writes Python that drives the two arms through `robo` primitives (SAM3 perception, IK and cuRobo motion planning, grippers), guided by the official `obs["extra_info"]["detailed_instruction"]`, `notes/handbook.md`, and the task tools in `tools/`. The adapter supports `RoboDojo` / `arx_x5` / `joint`.

<p align="center">
  <img src="assets/architecture.svg" alt="HyperBrain-RSI Architecture" width="100%"/>
</p>

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md).

## Installation

Needs Linux x86_64, an NVIDIA GPU with RT cores and a driver Isaac Sim accepts (580 or newer), conda, git, git-lfs and [uv](https://docs.astral.sh/uv/).

```bash
# 1. RoboDojo: conda env `RoboDojo`, Isaac Sim, the XPolicyLab and third_party/curobo submodules, assets
git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git
cd RoboDojo
bash scripts/install.sh -i      # full install; resume with --from <step>
bash scripts/init_assets.sh
python3 utils/update_embodiment_config_path.py   # Assets/Robots/*/curobo.yml (the simulator's cuRobo configs) from their templates
bash scripts/robodojo.sh doctor

# 2. This policy, as XPolicyLab/policy/HyperBrain-RSI
git clone https://github.com/maoningge/HyperBrain-RSI.git XPolicyLab/policy/HyperBrain-RSI
cd XPolicyLab/policy/HyperBrain-RSI
bash install.sh             # uv environment at RoboDojo/envs/HyperBrain-RSI; or bash install.sh <env_dir> outside this directory
bash download_assets.sh     # SAM3 weights into checkpoints/sam3 from ModelScope; `bash download_assets.sh huggingface` for HF
cd ../../..                 # back to the RoboDojo root, where the commands below run
```

`install.sh` takes cuRobo from RoboDojo's `third_party/curobo` when that clone has the pinned commit, else from GitHub. uv downloads its Python from GitHub; set `UV_PYTHON_INSTALL_MIRROR` where that is slow.

## Data Processing

Not applicable: eval-only. There is no `process_data.sh`.

## Training (RSI Outer Loop)

HyperBrain-RSI does not train neural weights (`train.sh` is not used); instead, `outer/` implements the API-driven recursive self-improvement (RSI) loop that iteratively refines `notes/tasks/<task>.md` and `tools/<task>/` from training-seed (seed 0) digests and accepts changes only when they improve mean official score on paired validation layouts (seed 1).

```bash
cd XPolicyLab/policy/HyperBrain-RSI

# Model API settings for the RSI optimizer (falls back to HPP_API_* if HPP_OPT_* are unset)
export HPP_OPT_KEY_FILE=/path/to/key
# export HPP_OPT_API=openai                # openai | anthropic
# export HPP_OPT_BASE_URL=<api_base_url>   # optional endpoint override
# export HPP_OPT_MODEL=<model_id>          # optional model override
# export HPP_OPT_PROXY=http://127.0.0.1:1080

# Run the full automatic loop (start -> train -> digest -> API propose -> guard -> paired val -> decide/merge)
python3 -m outer.loop run --task stack_bowls --launch --auto-merge

# Or advance manually one phase at a time, and inspect current state / ledger
python3 -m outer.loop step --task stack_bowls --launch
python3 -m outer.loop status --task stack_bowls
```

See `outer/loop.py` and `outer/drivers/api.py` for full options (`--set`, `--state`, `dry-run`, `HPP_SSH_HOST`, `HPP_OVERLAYS`, `HPP_OUTER_STATE`).

## Evaluation

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env_conda_env>
```

`ckpt_name` is only a label; `<policy_env>` is the environment `install.sh` built. Supported: `RoboDojo` / `arx_x5` / `joint`, one environment per policy server (`eval_batch: false`).

```bash
# Wiring check, no simulator and no model API: set `executor: test` in XPolicyLab/policy/HyperBrain-RSI/deploy.yml,
# run both, then set it back to `api`
EVAL_ENV_TYPE=debug bash XPolicyLab/policy/HyperBrain-RSI/eval.sh RoboDojo stack_bowls api arx_x5 joint 0 0 0 \
  $PWD/envs/HyperBrain-RSI RoboDojo
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash XPolicyLab/policy/HyperBrain-RSI/eval.sh RoboDojo stack_bowls api arx_x5 joint 0 0 0 \
  $PWD/envs/HyperBrain-RSI RoboDojo

# The model API key, read by the policy server
export HPP_API_KEY_FILE=/path/to/key          # a file holding the API key of executor_base_url's platform
# export HPP_API_PROXY=http://127.0.0.1:1080  # only where the model API needs a proxy

# One simulated episode
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/HyperBrain-RSI --task stack_bowls --ckpt api \
  --policy-env $PWD/envs/HyperBrain-RSI --action-type joint --seed 0 --eval-num 1

# A whole seed over GPUs 0 and 1, then the summary table
bash scripts/robodojo.sh benchmark --policy-dir XPolicyLab/policy/HyperBrain-RSI --ckpt api \
  --policy-env $PWD/envs/HyperBrain-RSI --action-type joint --seed 2 --eval-num native --gpu-ids 0,1
bash scripts/robodojo.sh summarize
```

The debug runs pass when they reach `[MAIN] eval finished` without a traceback. Each policy server holds SAM3 (~2.85 GB of GPU memory) and the cuRobo planner; the model API is called from the policy server's host. The policy uses the standard observation (RGB of the three cameras, arm and gripper states, end-effector poses, instruction); depth and camera matrices are not needed.

## Configuration

Standard keys as in `policy/demo_policy/deploy.yml`. Policy keys:

| Key | Default | Meaning |
| --- | --- | --- |
| `executor` | `api` | `api`: the LLM executor (`robo/agent.py`); `test`: scripted robo calls (`robo/testdrive.py`) |
| `executor_api` | `openai` | Protocol of the model API: `openai` (chat completions, `<base>/chat/completions`) or `anthropic` (Messages API, `<base>/v1/messages`) |
| `executor_model` | `openai/gpt-6.2-astra:openai` | Model name at the endpoint |
| `executor_base_url` | `https://zenmux.ai/api/v1` | Base of `<base>/chat/completions` |
| `key_file` | `null` | File holding the API key |
| `executor_proxy` | `null` | HTTP(S) proxy for the model API only |
| `executor_reasoning_effort` | `xhigh` | `reasoning_effort` (`output_config.effort` with `executor_api: anthropic`) |
| `max_turns`, `max_wall_s`, `max_cost_usd`, `max_text_replies` | 100, 3600, 10.0, 20 | Per-episode budgets of the executor; past one it stops and the arms hold to the step limit |
| `tool_timeout_s` | 900 | Wall clock of one `run_python` call |
| `executor_cache` | `true` | Prompt caching of the system prompt and the conversation (its images included) |
| `settle_steps`, `curobo` | 2, `true` | Hold steps after a move; cuRobo around obstacles |
| `sam3_weights`, `sam3_preload` | `null`, `true` | `null` = `checkpoints/sam3`; load at server start |
| `runs_dir` | `null` | Episode logs; `null` = `XPolicyLab/runs/HyperBrain-RSI/` (must lie outside this directory) |

Environment variables override the file: `HPP_API`, `HPP_MODEL`, `HPP_EFFORT`, `HPP_API_BASE_URL`, `HPP_API_KEY_FILE`, `HPP_API_PROXY`, `HPP_RUNS` (log root) and `HPP_BATCH` (log subdirectory).

Each episode writes its logs to `<runs_dir>/<HPP_BATCH, default adhoc>/<task_name>/<timestamp>/`: `meta.json` (task, instruction, model, steps, end reason, tokens and cost), `events.jsonl` (every robo call with its arguments, result and steps), `obs/` (the images shown to the model), `prompt.md` (the system prompt), `agent/transcript.jsonl` (every API request and reply) and `errors.log`.
