# TwinRUA

**Contributor** · TwinRUA Team | **Original code** · [Adapter](./) and [embedded runtime](runtime/)

TwinRUA is an eval-only RoboDojo Agent Track v1 submission for bimanual manipulation. A DeepSeek Operator uses three RGB views, robot state and a Digital Twin maintained from calibrated images. The policy server converts motion requests into collision-checked ARX-X5 joint commands. [runtime/](runtime/) contains the complete `twin-rua 0.2.0` evaluation runtime based on the frozen `25d8b5e` baseline. The [development log](docs/development_log.md) describes the submission changes and evaluation status.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). For official results, see the [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Run all commands on this page from the **XPolicyLab root**. Place the checkout next to the benchmark's `<workspace>/env_cfg/` tree. Use Linux, Python 3.11 or 3.12 and a C99 compiler available as `cc`. The installer sets up XPolicyLab and the embedded runtime together in the active policy environment. No separate source checkout is needed.

```bash
conda create -y -n twinrua-policy python=3.12
conda activate twinrua-policy
bash policy/TwinRUA/install.sh
```

For simulation, prepare the RoboDojo evaluator environment, verify the [sandbox and ARX-X5 assets](INSTALLATION.md), start [local SAM3](INSTALLATION.md#local-sam3) and configure [API access](INSTALLATION.md#api-access). Official evaluation uses SAM3. Running with `sam3_url: null` and no `TWIN_RUA_SAM_URL` is degraded and unvalidated.

## Data Processing

TwinRUA uses live observations. There is no demonstration dataset, offline conversion or `process_data.sh`. The WebSocket server decodes camera colors to RGB before calling the policy.

## Training

This submission performs no training or fine-tuning. There is no `train.sh` or trained action checkpoint to release. See the [release commitment](docs/COMMITMENT.md).

## Evaluation

Use `RoboDojo`, `arx_x5`, `joint` and `eval_batch: false`. Each server handles one environment. The action carries six joint targets and one normalized gripper command per arm. The `api` checkpoint label selects external model use.

```bash
bash policy/TwinRUA/eval.sh \
  <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env_conda_env>
```

For the CPU debug loop, activate the policy Conda environment first. Both processes can use its absolute prefix. Debug echoes the observed joints and exercises the WebSocket path without calling the planner.

```bash
for encoded in 0 1; do
  EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED="$encoded" \
    bash policy/TwinRUA/eval.sh RoboDojo debug api arx_x5 joint 0 0 0 "$CONDA_PREFIX" "$CONDA_PREFIX"
done
```

For simulation, run the following after setup. Set `TASK_NAME` to the evaluator task and supply a private key file or one of the supported key variables. The example uses policy GPU 0 and evaluator GPU 1. The policy environment can be a Conda name or absolute prefix. Use the evaluator's Conda name for simulation.

```bash
export TWIN_RUA_API_KEY_FILE=/path/to/private/key-file
export TWIN_RUA_SAM_URL=http://127.0.0.1:18762
EVAL_ENV_TYPE=sim bash policy/TwinRUA/eval.sh \
  RoboDojo "${TASK_NAME:?Set TASK_NAME to the evaluation task}" api arx_x5 joint 0 0 1 twinrua-policy RoboDojo
```

## Model Assets

From the checkout root, verify the 13 ARX-X5 geometry files and download the gated SAM3 weights after access approval.

```bash
bash policy/TwinRUA/download_checkpoint.sh
python policy/TwinRUA/tools/download_assets.py --sam3
```

The downloader selects `facebook/sam3` revision `3c879f39826c281e95690f02c7821c4de09afae7` and writes `policy/TwinRUA/checkpoints/sam3/sam3.pt`. Keep generated `policy/TwinRUA/calibration/` and weights out of Git.

## Configuration

[deploy.yml](deploy.yml) supplies the following adapter defaults.

| Key | Default | Effect |
| --- | --- | --- |
| `poll_timeout_s` | `20.0` | Seconds before a pending action poll returns a wait sentinel |
| `trial_end_grace_s` | `15.0` | Planner flush window after the environment signals trial end |
| `episode_timeout_s` | `10800` | Planner wall-clock limit in seconds |
| `agent_backend` | `codex` | Operator tool loop |
| `llm_model` | `deepseek-flash` | Model name, overridden by `TWIN_RUA_MODEL` |
| `provider_profile` | `deepseek.chat_completions` | Protocol, overridden by `TWIN_RUA_PROVIDER_PROFILE` |
| `provider_url` | `https://api.deepseek.com` | API base, overridden by `TWIN_RUA_PROVIDER_URL` |
| `reasoning_effort` | `max` | Operator effort, mapped to `high` with thinking enabled |
| `perception_mode` | `twin` | RGB Digital Twin |
| `sam3_url` | `null` | Uses `TWIN_RUA_SAM_URL` when unset. Without either endpoint the launcher passes `--no-sam3` |
| `save_exchanges` | `false` | Save Operator API exchanges for audit when enabled |
| `output_root` | `runs/TwinRUA` | Relative paths resolve from the XPolicyLab root |
| `prune_episode_scratch` | `true` | On close, remove `home/`, `maintainer-home/`, `work/`, `env/images/`, `env/artifacts/` and `agent/<session>/{codex_responses,exchanges,images,artifacts,tool-receipts,scratch}` for each session. Keep `agent.log` and compact session records. |

## Notes

- The policy server resolves `TWIN_RUA_API_KEY` → `DEEPSEEK_API_KEY` → `TWIN_RUA_API_KEY_FILE`. It ignores `OPENAI_API_KEY`.
- A wait reply triggers another poll without a control step. An empty action list closes the action stream and triggers a validated joint hold until the environment ends the episode. A live `finish` request after motion normally triggers review.
- The [submission disclosure](docs/submission_compliance.md) covers prompt checks, sandbox permissions, model requests, tool inventories and gripper telemetry limits.
