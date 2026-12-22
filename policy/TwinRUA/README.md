# TwinRUA

**Contributor** · TwinRUA Team | **Original code** · [Adapter](./) and embedded [`twin-rua 0.2.0`](runtime/)

TwinRUA is an eval-only RoboDojo Agent Track policy for `arx_x5` with `joint` actions. In simulation,
[deploy.py](deploy.py) starts the native robot service inside RoboDojo's evaluation client. The
[adapter](submission.py) uses GPU cuRobo v2 IK, calibrated RGB, measured arm and gripper state,
and FCL collision checks. A supervised planner runs the Operator and Twin Maintainer in a separate process.

The [XPolicyLab README](../../README.md) covers launcher arguments, checkpoint naming and
`EVAL_ENV_TYPE`. See the [development log](docs/development_log.md) for the engineering history
and the [RoboDojo leaderboard](https://robodojo-benchmark.com/LeaderBoard) for official results.

## Installation

Run from the XPolicyLab root on Linux. Use a policy Python with the same minor version as the
evaluator to share FCL. Python 3.11 and 3.12 are supported.

```bash
conda create -y -n twinrua-policy python=3.12
conda activate twinrua-policy
bash policy/TwinRUA/install.sh
```

For simulation, follow the [evaluator, Landlock, SAM3 and API setup](INSTALLATION.md).
The policy interpreter needs to be accessible from the evaluator host.

## Data Processing

The agent uses live observations. Native `capture_geometry` obtains head and wrist RGB with camera
intrinsics and extrinsics, with depth disabled. There is no offline dataset conversion.

## Training

TwinRUA uses an external model API. There is no policy training stage or trained action checkpoint.
The `api` checkpoint label is for the evaluation launcher. See the [release commitment](docs/COMMITMENT.md).

## Evaluation

Use `eval_batch: false`. The simulator GPU runs Isaac and cuRobo. The WebSocket policy server handles
resets in simulation. Both the server and the planner run with `CUDA_VISIBLE_DEVICES=""`.

```bash
bash policy/TwinRUA/eval.sh \
  <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
```

For simulation with a running SAM3 service and an evaluator Conda environment named `RoboDojo`, run

```bash
export TWIN_RUA_API_KEY_FILE=/path/to/private/key-file
export TWIN_RUA_SAM_URL=http://127.0.0.1:18762
EVAL_ENV_TYPE=sim bash policy/TwinRUA/eval.sh \
  RoboDojo "${TASK_NAME:?Set TASK_NAME to the evaluation task}" api arx_x5 joint 0 0 1 twinrua-policy RoboDojo
```

For a CPU wiring check, activate the policy environment and run both WebSocket observation modes.
The server validates decoded RGB and echoes the current joints. This needs no planner, API key or simulator.

```bash
for encoded in 0 1; do
  EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED="$encoded" \
    bash policy/TwinRUA/eval.sh RoboDojo debug api arx_x5 joint 0 0 0 "$CONDA_PREFIX" "$CONDA_PREFIX"
done
```

## Configuration

[deploy.yml](deploy.yml) supplies the runtime settings. [Submission details](docs/submission_compliance.md)
cover the observation boundary and episode lifecycle.

| Settings | Defaults and use |
| --- | --- |
| `agent_backend`, `llm_model`, `reasoning_effort` | Codex Operator with `deepseek-flash` and `max` effort |
| `provider_profile`, `provider_url` | `deepseek.chat_completions` at `https://api.deepseek.com` |
| `perception_mode`, `sam3_url` | `twin` with SAM3 supplied by `TWIN_RUA_SAM_URL` or the configured URL |
| `planner_python` | Optional interpreter for direct client launches. `eval.sh` exports the policy Python unless overridden. |
| `files_broker_url` | Optional DeepSeek Files broker. Direct uploads are the default. |
| `episode_timeout_s`, `stall_limit_s`, `trial_end_grace_s` | 10800 s wall limit, 1500 s without step progress, 20 s for the final receipt |
| `output_root`, `prune_episode_scratch`, `save_exchanges` | `runs/TwinRUA` under XPolicyLab, scratch cleanup enabled, exchange saving disabled |
