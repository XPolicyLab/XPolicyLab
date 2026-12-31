# TwinRUA

**Contributor:** TwinRUA Team | **Paper:** TBD | **arXiv:** TBD | **Original code:** [policy/TwinRUA](./) (embeds [`twin-rua 0.2.0`](runtime/))

TwinRUA is an eval-only RoboDojo Agent Track policy for `arx_x5` with `joint` actions.
The [WebSocket client](deploy.py) passes public observations to the [policy server](model.py),
which hosts the episode service, GPU cuRobo v2 IK and FCL collision checks.
A supervised process runs the Operator and Twin Maintainer.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Run from the XPolicyLab root on Linux with Python 3.11 or 3.12. For in-process IK, install
a CUDA build of PyTorch compatible with RoboDojo’s cuRobo v2 checkout before running `install.sh`.

```bash
conda create -y -n twinrua-policy python=3.12
conda activate twinrua-policy
bash policy/TwinRUA/install.sh
```

For simulation, follow the [evaluator, Landlock, SAM3 and API setup](INSTALLATION.md).
The policy host needs the static X5 assets and either an in-process cuRobo v2 installation
or a local CUDA interpreter selected by `TWIN_RUA_CUROBO_PYTHON`. Missing GPU IK fails startup.

## Data Processing

The server uses decoded head and wrist RGB, both arms’ joint positions, link6 poses and
`*_ee_joint_state` readings. Static pinholes and X5 URDF mounts give camera calibration.
The gripper estimator flags the close deadband up to about 2.4 mm. A thin pinch and an empty
closure can produce the same reading. There is no offline dataset conversion.

## Training

TwinRUA uses an external model API. There is no policy training stage or trained action checkpoint.
The `api` checkpoint label is for the evaluation launcher. See the [release commitment](docs/COMMITMENT.md).

## Evaluation

Use `eval_batch: false`. The policy GPU runs the shared 32-seed and lazy 128-seed IK solvers.
The environment GPU runs Isaac. CUDA is hidden from the supervised planner and debug server.
Only the public instruction and distinct detailed instruction supply task text. The adapter
does not query `task_name`, `seed_manager`, `robot_manager` or `camera_manager` on the evaluator.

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
cover the observation boundary and episode lifecycle. The [development log](docs/development_log.md)
records local verification. The `deepseek.chat_completions` backend maps `reasoning_effort: max` to `"high"`.

| Settings | Defaults and use |
| --- | --- |
| `agent_backend`, `llm_model`, `reasoning_effort` | Codex Operator with `deepseek-flash` and `max` effort |
| `provider_profile`, `provider_url` | `deepseek.chat_completions` at `https://api.deepseek.com` |
| `perception_mode`, `sam3_url` | `twin` with SAM3 supplied by `TWIN_RUA_SAM_URL` or the configured URL |
| `planner_python` | Optional planner interpreter on the policy host. Defaults to the policy Python. `TWIN_RUA_PLANNER_PYTHON` takes precedence. |
| `curobo_python` | Selects a local GPU worker directly. If unset, the server tries in-process IK, then discovers local workers. `TWIN_RUA_CUROBO_PYTHON` takes precedence. |
| `files_broker_url` | Optional DeepSeek Files broker. Direct uploads are the default. |
| `episode_timeout_s`, `stall_limit_s`, `trial_end_grace_s` | 10800 s wall limit, 1500 s without step progress, 20 s for the final receipt |
| `output_root`, `prune_episode_scratch`, `save_exchanges` | `runs/TwinRUA` under XPolicyLab, scratch cleanup enabled, exchange saving disabled |
