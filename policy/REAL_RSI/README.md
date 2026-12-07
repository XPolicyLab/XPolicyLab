# REAL_RSI

**Contributor:** PKU DAGroup | **Paper:** PyRUA-REAL | **arXiv:** [2611.06768](https://arxiv.org/abs/2611.06768) | **Original code:** https://github.com/DAGroup-PKU/PyRUA-Lean/tree/REAL

Evaluation-only controllers for 42 RoboDojo base tasks and 12 official `_random`
variants. 

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Repository layout

`routes.json` maps the 54 evaluation task names to their controllers.
[`pyrua_programs/`](pyrua_programs/) contains the frozen programs, task-specific
perception and motion helpers, calibration data and appearance assets.

The [agent prompts and tmux configuration](agents/), [experience library](experience-library/),
[experiment and result templates](templates/) and [messaging tool](tools/)
come from the [PyRUA-Lean REAL workflow](https://github.com/DAGroup-PKU/PyRUA-Lean/tree/1355e91c0a3f696bf7743f999e38abf144324c33).
The messaging tool resolves `agents/tmux.yaml` and the operator-provided
`runtime/ACTIVE_TASK.yaml` relative to this policy directory. The prompts
also refer to task and hardware records supplied by the operator for each session.

## Installation

Use this checkout inside an installed RoboDojo workspace with the official
`env_cfg/arx_x5.yml` in its parent directory. The reference environment is Linux,
Python 3.11 and an NVIDIA GPU compatible with CUDA 12.8. A separate simulator
environment is required.

```bash
conda create -n real-rsi python=3.11 -y
conda activate real-rsi
cd XPolicyLab/policy/REAL_RSI
bash install.sh
python download_models.py
```

`constraints.txt` pins the tested transitive dependency resolution, including the
XPolicyLab server dependencies. `install.sh` ends with `pip check`.

The downloader installs and verifies two pinned model snapshots (3.63 GB total).
The random number-arrangement task uses SAM2.1 Small (`facebook/sam2.1-hiera-small`,
184 MB) for box-prompted digit masks. PyRUA uses SAM3 (`facebook/sam3`, 3.45 GB)
for text-prompted segmentation. SAM3 requires accepting the licence on its model
page and running `hf auth login` before downloading. Set `REAL_RSI_MODEL_DIR` to choose
another model directory; the default is `model_assets/`. `HF_ENDPOINT` supports a
compatible mirror. These weights run locally. Install the simulator separately using
RoboDojo's instructions.

## Data Processing

Not applicable. 

## Training

Eval-only. Full frozen inference source is included; there is no REAL_RSI training
pipeline or planned training release. Public pretrained model versions are specified
in `models.lock.json`. There is no `train.sh`.

## Evaluation

### Astra runtime configuration

For an interactive run, enter the following in **Bash** on the host that starts
the policy. Paste the key at the hidden prompt, then launch the evaluation from
that shell. The client appends `/responses` to the base URL.

```bash
export ASTRA_BASE_URL='http://api.hexafuture.cn/openai/v1'
export ASTRA_MODEL='gpt-6-astra'
read -r -s -p 'Astra API key: ' ASTRA_API_KEY
printf '\n'
export ASTRA_API_KEY
```

PyRUA reads these variables on the policy server. The laptop tasks call Astra
on the simulator client. For split-host evaluation, configure the corresponding
remote processes. For a queued run, set the variables inside the remote job
script before it launches the evaluator. For example, if your job supplies the
key in a private file readable only by your account, use the two exports above
and load the key with:

```bash
ASTRA_API_KEY=$(cat "$HOME/.config/real-rsi/astra.key") || exit 1
export ASTRA_API_KEY
```

### Evaluation output

The evaluator creates `eval_result/` in the benchmark workspace and writes
per-run scores to `_result.json`. A fresh run needs the policy programs,
calibration files and model weights. Existing result folders can be archived
outside the policy package. To write PyRUA's per-episode images and diagnostics
outside the source tree, set a writable output path before launching the job:

```bash
export PYRUALEAN_RESULT_DIR="$HOME/robodojo-runs/pyrua"
```

Use `env_cfg_type=arx_x5` and `ckpt_name=.` for every task. The `action_type=joint` for every task.

The standard interface is:

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env_or_python> <eval_env_conda_env>

# Example after installing the named environments above
bash eval.sh RoboDojo stack_blocks . arx_x5 joint 0 0 0 real-rsi RoboDojo
```


## Configuration

- `camera_calib`: `camera_calib.json` contains camera intrinsics, the fixed head
  transform and wrist mounts. Wrist transforms use observed end-effector poses.
  Calibration supports the official `arx_x5` camera configuration.
- `policy_python`: optional controller interpreter; falls back to
  `REAL_RSI_POLICY_PYTHON`, then the server interpreter.
- `reset_timeout_s: 240`, `act_timeout_s: 120`: controller request deadlines.
- `hold_chunk: 50`: hold actions after normal policy termination.
- `strict_errors: true`: surface controller failures to the evaluator. Setting it
  false enables the original hold-on-error behavior for diagnosis.
