# SYNWorld-V1

**Contributor:** [SynapX](https://www.synapxdynamics.ai/en) | **Paper:** TBA | **arXiv:** TBA | **Original code:** TBA

SYNWorld-V1 is a foundation world action model developed by SynapX for robotic manipulation.

Given language instructions and recent observations, SYNWorld-V1 anticipates how the world will change and uses these predictions to guide robot actions.

This adapter supports joint-space control of the dual-arm ARX X5 robot in RoboDojo.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

### Requirements

- Linux x86-64
- NVIDIA GPU with a CUDA 13-compatible driver
- C++20 compiler compatible with NVCC
- [uv](https://docs.astral.sh/uv/)

### Setup

```bash
cd XPolicyLab/policy/SYNWorld_V1
bash install.sh
```

The installation script creates an isolated `.venv` using Python 3.14 and PyTorch 2.14.1. All dependencies are managed through [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock).

Custom CUDA kernels are compiled automatically on the first inference run.

## Data Processing

All observations are processed online during evaluation. No offline dataset conversion is required.

SYNWorld-V1 takes three types of input.

- RGB images from the head and both wrist cameras.
- Joint positions and gripper states of both arms.
- A natural language task instruction.

The adapter maintains an observation history throughout each episode and predicts future joint and gripper targets.

| Parameter | Value |
|---|---|
| Control frequency | 25 Hz |
| Action space | Joint positions and gripper states |
| Action dimension | 14 |
| Prediction horizon | 32 steps |
| Execution horizon | 24 steps |

## Training

This release provides inference and evaluation support only. We plan to open-source the training code and data processing pipeline as soon as possible.

## Model Assets

SYNWorld-V1 supports loading checkpoints from either a local directory or a Hugging Face model ID.

| Model | Hugging Face |
|---|---|
| SYNWorld-V1 | TBA |

### Download

Once the checkpoint is available, replace `TBA` with the published Hugging Face model ID.

```bash
HF_REPO_ID="TBA"
CKPT="$HOME/models/SYNWorld-V1"

.venv/bin/hf download "$HF_REPO_ID" --local-dir "$CKPT"
```

### Checkpoint Layout

```text
SYNWorld-V1/
├── config.json
├── processor_config.json
├── wam/
├── vae/
├── text_encoder/
├── tokenizer/
└── stats/
```

The checkpoint contains all model weights, tokenizer assets, normalization statistics, and inference configurations required for evaluation.

## Evaluation

Run the following commands from `XPolicyLab/policy/SYNWorld_V1`.

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> \
    <env_cfg_type> <action_type> <seed> \
    <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
```

Use `uv` as the policy environment to select the `.venv` created by `install.sh`.

### Debug Evaluation

Verify the inference pipeline without launching the simulator.

```bash
CKPT="$HOME/models/SYNWorld-V1"

EVAL_ENV_TYPE=debug bash eval.sh \
    RoboDojo stack_bowls "$CKPT" \
    arx_x5 joint 0 0 0 uv "$PWD/.venv"
```

### RoboDojo Evaluation

Set `EVAL_ENV` to the name or path of your RoboDojo simulation environment.

```bash
EVAL_ENV="robodojo"
CKPT="$HOME/models/SYNWorld-V1"

EVAL_ENV_TYPE=sim bash eval.sh \
    RoboDojo stack_bowls "$CKPT" \
    arx_x5 joint 0 0 0 uv "$EVAL_ENV"
```

You can also load the model directly from Hugging Face by passing the model ID as `ckpt_name`.

```bash
EVAL_ENV_TYPE=sim bash eval.sh \
    RoboDojo stack_bowls "$HF_REPO_ID" \
    arx_x5 joint 0 0 0 uv "$EVAL_ENV"
```

For split-machine deployment, follow the [Deployment Flow](../../README.md#-deployment-flow).

## Configuration

The following options are available in [deploy.yml](deploy.yml).

| Option | Default | Description |
|---|---|---|
| `eval_batch` | `false` | Enable evaluation across multiple environments. |
| `checkpoint_path` | `null` | Explicit local checkpoint directory. |
| `hf_repo_id` | `null` | Default Hugging Face model ID. |
| `hf_revision` | `null` | Hugging Face revision to load. |

An explicit `checkpoint_path` takes precedence over `ckpt_name`. When neither is specified, the adapter uses `hf_repo_id`.

## Notes

- Single-environment inference used approximately 43.1 GiB of peak PyTorch GPU memory on SM120. Allow additional memory for CUDA and library workspaces.
- Batched evaluation maintains independent observation histories and performs inference sequentially for each active environment.
- For reproducible results, use the same model revision, software environment, GPU architecture, and evaluation seeds.
- An optional CPU fallback is available for functional checks through `bash install.sh --extra cpu-fallback`.
