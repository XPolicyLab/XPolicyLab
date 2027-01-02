# SYNWorld-V1-Duo

**Contributor:** [SynapX](https://www.synapxdynamics.ai/en) | **Paper:** TBA | **arXiv:** TBA | **Original code:** TBA

SYNWorld-V1-Duo is a dual-system foundation model developed by SynapX for robotic manipulation.

SYNWorld-V1-Duo combines a vision-language model with a world action model. The vision-language model interprets the task and determines what to do next, while the world action model anticipates how the world will change and uses these predictions to guide robot actions.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

### Requirements

- Linux x86-64
- NVIDIA GPU with a CUDA 13-compatible driver for the WAM, plus a separate GPU for a local VLM
- C++20 compiler compatible with NVCC
- [uv](https://docs.astral.sh/uv/)
- A RoboDojo workspace with `env_cfg/` alongside `XPolicyLab/`

### Policy Environment

To run both models on the same machine, install both environments in one step.

```bash
cd XPolicyLab/policy/SYNWorld_V1_Duo
bash install.sh --with-vlm
```

The policy uses Python 3.14 and PyTorch 2.14.1 in `.venv`. [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) define the policy dependencies. Custom CUDA kernels compile on the first GPU run.

### VLM Server Environment

`--with-vlm` installs [SGLang with Qwen4 support](https://github.com/sgl-project/sglang/commit/b69214f35e86050e9e7663fefb0836c2b630b323) in a separate Python 3.12 environment at `.venv-vlm`. The source build uses Git and the Rust toolchain, including Cargo.

If you already have a running VLM server, install only the policy from `XPolicyLab/policy/SYNWorld_V1_Duo`.

```bash
bash install.sh
```

## Data Processing

This adapter supports joint-space control of the dual-arm ARX X5 in RoboDojo. It processes observations online and requires no offline dataset conversion.

At each control step, the adapter receives the following inputs.

- RGB images from the head and both wrist cameras.
- Joint positions, gripper states and end-effector poses of both arms.
- A natural language task instruction.

In simulation, the first observation must also include the task description and scoring criteria in `extra_info.detailed_instruction`. The debug client supplies only the short instruction.

Every 12 control steps, the vision-language model (VLM) selects the next subtask from the task description, recent observations and remembered frames. The world action model (WAM) uses this instruction to predict 32 joint and gripper targets. The robot executes the first 12 before replanning.

| Parameter | Value |
|---|---|
| Control frequency | 25 Hz |
| Action space | Joint positions and gripper states |
| Action dimension | 14 |
| Prediction horizon | 32 steps |
| Steps executed per plan | 12 (0.48 s) |

## Training

This release provides inference and evaluation support only. We plan to open-source the training code and data processing pipeline as soon as possible.

## Model Assets

SYNWorld-V1-Duo supports loading checkpoints from either a local directory or a Hugging Face model ID.

| Model | Hugging Face |
|---|---|
| SYNWorld-V1-Duo | TBA |

### Download

Once the checkpoint is available, replace `TBA` with the published Hugging Face model ID.

```bash
HF_REPO_ID="TBA"
CKPT="$HOME/models/SYNWorld-V1-Duo"

.venv/bin/hf download "$HF_REPO_ID" --local-dir "$CKPT"
```

### Checkpoint Layout

```text
SYNWorld-V1-Duo/
├── config.json
├── processor_config.json
├── vlm/
├── wam/
├── vae/
├── text_encoder/
├── tokenizer/
└── stats/
```

The `vlm/` directory contains the Qwen4 weights, tokenizer and multimodal processor. The remaining files contain the WAM, video and text encoders, tokenizer, normalization statistics and inference settings.

Use a trusted checkpoint. SGLang runs the tokenizer and processor code in `vlm/` with `--trust-remote-code`.

## Evaluation

Run the following commands from `XPolicyLab/policy/SYNWorld_V1_Duo`.

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> \
    <env_cfg_type> <action_type> <seed> \
    <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
```

Use `uv` as the policy environment to select the `.venv` created by `install.sh`.

### Start the VLM Server

For automatic startup, set `VLM_GPU_ID` in the shell that launches the policy. Choose a single GPU that can hold the VLM and its cache. The examples below use GPU 0 for the VLM and GPU 1 for the WAM.

```bash
export VLM_GPU_ID=0
```

The policy server starts SGLang on a free loopback port, waits for it to become ready and stops it when the policy server exits. Both models use the same Duo checkpoint. This also works with [setup_eval_policy_server.sh](setup_eval_policy_server.sh) on a separate policy machine.

`eval.sh` allows 40 minutes for both models to start, including checkpoint downloads. For a slow connection, [download the checkpoint](#download) before evaluation.

To reuse an existing service, leave `VLM_GPU_ID` unset and configure [the VLM endpoint](#vlm-server-configuration). This works for both debug and simulation runs.

### Debug Evaluation

Debug mode runs both models without launching the simulator.

```bash
CKPT="$HOME/models/SYNWorld-V1-Duo"

EVAL_ENV_TYPE=debug bash eval.sh \
    RoboDojo stack_bowls "$CKPT" \
    arx_x5 joint 0 1 1 uv "$PWD/.venv"
```

### RoboDojo Evaluation

Set `EVAL_ENV` to the name or path of your RoboDojo simulation environment.

```bash
EVAL_ENV="robodojo"
CKPT="$HOME/models/SYNWorld-V1-Duo"

EVAL_ENV_TYPE=sim bash eval.sh \
    RoboDojo stack_bowls "$CKPT" \
    arx_x5 joint 0 1 1 uv "$EVAL_ENV"
```

You can also load the model directly from Hugging Face by passing the model ID as `ckpt_name`.

```bash
EVAL_ENV_TYPE=sim bash eval.sh \
    RoboDojo stack_bowls "$HF_REPO_ID" \
    arx_x5 joint 0 1 1 uv "$EVAL_ENV"
```

For split-machine deployment, follow the [Deployment Flow](../../README.md#-deployment-flow). Set `EVAL_ENV_TYPE=debug` on both machines for a debug run.

## Configuration

### Policy Configuration

The following options are available in [deploy.yml](deploy.yml).

| Option | Default | Description |
|---|---|---|
| `eval_batch` | `false` | Enable evaluation across multiple environments. |
| `checkpoint_path` | `null` | Explicit local checkpoint directory. |
| `hf_repo_id` | `null` | Default Hugging Face model ID. |
| `hf_revision` | `null` | Hugging Face revision to load. |

An explicit `checkpoint_path` takes precedence over `ckpt_name`. When neither is specified, the adapter uses `hf_repo_id`.

### VLM Server Configuration

| Option | Default | Description |
|---|---|---|
| `vlm_endpoint` | `http://127.0.0.1:30000/v1/chat/completions` | Chat completions URL. |
| `vlm_model` | `SYNWorld-V1-Duo-VLM` | Model name served by SGLang. |
| `vlm_timeout_s` | `120` | HTTP timeout in seconds. |

Automatic startup overrides `vlm_endpoint` for that run. To keep SGLang running across evaluations, start it manually in another terminal from the adapter directory.

```bash
source .venv-vlm/bin/activate
CUDA_VISIBLE_DEVICES=0 bash serve_vlm.sh "$HOME/models/SYNWorld-V1-Duo"
```

Wait for SGLang to become ready, then run `unset VLM_GPU_ID` in the policy terminal. The default endpoint and model name match [serve_vlm.sh](serve_vlm.sh). For a remote service, set the full chat completions URL and served model name in `deploy.yml`. Set `VLM_API_KEY` in the policy environment if the service requires a bearer token.

The launcher accepts the Duo root directory or a Hugging Face ID, followed by optional SGLang arguments. With a Hub ID, the standalone launcher downloads only `vlm/` and the policy skips that directory. Set `HF_REVISION` in both terminals to pin the same revision. The policy's `hf_revision` setting takes precedence over `HF_REVISION`.

## Notes

- Batched evaluation keeps a separate history for each environment and runs inference sequentially. Allow enough time for all VLM and WAM calls within one WebSocket request.
- For reproducible results, use the same model revision, software environment, GPU architecture and evaluation seeds.
- `bash install.sh --extra cpu-fallback` enables CPU checks for the WAM. The VLM still requires a running SGLang server.
