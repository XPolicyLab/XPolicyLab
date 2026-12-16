# Simple-X1.0-Preview

**Contributor:** SimpleAI | **Paper:** TBD | **arXiv:** TBD | **Original code:** [runtime/](./runtime/)

Simple-X1.0-Preview is a VLA policy for RoboDojo simulation, supporting `arx_x5`, Cartesian `ee` actions and batched inference.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Activate a dedicated Python 3.11 or 3.12 environment on Linux x86-64 with a CUDA 12.8-compatible GPU. Run the following commands from this policy directory.

```bash
bash install.sh
```

## Data Processing

The checkpoint provides the processor and end-effector bounds for inference.

## Training

Eval-only (training code release date TBD).

## Model Assets

The download script pins the [Simple-X1.0-Preview checkpoint](https://huggingface.co/SimpleWorldLab/Simple-X1.0-Preview-RoboDojo/tree/37ae6c3ac508d5d29655c48ba3b3c28fafd89036) on Hugging Face. While the repository is private, sign in with an account that has read access.

```bash
bash download_checkpoint.sh
```

The downloader verifies the nine inference files against `checkpoint.sha256` and installs them in `checkpoints/simple-x1.0-preview-robodojo/`. All benchmark seeds share that directory. For an identical mirror, use `bash download_checkpoint.sh ORG/REPO REVISION [DEST]`. For a ModelScope mirror, install `modelscope`, set `CHECKPOINT_SOURCE=modelscope` and supply the mirror's repository and revision explicitly. For offline use or a custom destination, verify the checksums and set `checkpoint_path` in `deploy.yml` to the checkpoint directory.

## Evaluation

Use `arx_x5` with `ee` actions. The adapter supplies `ee` when the environment leaves the action type unset and delegates to the standard evaluation loop.

Each WebSocket server supports one sequential evaluation client. Use a separate server per concurrent client. Use one evaluation ID per batch and reset before changing IDs. Both `reset()` and `on_trial_end()` release the binding and clear observation histories and arm-base calibrations.

Replace the last two arguments with the policy and simulator Conda environment names.

```bash
bash eval.sh RoboDojo <task_name> simple-x1.0-preview-robodojo arx_x5 ee <seed> <policy_gpu_id> <env_gpu_id> <policy_env> <simulator_env>

EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls simple-x1.0-preview-robodojo arx_x5 ee 0 0 1 policy_env simulator_env
```

Set `EVAL_ENV_TYPE=debug` for a synthetic client or add `DEBUG_OBS_ENCODED=1` to exercise image decoding.

## Configuration

| Setting | Default | Purpose |
| --- | ---: | --- |
| `checkpoint_path` | null | Override checkpoint directory resolution |
| `flow_steps` | 10 | Flow integration steps |
| `medoid_candidates` | 8 | Select the candidate with minimum summed pairwise pose distance over the execution horizon |
| `execute_horizon` | 16 | Control steps before replanning |
| `inference_microbatch_size` | 4 | Simultaneous visual contexts on the GPU |
| `policy_seed` | 20261116 | Seeds policy sampling once after warmup |
| `seed` | 0 | Benchmark layout seed |
| `warmup` | true | Exercise opening and full-history inference before serving |
| `ws_ping_interval_s` | 20.0 | WebSocket keepalive interval in seconds |
| `ws_ping_timeout_s` | 60.0 | WebSocket keepalive timeout in seconds |

All tasks use the same checkpoint and inference configuration. We recommend a dedicated GPU with at least 32 GiB of memory.
