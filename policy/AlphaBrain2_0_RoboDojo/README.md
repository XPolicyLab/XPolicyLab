# AlphaBrain2_0_RoboDojo

**Contributor:** AlphaBrain Team | **Paper:** Coming soon | **arXiv:** Coming soon | **Original code:** Self-contained under `policy/AlphaBrain2_0_RoboDojo/src/`

`AlphaBrain 2.0` is an embodied Vision-Language-Action (VLA) foundation model combining a Qwen3-VL-4B vision-language backbone with a 16-block layer-wise conditional flow-matching Diffusion Transformer (DiT) action expert in a unified state-action space. This eval-only adapter supports single-environment and batched joint-space evaluation over WebSocket on `RoboDojo` (`env_cfg_type: arx_x5`, `action_type: joint`).

The evaluation checkpoint is post-trained on the official RoboDojo training set from our in-house pretrained foundation model (initialized from Qwen3-VL-4B-Instruct).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Create a dedicated policy environment (Python 3.12 and a BF16-capable CUDA GPU) and install XPolicyLab in editable mode:

```bash
cd XPolicyLab/policy/AlphaBrain2_0_RoboDojo
bash install.sh alphabrain2
conda activate alphabrain2
```

`flash-attn` is optional: when installed, `attn_implementation: auto` selects `flash_attention_2`; otherwise it falls back cleanly to PyTorch `sdpa`. If downloading checkpoints from ModelScope (`DOWNLOAD_SOURCE=modelscope`), install `pip install modelscope`.

## Data Processing

Not applicable — eval-only adapter (no `process_data.sh`).

## Training

Eval-only release (no `train.sh`). Post-training scripts are planned for future release.

## Evaluation

```bash
cd XPolicyLab/policy/AlphaBrain2_0_RoboDojo
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env_or_uv_path> <eval_env_conda_env>

# Offline debug closed-loop check (no simulator required)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls AlphaBrain2_0_RoboDojo arx_x5 joint 0 0 0 alphabrain2 <eval_env_conda_env>
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo stack_bowls AlphaBrain2_0_RoboDojo arx_x5 joint 0 0 0 alphabrain2 <eval_env_conda_env>

# Single-task RoboDojo simulation evaluation
bash eval.sh RoboDojo stack_bowls AlphaBrain2_0_RoboDojo arx_x5 joint 0 0 0 alphabrain2 <eval_env_conda_env>
```

`EVAL_ENV_TYPE=debug` runs the offline wiring check (no simulator); leave it unset or set `EVAL_ENV_TYPE=sim` for RoboDojo simulation. For split-machine deployment via `setup_eval_policy_server.sh` / `setup_eval_env_client.sh`, follow the [Deployment Flow](../../README.md#-deployment-flow).

To run the full official 3-seed RoboDojo Simulation Track sweep across all 42 base tasks (54 evaluation configurations) from the RoboDojo workspace root:

```bash
cd /path/to/RoboDojo
for seed in 0 1 2; do
  bash scripts/robodojo.sh benchmark \
    --policy-dir XPolicyLab/policy/AlphaBrain2_0_RoboDojo \
    --ckpt AlphaBrain2_0_RoboDojo \
    --policy-env alphabrain2 \
    --action-type joint \
    --eval-num native \
    --seed "${seed}"
done
bash scripts/robodojo.sh summarize
```

## Model Assets

Download or place the self-contained evaluation checkpoint under `XPolicyLab/policy/AlphaBrain2_0_RoboDojo/checkpoints/AlphaBrain2_0_RoboDojo/`:

```bash
cd XPolicyLab/policy/AlphaBrain2_0_RoboDojo
bash scripts/download_ckpt.sh AlphaBrain2_0_RoboDojo
```

By default, `scripts/download_ckpt.sh` downloads from Hugging Face (`AlphaBrain2/AlphaBrain2_0-RoboDojo-preview1209`, revision `main`) and verifies all 12 required files.

Expected checkpoint layout (`checkpoints/AlphaBrain2_0_RoboDojo/` or `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/`):

```text
checkpoints/AlphaBrain2_0_RoboDojo/
├── model.safetensors     # Full bf16 weights (VLM backbone + projector + state encoder + DiT)
├── model_config.json     # Self-contained model architecture and observation config
├── norm_stats.json       # Official RoboDojo ARX-X5 global q01/q99 state & action normalization bounds
└── vlm_config/           # Qwen3-VL tokenizer, processor, and architecture config JSONs
```

No separate base VLM weights download is required at evaluation time.

## Expected Results

Local 3-seed RoboDojo Simulation Track (`bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`, `execution_horizon=16`, `num_inference_steps=10`, seeds `0, 1, 2` across all 42 base tasks / 54 evaluation configurations):

| Capability Dimension | Tasks | Score (3-Seed Mean) | Success Rate (3-Seed Mean) |
| --- | --- | --- | --- |
| Generalization | 12 | 60.17 | 56.61% |
| Precision | 8 | 36.68 | 29.92% |
| Long-Horizon | 8 | 58.33 | 48.83% |
| Memory | 6 | 55.51 | 54.89% |
| Open | 8 | 22.40 | 22.25% |
| **Overall (5-Dim Macro Mean)** | **42** | **46.62** | **42.50%** |

## Configuration

Extra `deploy.yml` runtime options:

| Key | Default | Description |
| --- | --- | --- |
| `request_timeout_s` | `300` | WebSocket client/server inference timeout in seconds. |
| `checkpoint_path` | `null` | Optional explicit path to a checkpoint directory (exclusive; never falls back to `ckpt_name`). |
| `execution_horizon` | `16` | Number of steps executed per predicted 50-step action chunk (`1..50`). |
| `num_inference_steps` | `10` | Number of Euler flow-matching denoising steps. |
| `attn_implementation` | `auto` | Attention backend (`auto`, `flash_attention_2`, or `sdpa`). |
| `device` | `cuda` | Inference device (`cuda`, `cpu`, or `auto`). |

Environment variables supported by `scripts/download_ckpt.sh`:

| Variable | Description |
| --- | --- |
| `DOWNLOAD_SOURCE` | `hf` (default) or `modelscope`. |
| `HF_REPO_ID` / `HF_REVISION` | Repository ID (`AlphaBrain2/AlphaBrain2_0-RoboDojo-preview1209`) and revision (`main`) for checkpoint download. |

## Notes

- Supports dual-arm ARX-X5 14-DoF joint-space control (`env_cfg_type=arx_x5`, `action_type=joint`) in both single-environment (`eval_one_episode`) and parallel batched (`eval_one_episode_batch`, `eval_batch: true`) modes.
- Consumes only standard simulator RGB cameras (`cam_high`, `cam_left_wrist`, `cam_right_wrist`), 14-DoF joint state packed/unpacked via `XPolicyLab.utils.process_data`, and natural-language `instruction`; does not read `task_name` or privileged simulator state.
- Stateful per-environment visual history is maintained inside the policy server and cleared on `reset()`.
- Inference requires a CUDA GPU with native BF16 support.
