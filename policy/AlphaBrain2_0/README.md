# AlphaBrain2_0

**Contributor:** AlphaBrain Team | **Paper:** Not released | **arXiv:** Not released | **Original code:** Self-contained under `policy/AlphaBrain2_0/src/`

AlphaBrain 2.0 is an embodied foundation model that pairs a Qwen3-VL backbone with a flow-matching action expert operating in a unified, robot-centric state–action space. This adapter supports single-environment and batched joint-space evaluation over WebSocket on RoboTwin 2.0 (`env_cfg_type: aloha_agilex`, `action_type: joint`).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard) and [RoboTwin Leaderboard](https://robotwin-platform.github.io/leaderboard).

## Installation

Requires Python 3.10–3.12 and a BF16-capable CUDA GPU:

```bash
conda create -n alphabrain2 python=3.12 -y
conda activate alphabrain2
cd RoboTwin/XPolicyLab/policy/AlphaBrain2_0
bash install.sh
```

## Data Processing

Not applicable — eval-only adapter.

## Training

Eval-only release (no `train.sh`). Pretrained weights and post-training scripts are planned for release before March 2027.

## Evaluation

Download the checkpoint directory (`model.safetensors`, `normalization.json`, `processor/`):

```bash
cd RoboTwin/XPolicyLab/policy/AlphaBrain2_0
bash download_checkpoint.sh
```

For a local checkpoint, pass its directory path as `ckpt_name`. For a bare name, XPolicyLab first looks in `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/`, then in `checkpoints/<ckpt_name>/`.

Standard single-task evaluation:

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example
bash eval.sh RoboTwin adjust_bottle checkpoints/robotwin aloha_agilex joint 0 0 0 alphabrain2 robotwin
```

Set `EVAL_ENV_TYPE=debug` for the offline wiring check (no simulator).

For full 50-task RoboTwin 2.0 evaluation from `RoboTwin/`:

```bash
bash scripts/eval_policy.sh multitask \
  --config env_cfg/eval/all_tasks.yml \
  --policy-name AlphaBrain2_0 \
  --ckpt-name checkpoints/robotwin \
  --env-cfg-type aloha_agilex \
  --policy-conda-env alphabrain2 \
  --eval-env-conda-env robotwin \
  --task-config demo_clean
```

## Configuration

Additional `deploy.yml` keys:

- `checkpoint_path`: Optional explicit checkpoint directory that takes precedence over `ckpt_name`.
- `execution_horizon` (default `8`): Action steps executed per inference chunk.
- `denoising_steps` (default `20`): Euler flow-matching integration steps during inference.
- `attn_implementation` (default `sdpa`): Attention backend for the Qwen3-VL backbone (`sdpa` or `flash_attention_2`).
