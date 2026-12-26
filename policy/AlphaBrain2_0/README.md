# AlphaBrain2_0

**Contributor:** AlphaBrain Team | **Paper:** Not released | **arXiv:** Not released | **Original code:** Self-contained under `policy/AlphaBrain2_0/`

AlphaBrain 2.0 is an embodied foundation model. This adapter supports RoboTwin 2.0 post-training and evaluation (`aloha_agilex`, `joint`).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard) and [RoboTwin Leaderboard](https://robotwin-platform.github.io/leaderboard).

## Installation

Requires Python 3.10–3.12 and a BF16-capable CUDA GPU:

```bash
conda create -n alphabrain2 python=3.12 -y
conda activate alphabrain2
cd RoboTwin/XPolicyLab/policy/AlphaBrain2_0
bash install.sh
```

## Checkpoints

```bash
# RoboTwin 2.0 checkpoint
bash download_checkpoint.sh

# Pretrained checkpoint for post-training
bash download_checkpoint.sh AlphaBrain2/AlphaBrain2_0-lite-preview checkpoints/AlphaBrain2_0-pretrained
```

## Data Processing

Convert RoboTwin 2.0 `demo_clean` demonstrations to **LeRobot v3.0** with two additional 16-dimensional end-effector features: `observation.state_ee` and `action_ee`.

```bash
bash process_data.sh RoboTwin robotwin aloha_agilex joint
```

Set `INPUT_DATA_DIR` and `OUTPUT_DATA_DIR` to override the default input and output directories.

## Post-Training

The released checkpoint was trained with stationary frames removed. Run the following command on each of the 4 nodes (8 GPUs per node), setting `NODE_RANK` from 0 to 3.

```bash
NNODES=4 NODE_RANK=0 MASTER_ADDR=<node0_ip> MASTER_PORT=29500 \
bash train.sh RoboTwin robotwin aloha_agilex joint 42 0,1,2,3,4,5,6,7
```

## Evaluation

Single-task evaluation:

```bash
bash eval.sh RoboTwin adjust_bottle AlphaBrain2_0-robotwin \
  aloha_agilex joint 0 0 0 alphabrain2 robotwin
```

Full 50-task evaluation from `RoboTwin/`:

```bash
bash scripts/eval_policy.sh multitask \
  --config env_cfg/eval/all_tasks.yml \
  --policy-name AlphaBrain2_0 \
  --ckpt-name AlphaBrain2_0-robotwin \
  --env-cfg-type aloha_agilex \
  --policy-conda-env alphabrain2 \
  --eval-env-conda-env robotwin \
  --task-config demo_clean
```

Use `demo_randomized` for randomized evaluation.

## Configuration

Additional `deploy.yml` keys:

- `checkpoint_path`: Optional explicit checkpoint directory that takes precedence over `ckpt_name`.
- `execution_horizon` (default `16`): Action steps executed per inference chunk.
- `denoising_steps` (default `20`): Euler flow-matching integration steps during inference.
- `attn_implementation` (default `sdpa`): Attention backend for the Qwen3-VL backbone (`sdpa` or `flash_attention_2`).
