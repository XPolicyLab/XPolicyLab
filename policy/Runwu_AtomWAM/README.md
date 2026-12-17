# Runwu_AtomWAM

**Contributor:** Runwu Team | **Paper:** Runwu-AtomWAM (Technical Report TBD) | **arXiv:** TBD | **Original code:** https://github.com/saltedfisssh/Runwu-AtomWAM

`Runwu_AtomWAM` adapts **Runwu-AtomWAM**, an end-to-end World-Action Model for RoboDojo (`arx_x5`, 14-DoF joint control), to XPolicyLab. Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash install.sh
conda activate runwu-atomwam
```

## Checkpoints

Download the released checkpoint (ModelScope `saltyfiiiish/Runwu-AtomWAM` by default) and required public base models (`Qwen/Qwen3-VL-4B-Instruct`, `black-forest-labs/FLUX.2-klein-base-4B` VAE) into `policy/Runwu_AtomWAM/weights/`:

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash download_checkpoint.sh
# Optional Hugging Face source:
# DOWNLOAD_SOURCE=huggingface bash download_checkpoint.sh
```

## Data Processing

Converts RoboDojo / XPolicyLab HDF5 trajectories (decoding images exclusively via `XPolicyLab.utils.process_data.decode_image_bit`):

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num] [raw_task_dirs]

# Example
bash process_data.sh RoboDojo cover_blocks arx_x5 joint
```

## Training

- Default training configuration: 32× NVIDIA H100 (80 GB) GPUs (4 nodes × 8 GPUs via distributed FSDP2), 100,000 steps (`RUNWU_WAM_STEPS=100000`).

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>

# Multi-node distributed training (4 nodes x 8 GPUs, run on each node with RUNWU_NODE_RANK=0..3)
RUNWU_NNODES=4 RUNWU_NODE_RANK=0 RUNWU_MASTER_ADDR=<master_ip> RUNWU_MASTER_PORT=29500 \
  bash train.sh RoboDojo multi_task arx_x5 joint 0 0,1,2,3,4,5,6,7
```

## Evaluation

Inference and simulation run on a single **>= 32 GB GPU** (e.g., RTX 5090 / RTX PRO 6000 / H100):

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Offline debug closed-loop check (plain and encoded RGB)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo

# RoboDojo simulation
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo
```

For split-machine deployment, see the [Deployment Flow](../../README.md#-deployment-flow).

## Configuration

| Setting | Default | Description |
| --- | --- | --- |
| `action_type` | `joint` | 14-DoF joint control (`arx_x5`). |
| `wam_checkpoint_dir` | `weights/wam` | Fallback checkpoint bundle directory. |
| `qwen_vl_path` | `weights/Qwen3-VL-4B-Instruct` | Base `Qwen/Qwen3-VL-4B-Instruct` directory. |
| `vae_path` | `weights/FLUX.2-klein-base-4B/vae` | Base `black-forest-labs/FLUX.2-klein-base-4B` VAE directory. |

## Acknowledgments & License

Built upon open-source Apache-2.0 foundations: [Awomo-0.5](https://github.com/Awomo-WestlakeDI/Awomo-0.5), [Qwen/Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct), and [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) VAE. Licensed under Apache-2.0.
