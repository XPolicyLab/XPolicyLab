# Runwu_AtomWAM

**Contributor:** Runwu Team | **Paper:** Runwu-AtomWAM (Technical Report TBD) | **arXiv:** TBD | **Original code:** https://github.com/saltedfisssh/Runwu-AtomWAM

`Runwu_AtomWAM` adapts **Runwu-AtomWAM** — a dual-system Event-Memory Planner (`RynnBrain1.1-9B` LoRA) + World-Action Model (`Qwen3-VL-4B-Instruct` LoRA + `FLUX.2-klein-base-4B` VAE + Flow-Matching Action DiT) — to XPolicyLab/RoboDojo (`arx_x5`, absolute 14-DoF joint control). This adapter supports full data processing, post-training, and evaluation via the standalone `runwu_atomwam` package.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Create the `runwu-atomwam` Conda environment and install `XPolicyLab` together with `runwu_atomwam`:

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash install.sh
conda activate runwu-atomwam
```

Then download the Runwu-AtomWAM weights (from ModelScope `saltyfiiiish/Runwu-AtomWAM` by default) and required public base models into `policy/Runwu_AtomWAM/weights/`:

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash download_checkpoint.sh
# Or download from Hugging Face (asaltyfish/Runwu-AtomWAM):
# DOWNLOAD_SOURCE=huggingface bash download_checkpoint.sh
```

The standalone package and checkpoint downloader are hosted in the [Runwu-AtomWAM repository](https://github.com/saltedfisssh/Runwu-AtomWAM).

## Data Processing

Converts RoboDojo / XPolicyLab HDF5 trajectories (decoding frames exclusively through `XPolicyLab.utils.process_data.decode_image_bit`) into `dataset_stats.json` and `wam_index.pt` under `data/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>/`. Pure official trajectories containing only a global `instruction` automatically fall back to task-only samples.

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num] [raw_task_dirs]

# Example: convert cover_blocks trajectories for arx_x5 joint control
bash process_data.sh RoboDojo cover_blocks arx_x5 joint

# Example: convert all tasks under a custom raw data root (first 100 episodes)
RUNWU_RAW_DATA_ROOT=/path/to/raw_data RUNWU_RAW_TASK_DIRS=all \
  bash process_data.sh RoboDojo multi_task arx_x5 joint 100
```

## Training

Runs World-Action Model (WAM) post-training with single-GPU (BF16 compute + CPU-offloaded FP32 master/AdamW, ~26 GB VRAM at `local_batch=4`) or `torchrun` multi-GPU FSDP2 (~47 GB/GPU on 2×80 GB GPUs at `local_batch=4`), keeping the released Event-Memory planner frozen for evaluation and automatically invoking `process_data.sh` if the processed dataset directory is missing. Outputs land in `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/wam/` (with `SHA256SUMS`), which `eval.sh` resolves directly by `ckpt_name`.

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>

# Example: post-train WAM on 8 GPUs (warm-starting from weights/wam)
bash train.sh RoboDojo cover_blocks arx_x5 joint 0 0,1,2,3,4,5,6,7

# Example: post-train WAM on 4 GPUs
bash train.sh RoboDojo cover_blocks arx_x5 joint 0 0,1,2,3
```

## Evaluation

Run same-machine evaluation via the standard entry point (`setup_eval_policy_server.sh` automatically manages the local Event-Memory planner server using `weights/planner_adapter` and the WebSocket WAM policy server, resolving trained `checkpoints/<ckpt_setting>/wam` automatically before falling back to `weights/wam`):

```bash
cd XPolicyLab/policy/Runwu_AtomWAM
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example: offline debug closed-loop check (plain and encoded RGB)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo

# Example: RoboDojo simulation on a single 80GB+ GPU
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0 0 runwu-atomwam RoboDojo

# Example: dual 32GB GPUs (planner on GPU 0, WAM on GPU 1)
VLM_GPU_ID=0 WAM_GPU_ID=1 EVAL_ENV_TYPE=sim bash eval.sh RoboDojo cover_blocks default arx_x5 joint 0 0,1 1 runwu-atomwam RoboDojo
```

For split-machine deployment via `setup_eval_policy_server.sh` / `setup_eval_env_client.sh`, follow the [Deployment Flow](../../README.md#-deployment-flow).

## Configuration

Keep the directory name and `policy_name` as `Runwu_AtomWAM`. Key `deploy.yml` settings:

| Setting | Default | Description |
| --- | --- | --- |
| `action_type` | `joint` | Absolute 14-DoF joint control (`arx_x5`). |
| `replan_steps` | `8` | Executed actions per 16-step predicted chunk. |
| `num_inference_steps` | `10` | Flow-matching denoising steps (`shift: 5.0`). |
| `planner_interval` | `24` | Control steps between high-level planner queries (`refresh_every_calls = 3`). |
| `planner_update_bias` | `-1.6` | Decision logit bias for the Event-Memory planner. |
| `planner_confirm_k` | `2` | Soft-hysteresis confirmation count for target switches. |
| `input_color_order` | `rgb` | Observations stay RGB end-to-end. |
| `wam_checkpoint_dir` | `weights/wam` | Fallback WAM checkpoint bundle (`model.pt`, `awomo_config.json`, `dataset_stats.json`). |
| `planner_adapter_path` | `weights/planner_adapter` | Fallback Event-Memory planner LoRA adapter directory. |
| `planner_base_model_path` | `weights/RynnBrain1.1-9B` | Base RynnBrain1.1-9B directory (`DAMO_Academy/RynnBrain1.1-9B` / `Alibaba-DAMO-Academy/RynnBrain1.1-9B`). |
| `qwen_vl_path` | `weights/Qwen3-VL-4B-Instruct` | Base `Qwen/Qwen3-VL-4B-Instruct` directory. |
| `vae_path` | `weights/FLUX.2-klein-base-4B/vae` | Base `black-forest-labs/FLUX.2-klein-base-4B` VAE directory. |

Key environment variables for data processing, training, and evaluation:
- Data processing: `RUNWU_RAW_INPUT_DIR`, `RUNWU_RAW_DATA_ROOT`, `RUNWU_RAW_TASK_DIRS`, `RUNWU_DATA_DIR`, `RUNWU_WINDOW_STRIDE`.
- Training: `RUNWU_INIT_WAM_CHECKPOINT`, `RUNWU_DIT_PATH`, `RUNWU_WAM_STEPS`, `RUNWU_WAM_LR`, `RUNWU_VLM_LORA_LR_SCALE`, `RUNWU_OUTPUT_DIR`.
- Evaluation: `RUNWU_WAM_CHECKPOINT`, `RUNWU_PLANNER_ADAPTER`, `RUNWU_PLANNER_BASE_MODEL`, `RUNWU_QWEN_VL_PATH`, `RUNWU_VAE_PATH`, `RUNWU_PLANNER_URL`.

## Notes

- Batch evaluation is disabled (`eval_batch: false`); use one policy server process per simulator environment.
- Single-GPU deployment (planner + WAM + simulator) requires >= 64 GB VRAM (e.g. RTX PRO 6000 / H100). On 32 GB GPUs (e.g. 2x RTX 5090), set `VLM_GPU_ID=0 WAM_GPU_ID=1`.
