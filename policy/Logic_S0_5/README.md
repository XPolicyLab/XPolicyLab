# Logic-S0.5

**Contributor:** LogicOrigin Team | **Paper:** Logic-S0.5: Frontier-driven Recursive Self-Distillation | **arXiv:** tbd | **Original code:** [/model_code/](model_code/)

**Logic-S0.5** is a world-action model based on a pretrained [VPP2 Stage2](https://arxiv.org/abs/2610.10270) checkpoint. During post-training, we use Sandbox rollouts for failure-guided recursive self-distillation. This XPolicyLab adapter includes Logic-S0.5 training and inference code under `model_code/` and evaluates a single video-and-action checkpoint across all RoboDojo tasks.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Run all commands from the **XPolicyLab root** on Linux with Conda, NVIDIA GPUs, `curl`, `zstd` and `flock`. Evaluation requires [RoboDojo](https://robodojo-benchmark.com/doc/usage/) with simulator assets and **110 GB** of free space for weights.

```bash
# Automatic setup: install dependencies, download weights and run checks without the simulator
bash policy/Logic_S0_5/run_evaluation.sh debug

# Manual setup in an existing CUDA environment (choose one install command)
conda activate Logic_S0_5
bash policy/Logic_S0_5/install.sh        # evaluation
bash policy/Logic_S0_5/install.sh train  # training, including Accelerate and DeepSpeed

# For manual evaluation setup, download and verify the Logic-S0.5 and Wan2.1 weights
bash policy/Logic_S0_5/download_checkpoints.sh
```

The launcher creates or reuses the policy environment. Override `POLICY_ENV`, `EVAL_ENV` (default `RoboDojo`) or `TORCH_INDEX_URL` as needed. Manual setup requires Python 3.10+, CUDA PyTorch 2.5+ and torchvision 0.20+. Training also requires a matching CUDA toolkit, a C++ compiler and FFmpeg with `ffprobe` and `libx264`. See the [reference environment](model_code/environment-reference.txt).

For live Sandbox annotation, set `VLM_PYTHON` to a separate CUDA environment's Python with `PyYAML` and `vllm==0.28.0`. For an existing vLLM service, install `PyYAML` and `openai>=1.65,<4` in the client environment instead. Offline replay uses the training environment.

## Data Processing

### Public RoboDojo training data

The [full pipeline](#sandbox-rounds-and-robodojo-fine-tuning) runs these steps automatically if needed. For manual preparation, use the [LeRobot v3.0 EE16 export](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo_ee_lerobot_v30_video). The [standard converters](../../README.md#official-lerobot-conversion) produce joint-space data. This export stores absolute end-effector poses and gripper values in `action` and `observation.state` (16D each). Use fresh output directories.

```bash
# bash policy/Logic_S0_5/process_data.sh {convert|prepare} [arguments]
export P="$PWD/policy/Logic_S0_5"
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --revision 7289160159f99f9a65d3dc56921b053e14676326 \
  --include 'data/RoboDojo_ee_lerobot_v30_video/**' --local-dir "$P/data/download"

export VPP2_MEDIA_ROOT="$P/data/robodojo_source"
export VPP2_PREPARED="$P/data/robodojo"
bash "$P/process_data.sh" convert \
  --source "$P/data/download/data/RoboDojo_ee_lerobot_v30_video" \
  --output "$VPP2_MEDIA_ROOT" --workers 4
bash "$P/process_data.sh" prepare --metadata "$VPP2_MEDIA_ROOT/full_episode_metadata.csv" \
  --media-root "$VPP2_MEDIA_ROOT" --output "$VPP2_PREPARED"
```

`convert` aligns the three camera views and EE16 data at 25 Hz. `prepare` writes the training and validation splits (3,466 and 34 episodes) and normalization statistics.

### Sandbox data example

We maintain the Sandbox and training rollouts internally. The [milk example](examples/milk/) includes two recorded episodes and saved annotations.

- **Failure-guided rollout slicing (self-distillation):** Conventional online correction for world-action models requires pinpointing the exact takeover moment and generating human or expert corrections that match the pre-takeover motion distribution, which limits scaling. Instead, whenever the policy already achieves a non-zero success rate on a task/scene, we perform self-distillation directly from its own rollouts:
  1. **Collect on-policy rollouts** (both failures and successes) in the Sandbox.
  2. **Analyze failures & localize matching success segments:** An external multimodal model first inspects failed rollout videos to identify the core failing operation/stage and its visual boundary cues, then locates the corresponding operation segment inside successful rollouts of the same task.
  3. **Slice matched success clips:** Extract the temporally aligned `(video, action)` segments from those verified successful trajectories as fine-tuning data.

The [annotation pipeline](model_code/src/logic_s0_5/self_distill/) proposes and refines failure diagnoses, then locates and refines the corresponding success intervals. The following command replays the saved selections offline without a VLM.

```bash
P="$PWD/policy/Logic_S0_5"
bash "$P/process_data.sh" self-distill --backend replay \
  --rollouts "$P/examples/milk/rollouts.jsonl" --annotations "$P/examples/milk/expected" \
  --output "$P/runs/milk"
```

The example selects frames 66–125 and 59 actions. These 24 Hz, four-channel recordings demonstrate slicing only.

For 25 Hz EE16 rollouts, both training commands pass the matched clips in `review/pairs.jsonl` to [`prepare-vpp2`](model_code/src/logic_s0_5/self_distill/data/vpp2.py). Each clip becomes one episode in `train.csv` with an MP4 and a Parquet file. The pipeline then runs `text_cache.sh` and starts VPP2 training.

**Training input.** Follow [rollouts.jsonl](examples/milk/rollouts.jsonl) and group successes and failures by `policy_id`, `task_id` and `scene_id`. Use 880 × 480 MP4s at 25 Hz. Each success supplies `fps`, 16 ordered `action_columns`, 16 `state_columns` and an `actions` CSV with zero-based `frame` indices. A video with N frames has N−1 transitions. The last frame is an observation only.

## Training

### Sandbox rounds and RoboDojo fine-tuning

On one 8-GPU host, start from a joint VPP2 checkpoint or a [paired bundle](#model-assets) and the shared Wan2.1 files. Each round collects rollouts, matches success clips, caches text embeddings and trains on the selected EE16 transitions. The next round uses the updated weights for both collection and training.

```bash
# Replace the paths and collector with your local Sandbox setup
export LOGIC_S0_5_WAN_ROOT=/path/to/Wan2.1-I2V-14B-480P
export VLM_PYTHON=/path/to/vlm/bin/python
export QWEN_WEIGHTS=/path/to/Qwen3.8-27B
bash policy/Logic_S0_5/train.sh pipeline init_checkpoint=/path/to/base.pt \
  rollout.collector=my_sandbox:collect num_rounds=2
```

- **Collection.** The [collector](model_code/src/logic_s0_5/self_distill/rollout.py) receives `checkpoint`, `output` and `seed` as keyword arguments and returns a JSONL path. Set `SANDBOX_PYTHON` if needed. For recordings, replace `rollout.collector=...` with `inputs_dir=/path/to/recordings` containing `round_001/rollouts.jsonl`, `round_002/rollouts.jsonl`, etc.
- **Annotation.** [self_distill.yaml](model_code/configs/logic_s0_5/self_distill.yaml) defaults to local vLLM. To use a service, add `vlm.backend=served vlm.base_url=http://127.0.0.1:8000/v1 vlm.model=qwen3.8-27b`. To replay one recorded comparison per round, use `vlm.backend=replay` with saved annotations in each `round_NNN/expected/` directory.
- **Training.** The example runs two [Sandbox rounds](model_code/configs/logic_s0_5/self_distill.yaml) of 1,000 updates each. The last joint checkpoint initializes both branches of the [100,000-step RoboDojo run](model_code/configs/robodojo/train_100k.yaml) with a fresh optimizer. Compared with the original VPP2 configuration (`action_horizon=32`), Logic-S0.5 extends the action prediction horizon to 36 steps while retaining the original 32-step video prediction horizon. Both training stages use 16D absolute actions and double the loss weight for the first 24 steps.

The [pipeline](model_code/configs/logic_s0_5/pipeline.yaml) reuses `VPP2_SOURCE`, `VPP2_MEDIA_ROOT` and `VPP2_PREPARED` when available. It saves the final checkpoint under `policy/Logic_S0_5/runs/pipeline/robodojo_finetune/checkpoints/weights/`. Add `--dry-run` to preview the sequence. To skip completed stages and restart the interrupted stage, run `bash policy/Logic_S0_5/train.sh pipeline --resume policy/Logic_S0_5/runs/pipeline`.

### Standalone recursive self-distillation

Use `self_distill` with the same collection and annotation settings to stop after the last Sandbox round.

```bash
bash policy/Logic_S0_5/train.sh self_distill init_checkpoint=/path/to/base.pt \
  rollout.collector=my_sandbox:collect num_rounds=2
```

Each round saves its joint checkpoint under `policy/Logic_S0_5/runs/self_distill/round_NNN/train/checkpoints/weights/`. Resume with `bash policy/Logic_S0_5/train.sh self_distill --resume policy/Logic_S0_5/runs/self_distill`.

### Standalone RoboDojo training

To train directly on public data, use the commands below. The [joint training recipe](model_code/configs/robodojo/train_100k.yaml) follows [VPP2](https://github.com/roboterax/video-prediction-policy-2/blob/ed398648fac3a0d7fb1e1eb9179db9d71cf326de/docs/robodojo.md#3-train-joint-0100k).

```bash
# bash policy/Logic_S0_5/train.sh [--dry-run] [key=value ...]
export P="$PWD/policy/Logic_S0_5"
export VPP2_PREPARED="$P/data/robodojo"
export VPP2_MEDIA_ROOT="$P/data/robodojo_source"
export W="${LOGIC_PREVIEW_WEIGHTS_DIR:-$P/weights}"
bash "$P/download_checkpoints.sh" --stage train
CUDA_VISIBLE_DEVICES=0 bash "$P/text_cache.sh" --data "$VPP2_PREPARED" \
  --wan "$W/Wan2.1-I2V-14B-480P"
bash "$P/init_action.sh" --video "$W/initialization/robodojo_his10k.pt" \
  --output "$W/initialization/action2b_init.pt"

# One node, 8 GPUs, global batch 288
export NNODES=1 NPROC_PER_NODE=8 NODE_RANK=0 REQUIRE_RDMA=0
export VPP2_OUTPUT_DIR="$P/runs/robodojo_joint2b_100k"
bash "$P/train.sh" gradient_accumulation_steps=12
```

Run `init_action.sh` once per initializer. Under `$VPP2_OUTPUT_DIR/checkpoints/`, the trainer saves joint weights in `weights/` and training state in `state/`. To resume, append `resume="$VPP2_OUTPUT_DIR/checkpoints/state/step_090000"` with the appropriate step.

## Evaluation

Run the full RoboDojo benchmark with `arx_x5`, absolute end-effector actions (`ee`) and the released `Logic-S0.5` checkpoint.

```bash
bash policy/Logic_S0_5/run_evaluation.sh full
```

The launcher installs dependencies, downloads and verifies the [model assets](#model-assets), runs seeds 0, 1 and 2, then writes `RoboDojo/eval_result/RoboDojo/_summary.md` (42 entries per seed). Defaults are `POLICY_GPU=0,1,2,3` and `ENV_GPU=4`. Use `POLICY_GPU=0 ENV_GPU=1` if the model fits on one GPU.

```bash
# Single task after installation and checkpoint setup
# bash policy/Logic_S0_5/eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> \
#   <seed> <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example with the policy in Logic_S0_5 and the simulator in RoboDojo
EVAL_ENV_TYPE=sim LOGIC_PREVIEW_INFERENCE_DEVICE_MAP=balanced \
  bash policy/Logic_S0_5/eval.sh RoboDojo stack_bowls Logic-S0.5 \
  arx_x5 ee 0 0,1,2,3 4 Logic_S0_5 RoboDojo

# One simulator episode or a full seed with parallel simulator clients
bash policy/Logic_S0_5/run_evaluation.sh smoke
POLICY_GPU=0,1,2,3 ENV_GPU=4,5,6,7 \
  bash policy/Logic_S0_5/run_evaluation.sh full --seeds 0
```

For multi-host runs, share `LOGIC_PREVIEW_RUN_ID`, seeds, code, weights and an `eval_result/` filesystem supporting cross-node `flock`, atomic renames and hard links. See [Deployment Flow](../../README.md#-deployment-flow) for separate policy and simulator hosts.

### Official RoboDojo-Sim results

Published December 10, 2026 on the [Official RoboDojo-Sim Leaderboard](https://robodojo-benchmark.com/leaderboard?bench=sim) (**#1 by average score** on the non-Agent simulation track):

| Capability | Score | Success rate |
| --- | ---: | ---: |
| **Average** | **48.40** | **42.35%** |
| Average without Open | 54.50 | 47.15% |
| Generalization | 45.65 | 39.33% |
| Precision | 44.37 | 37.33% |
| Long-Horizon | 60.61 | 44.92% |
| Memory | 67.38 | 67.00% |
| Open | 23.98 | 23.17% |

## Model Assets

The launcher fetches five [ModelScope archives](https://www.modelscope.cn/models/garlicba/Logic_preview_revise/files) (28.47 GB) and shared [Wan2.1 assets](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P/tree/6b73f84e66371cdfe870c72acd6826e1d61cf279). It verifies [SHA-256 checksums](SHA256SUMS) and stores the files under `policy/Logic_S0_5/weights/{Logic-S0.5,Wan2.1-I2V-14B-480P}/`.

```bash
# Download separately for eval.sh
PYTHON_BIN=python3 bash policy/Logic_S0_5/download_checkpoints.sh
```

**Optional local checkpoint.** After the public training run, export the selected step to a fresh `local-*` directory and use it with the shared Wan weights.

```bash
export P="$PWD/policy/Logic_S0_5"
export W="${LOGIC_PREVIEW_WEIGHTS_DIR:-$P/weights}"
bash "$P/export.sh" --checkpoint "$VPP2_OUTPUT_DIR/checkpoints/weights/step_100000.pt" \
  --config "$VPP2_OUTPUT_DIR/config.yaml" --stats "$VPP2_PREPARED/dataset_stats.json" \
  --step 100000 --output "$W/local-joint100k"
LOGIC_PREVIEW_LOCAL_CKPT=local-joint100k bash policy/Logic_S0_5/run_evaluation.sh full
```

| Setting | Purpose |
| --- | --- |
| `LOGIC_PREVIEW_WEIGHTS_DIR` | Reuse a verified local cache (supports read-only mount). |
| `LOGIC_PREVIEW_LOCAL_CKPT` | Evaluate a `local-*` export with existing Wan files and skip the release download. |
| `LOGIC_PREVIEW_MODEL_REVISION` | ModelScope revision (default: `master`). |
| `MODELSCOPE_API_TOKEN` | Token for authenticated ModelScope access. |
| `LOGIC_PREVIEW_BUNDLE` / `LOGIC_S0_5_WAN_ROOT` | Point directly to existing verified bundle and Wan directories. |
| `--parts-dir` / `--wan-dir` | Supply the five revised archives and local Wan files for offline setup. |

## Configuration

Inference settings in [`deploy.yml`](deploy.yml)

| Setting | Value |
| --- | --- |
| Action inference | `num_inference_steps: 10` (Euler), `sigma_shift: 1.0`, YAML default `seed: 1` (overridden per round) |
| Predicted / executed actions | `action_horizon: 36` / `replan_steps: 24` |
| Video context | Episode anchor + 8 history frames (`history_stride: 25`, `video_seed_offset: 1000003`) |
| RGB input | Head + dual-wrist views composed at `240 × 416` |
| Action representation | `deployment_adapter: robodojo_ee16`, `action_dim: 16` (`[x, y, z, qw, qx, qy, qz, gripper] × 2`, left then right) |
| Normalization & precision | Checkpoint statistics; `device: cuda`, `mixed_precision: bf16` |
| Client serving | `eval_batch: false`; per-client history reset per episode; multiple clients may share one server |
| Instruction fallback | `default_instruction` |
| Asset overrides | `checkpoint_path`, `video_checkpoint_path`, `dataset_stats_path`, `wan_model_dir` |

## Acknowledgements

Logic-S0.5 uses the [VPP2](https://github.com/roboterax/video-prediction-policy-2) architecture and pretrained Stage 2 checkpoint. We adapted VPP2’s training and inference code to support our failure-guided recursive self-distillation pipeline.

We thank the VPP2 authors for releasing their code and checkpoints. If you use VPP2 in your research, please cite [Guo et al. (2026)](https://arxiv.org/abs/2610.10270) ([BibTeX](model_code/CITATION.bib)).

See the [license](model_code/LICENSE) and [third-party notices](model_code/THIRD_PARTY_NOTICES.md) for the original copyright and licensing terms.
