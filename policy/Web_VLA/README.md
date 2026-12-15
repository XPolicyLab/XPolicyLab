# Web_VLA

**Contributor:** Web-VLA Team | **Paper:** [Web-VLA Technical Report](https://github.com/fffstrong/webvla-robotwin/blob/main/technical_report/Web_VLA_Technical_Report.pdf) | **arXiv:** Not available | **Original code:** [fffstrong/webvla-robotwin](https://github.com/fffstrong/webvla-robotwin)

`Web_VLA` adapts **Web-VLA** (`WebVLAPaliGemma`: PaliGemma-2-3B vision-language backbone + `DiT-B` 50-step diffusion action transformer) to **RoboTwin 2.0** (`bench_name=RoboTwin`, `env_cfg_type=aloha_agilex` / `arx_x5` dual-arm 14-DoF joint control, `action_type=joint`, pure RGB without depth). Upstream training and model modules are fetched from [`fffstrong/webvla-robotwin`](https://github.com/fffstrong/webvla-robotwin) during `install.sh` (nothing is vendored in this directory).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboTwin 2.0 Leaderboard](https://robotwin-platform.github.io/leaderboard) · [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

```bash
cd XPolicyLab/policy/Web_VLA
bash install.sh web-vla
conda activate web-vla

# Download post-SFT evaluation checkpoint (`sft_after/`) or both (`sft`):
bash download_weights.sh eval
```

`install.sh` clones [`fffstrong/webvla-robotwin`](https://github.com/fffstrong/webvla-robotwin) into `policy/Web_VLA/source_webvla` (unless `WEBVLA_REPO_ROOT` already points to a checkout), creates the `web-vla` Conda environment (`python=3.10`, `ffmpeg`, PyTorch 2.5.1 + CUDA 12.4), and editable-installs both `webvla-robotwin` and `XPolicyLab`.

## Data Processing

`Web_VLA` trains on **LeRobot `v2.0`** datasets (`data/chunk-000/episode_XXXXXX.parquet`, `videos/chunk-000/observation.images.{cam_high,cam_left_wrist,cam_right_wrist}/episode_XXXXXX.mp4`, `meta/tasks.jsonl`, `meta/episodes.jsonl`, and `meta/modality.json`).

- **Deviation from `scripts/transform_lerobot_v21_format.py`:** the Web-VLA LeRobot `v2.0` reader consumes `meta/modality.json` slices (`left_joints [0:6]`, `left_gripper [6:7]`, `right_joints [7:13]`, `right_gripper [13:14]`) and three MP4 camera keys (`cam_high`, `cam_left_wrist`, `cam_right_wrist`). `scripts/convert_robotwin_clean_to_lerobot.py` reads the official `demo_clean.zip` layout (`demo_clean/<task>/aloha_agilex/data/*.hdf5`), extracts the aligned `state/` and `action/` 14-DoF joint groups and seen `instructions`, and decodes XPolicyLab trajectory image bytes **exclusively** through `XPolicyLab.utils.process_data.decode_image_bit` (end-to-end RGB, zero channel swaps).

```bash
# Download official RoboTwin 2.0 demo_clean archives into RoboTwin/data/demo_clean/
# (via RoboTwin's `bash scripts/download_xpolicylab_data.sh` or `python source_webvla/scripts/download_robotwin_clean.py --output-root ../../data`)

cd XPolicyLab/policy/Web_VLA

# Single-task conversion (`data/RoboTwin-adjust_bottle-aloha_agilex-joint/`):
bash process_data.sh RoboTwin adjust_bottle aloha_agilex joint 50

# Full 50-task RoboTwin 2.0 demo_clean conversion (50 tasks x 50 episodes = 2,500 episodes):
bash process_data.sh RoboTwin clean50 aloha_agilex joint 50
```

## Training

Download both pre-SFT (`sft_before/`) and post-SFT (`sft_after/`) checkpoints before training (`bash download_weights.sh sft`):

```bash
cd XPolicyLab/policy/Web_VLA

# Single-task XPolicyLab training entrypoint:
bash train.sh RoboTwin adjust_bottle aloha_agilex joint 42 0,1,2,3,4,5,6,7

# Full 50-task RoboTwin 2.0 demo_clean 8-GPU SFT (batch size 4x8=32, 100k steps, evaluate 90k checkpoint):
bash train.sh RoboTwin clean50 aloha_agilex joint 42 0,1,2,3,4,5,6,7
```

## Evaluation

Run from a RoboTwin 2.0 checkout whose `XPolicyLab/` contains this adapter. Both scene settings (`demo_clean` and `demo_randomized`) evaluate the same `90,000`-step checkpoint (`sft_after`) across `50` tasks × `100` trials (`seed=0`, `instruction_type=unseen`, `model_seed=45` for `demo_clean` and `model_seed=44` for `demo_randomized`):

```bash
cd XPolicyLab/policy/Web_VLA

# Offline closed-loop verification (plain RGB arrays + encoded RGB byte buffers):
EVAL_ENV_TYPE=debug bash eval.sh RoboTwin adjust_bottle sft_after aloha_agilex joint 0 0 0 web-vla base
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboTwin adjust_bottle sft_after aloha_agilex joint 0 0 0 web-vla base

# Single-task RoboTwin 2.0 simulator evaluation (unseen instructions; Clean -> seed 45, Randomized -> seed 44):
WEBVLA_TASK_CONFIG=demo_clean WEBVLA_INSTRUCTION_TYPE=unseen WEBVLA_TEST_NUM=100 \
  EVAL_ENV_TYPE=sim bash eval.sh RoboTwin adjust_bottle sft_after aloha_agilex joint 0 0 0 web-vla RoboTwin

WEBVLA_TASK_CONFIG=demo_randomized WEBVLA_INSTRUCTION_TYPE=unseen WEBVLA_TEST_NUM=100 \
  EVAL_ENV_TYPE=sim bash eval.sh RoboTwin adjust_bottle sft_after aloha_agilex joint 0 0 0 web-vla RoboTwin

# All 50 tasks via RoboTwin 2.0 official multitask scheduler:
cd /path/to/RoboTwin
for setting in demo_clean demo_randomized; do
  WEBVLA_TASK_CONFIG="$setting" bash scripts/eval_policy.sh multitask \
    --config env_cfg/eval/all_tasks.yml \
    --policy-name Web_VLA --ckpt-name sft_after --bench-name RoboTwin \
    --env-cfg-type aloha_agilex --policy-conda-env web-vla \
    --eval-env-conda-env RoboTwin --task-config "$setting" \
    --test-num 100 --instruction-type unseen --seed 0 --num-workers 1
done
```

## Model Assets

Checkpoints are publicly hosted on Hugging Face at [`fffstrong/weights`](https://huggingface.co/fffstrong/weights) (Apache-2.0, ungated):

```text
policy/Web_VLA/checkpoints/
├── sft_before/
│   └── pytorch_model.pt                  # Pre-SFT initialization checkpoint
└── sft_after/
    ├── config.yaml                       # Minimal inference configuration
    ├── dataset_statistics.json           # RoboTwin demo_clean 14-DoF mean/std & gripper mask
    └── checkpoints/
        └── pytorch_model.pt              # Post-SFT 90,000-step evaluation checkpoint
```

Checkpoints resolve via `XPolicyLab.utils.checkpoint_resolver.resolve_checkpoint_root` (with fallback to `policy/Web_VLA/checkpoints/<ckpt_name>` and `source_webvla/weights/<ckpt_name>` for logical checkpoint labels).

Reported RoboTwin 2.0 evaluation results (`50` tasks × `100` trials per split = `10,000` trials total, `instruction_type=unseen`):
- **Clean (`demo_clean`, `S0 / M45`):** `85.10%` (`4,255 / 5,000`)
- **Randomized (`demo_randomized`, `S0 / M44`):** `76.22%` (`3,811 / 5,000`)
- **Average:** **`80.66%` (`8,066 / 10,000`)**
- Per-task breakdown: [Markdown](https://github.com/fffstrong/webvla-robotwin/blob/main/results/evaluation_results.md) · [JSON](https://github.com/fffstrong/webvla-robotwin/blob/main/results/evaluation_results.json) · [CSV](https://github.com/fffstrong/webvla-robotwin/blob/main/results/evaluation_results.csv)

## Configuration

`deploy.yml` retains the full standard XPolicyLab key set (`policy_name: Web_VLA`, `protocol: ws`, `host`, `port`, `bench_name`, `task_name`, `ckpt_name`, `env_cfg_type`, `seed`, `action_type`, `gpu_id`, `eval_batch`). Extra keys:

| Key | Default | Description |
| --- | --- | --- |
| `model_seed` | `null` | Explicit diffusion sampling RNG seed override (`null` = auto-select `model_seed_clean` or `model_seed_randomized` from `ROBOTWIN_EVAL_ARGS_FILE` / `WEBVLA_TASK_CONFIG`). |
| `model_seed_clean` | `45` | Model inference seed for Clean (`demo_clean`). |
| `model_seed_randomized` | `44` | Model inference seed for Randomized (`demo_randomized`). |
| `execute_horizon` | `16` | Open-loop execution steps per 50-step predicted action chunk. |
| `num_ddim_steps` | `20` | DDIM denoising steps. |
| `cfg_scale` | `1.0` | Classifier-free guidance scale (`1.0` = unguided). |
| `use_bf16` | `true` | Run PaliGemma-2-3B + DiT-B in `bfloat16` on CUDA. |
| `webvla_repo_root` | `null` | Optional path override to the `webvla-robotwin` checkout. |
| `checkpoint_file` | `null` | Optional explicit `.pt` checkpoint file override (exclusive; raises if missing). |

## Notes

- Supports bimanual 14-DoF `aloha_agilex` and `arx_x5` absolute joint control (`action_type=joint`) with 3 RGB cameras (`cam_head`, `cam_left_wrist`, `cam_right_wrist`), pure RGB without depth.
