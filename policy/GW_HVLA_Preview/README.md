# GW-HVLA-Preview

**Contributor:** GewuAI | **Paper:** [Technical report](https://github.com/SuhangXia/GW-HVLA-Preview/blob/d305b5cfd83af123eaaa9d35e81a451afdd78751/docs/TECHNICAL_REPORT.md) | **arXiv:** Not yet available | **Original code:** [GW-HVLA-Preview](https://github.com/SuhangXia/GW-HVLA-Preview)

GW-HVLA-Preview combines task-specific RGB-D motion dictionaries, geometric adaptation and frozen Hi3R-VLA inference. This adapter supports post-training and serial RoboTwin 2.0 evaluation on Aloha-AgileX with joint targets. The [v11 weights on Hugging Face](https://huggingface.co/SuhangXia/GW-HVLA-Preview) cover all 50 tasks.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use the [RoboTwin setup](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) with the [reference driver](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) and assets. Keep the simulator environment separate. Install the XPolicyLab dependencies in both environments. The policy requires the main project's editable [Hi3R-VLA dependency](https://github.com/cshizhe/Hi3R-VLA/tree/43cab20edd99557c4630186e9ac691e46a3da363), including its server script. The reference policy environment uses Python 3.10, PyTorch 2.7.0 CUDA 12.6, BF16 and FlashAttention 2.8.3.

```bash
# From RoboTwin/XPolicyLab/policy/GW_HVLA_Preview
conda create -n gw-hvla -c conda-forge python=3.10 ffmpeg=6 -y
conda activate gw-hvla
bash install.sh
conda run -n robotwin python -m pip install -e ../..
```

By default, `bash install.sh` checks out [GW-HVLA-Preview at `d305b5c`](https://github.com/SuhangXia/GW-HVLA-Preview/tree/d305b5cfd83af123eaaa9d35e81a451afdd78751) alongside `RoboTwin` and runs its installer, including the pinned Hi3R-VLA dependency. An existing checkout must match that revision. If you already installed the dependencies, use `bash install.sh <source-directory-or-full-commit>` to install the model package and XPolicyLab.

## Data Processing

Use the pinned [Hi3R-VLA LeRobot v2.1 RoboTwin export](https://huggingface.co/datasets/cshizhe/hi3r_robot_rgbd_data/tree/8db2b3db3c44b748a728f202b73cc305c74c657a/robotwin2). The custom layout includes 28-dimensional state/action arrays, calibrated `observation.camera_intrinsics.head`, `observation.camera_from_world.head` and a depth video with scale/shift metadata. The default XPolicyLab LeRobot conversion alone cannot supply this layout. The core extractor reads RGB24 and the upstream depth-video format directly from the public export. It does not decode XPolicyLab image bits.

```bash
# bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num]
bash process_data.sh RoboTwin refit aloha_agilex joint 50
```

This prepares 50 clean demonstrations for each of 50 tasks under `data/RoboTwin-refit-aloha_agilex-joint/`. It verifies all archive digests before fitting.

## Training

```bash
# bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>
bash train.sh RoboTwin refit aloha_agilex joint 0 0
```

Post-training fits and calibrates dictionaries on CPU. The GPU argument is retained for compatibility. The seed names the run. The original Hi3R-VLA model remains frozen. The example writes `checkpoints/RoboTwin-refit-aloha_agilex-joint-0/` and obtains the upstream checkpoint. Keep this run separate from the evaluation bundle.

## Evaluation

To evaluate the [published v11 checkpoint](https://huggingface.co/SuhangXia/GW-HVLA-Preview/tree/97e48ca537170a1cdfe48506c350413c0f3049d8), skip data processing and training. Run the following commands from the adapter directory in the `gw-hvla` environment. The example assumes a separate simulator environment named `robotwin`. Environment arguments can also be absolute directories with `bin/python`.

```bash
bash download.sh --revision 97e48ca537170a1cdfe48506c350413c0f3049d8
bash download.sh --verify
# bash eval.sh <bench> <task> <ckpt> <env_cfg> <action> <seed> <policy_gpu> <env_gpu> <policy_env> <env_env>
args=(RoboTwin lift_pot gw-hvla-v11 aloha_agilex joint 0 0 0 gw-hvla robotwin)
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=0 bash eval.sh "${args[@]}"
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh "${args[@]}"

options="$(mktemp)"
printf '%s\n' --task_config demo_clean --test_num 1 > "$options"
EVAL_ENV_TYPE=sim ROBOTWIN_EVAL_ARGS_FILE="$options" bash eval.sh "${args[@]}"
```

Choose the assigned device IDs on a managed machine. For a full evaluation run each task once per configuration with `--test_num 100`. Use `demo_clean` and `demo_randomized`, retaining the corresponding seen and unseen instructions. Each process serves a single task. The adapter uses the reference `deploy.py` for debug. In sim, `sim.py` calls the official serial driver directly and creates a temporary copy of the task config with depth on and video off. Expert checking stays enabled at 30 Hz. It keeps the benchmark's episode and scoring logic.

## Model Assets

The download script installs 50 motion dictionaries from [GW-HVLA-Preview](https://huggingface.co/SuhangXia/GW-HVLA-Preview) under `checkpoints/gw-hvla-v11/weights/`. It fetches the frozen backbone, processor and tokenizer directly from [Hi3R-VLA](https://huggingface.co/cshizhe/hi3r_vla/tree/9b841a0d88a44d9ce64c5b94399590432d0bcedc/robotwin2). Run `bash download.sh --verify` to check the SHA-256 hashes of the 50 dictionaries and six upstream files.

If you already have the dictionaries, replace `--revision …` with `--bundle /path/to/bundle`, pointing to the directory that contains `weights/`. If you already assembled the full checkpoint, pass its absolute path as the third argument to `eval.sh`.

## Notes

This adapter follows the [XPolicyLab Apache-2.0 license](../../LICENSE). It adapts the [demo policy](../demo_policy/) for GW-HVLA-Preview. The deployment loop is unchanged. The configuration selects this policy and the evaluation scripts adapt environment setup, client routing and server cleanup. The [upstream model](https://huggingface.co/cshizhe/hi3r_vla), data and separately supplied motion dictionaries have their own terms.

The server consumes RGB arrays without channel swaps. Three cameras supply calibrated RGB and millimetre depth. The controller also uses joint state, grippers, end-effector poses and the instruction. It produces 16-step chunks using the shared joint schema. Standard TestEnv has all-zero depth, so debug uses a synthetic 2,250 mm plane with the received RGB arrays and scaled intrinsics. Simulation uses the observed depth unchanged. Debug outputs measure interface compatibility only.

We evaluated the frozen v11 policy with the [RoboTwin serial evaluator](https://github.com/RoboTwin-Platform/RoboTwin/blob/11702113eb0ef07d57222e2de88770d020b925c5/scripts/eval_policy_xpolicylab.py), our wrapper and an earlier XPolicyLab WebSocket implementation. This evaluation predates this adapter. Using the final complete run for each task and split gives **93.86%** (9,386 / 10,000). Using the first complete run gives **93.81%**. The technical report documents the nine reruns and prior seed overlap.

<p>
  <a href="https://github.com/SuhangXia"><img src="https://avatars.githubusercontent.com/u/153343006?s=96" width="40" height="40" alt="Suhang Xia"></a>
  <a href="https://github.com/zehong-li"><img src="https://avatars.githubusercontent.com/u/157207302?s=96" width="40" height="40" alt="Zehong Li"></a>
</p>

[Suhang Xia](https://github.com/SuhangXia) and [Zehong Li](https://github.com/zehong-li) contributed equally as co-first authors.

**Technical contact** · [Suhang Xia](https://github.com/SuhangXia) · [xiasuhang.leo@foxmail.com](mailto:xiasuhang.leo@foxmail.com)
