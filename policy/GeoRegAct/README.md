# GeoRegAct

**Contributor:** [HangHang04](https://github.com/HangHang04) | **Paper:** Geometry-prior Regional Action Forecaster | **arXiv:** Not available | **Original code:** [GeoRegAct sources](https://huggingface.co/hanghang04/GeoRegAct/tree/a1c0422925a1156fb02347ca5395b062391d90c6/SLA)

GeoRegAct builds on [SLA](https://github.com/OpenHelix-Team/Spatial-Forcing) and openpi. It combines geometry supervision during training with quantized visual features pooled by eight learned queries and injected into the action expert. This adapter targets RoboDojo Real dual-arm end-effector control and uses an external runtime with the original configuration name `train_robodojo_real_slavae`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

From `policy/GeoRegAct` on Linux, use Bash, Conda, Git and Python 3.11. Place XPolicyLab beside the benchmark's `env_cfg/` directory, including `arx_x5.yml` and `robot/_robot_info.json`. The example uses one Conda environment for both sides of the debug run. Keep the downloaded files outside the checkout.

The example pins checkpoint 49999 and its matching training and inference source. The public Hugging Face snapshot is available without signing in.

```bash
# bash download.sh DEST [HF_REVISION] && bash install.sh
conda create -y -n georegact python=3.11
conda activate georegact
python -m pip install uv huggingface_hub
export ASSETS="$HOME/models/GeoRegAct"
export SLA_ROOT="$ASSETS/SLA"
bash download.sh "$ASSETS" a1c0422925a1156fb02347ca5395b062391d90c6
bash install.sh
source runtime.sh
```

Use a fresh directory and a specific Hub commit for repeatable installs. The downloader verifies source and weight SHA-256 digests before installation. Set `GEOREGACT_REPO` for a mirror. To verify a local copy without downloading, run `bash download.sh "$ASSETS" --verify-only`. Restore `ASSETS` and `SLA_ROOT` and source `runtime.sh` in each new shell. The tokenizer is fetched separately from `gs://big_vision/paligemma_tokenizer.model` on first use. For offline evaluation, prepopulate `~/.cache/openpi/big_vision/paligemma_tokenizer.model`.

## Data Processing

Skip this section and Training for inference. Use a prepared LeRobot v2.1 export with `meta/info.json` directly under the dataset root or under each `<task>/<robot>/`. The [official converter](../../scripts/transform_lerobot_v21_format.py) exports joint values. For this model, build `observation.state` and `action` from the recorded end-effector poses and gripper values instead. For each frame, use `pack_robot_state(trajectory, "ee", dims, source_type="dataset", state_type=key)` from `XPolicyLab.utils.process_data` on the trajectory for each `key` in `("state", "action")`, then index the frame. Declare both feature shapes as `[16]`. Each arm contributes `[x, y, z, qw, qx, qy, qz, gripper]`, left arm first. Joint-only recordings need a separate calibrated pose conversion.

Keep the v2.1 task mapping and `task_index` for prompts. Store RGB streams as `observation.images.cam_high` (head), `observation.images.cam_left_wrist` and `observation.images.cam_right_wrist`. Use the shared image helpers for XPolicyLab recordings. The wrapper checks metadata and computes normalization statistics in `$SLA_ROOT/assets/train_robodojo_real_slavae/`. It does not convert raw recordings or modify the evaluation checkpoint.

```bash
# bash process_data.sh RoboDojo_real RUN ENV_CFG ee
export ROBODOJO_REAL_DATASET="$HOME/Datasets/robodojo_real_v21"
bash process_data.sh RoboDojo_real georegact arx_x5 ee
```

## Training

Use the dataset and statistics above. Download the initialization and geometry teacher separately. Keep `dinov2/dinov2_vitl14_reg4_pretrain.pth` under `$SLA_ROOT/checkpoints` and `OmniVGGT.safetensors` under `$OMNIVGGT_CHECKPOINT`. The example sets a 50,000-step budget on four GPUs with batch size 32, four accumulation steps and the configuration's 30,000-step learning rate decay. It is a training example, not a verified reconstruction of the checkpoint's run history.

```bash
# bash train.sh RoboDojo_real RUN ENV_CFG ee SEED GPU_IDS
hf download haofuly/SLA_base --local-dir "$ASSETS/SLA_base"
hf download haofuly/SLA_training_component --local-dir "$SLA_ROOT/checkpoints"
export SLA_BASE_CHECKPOINT="$ASSETS/SLA_base/params"
export OMNIVGGT_CHECKPOINT="$SLA_ROOT/checkpoints/omnivggt"
export TRAIN_STEPS=50000
WANDB_MODE=disabled bash train.sh RoboDojo_real georegact arx_x5 ee 0 0,1,2,3
```

Training uses `scripts/train_align.py` from the downloaded source. New runs write under `$SLA_ROOT/checkpoints/train_robodojo_real_slavae/`. The release contains inference parameters and matching statistics, without optimizer state.

## Evaluation

The intended RoboDojo Real setup uses the same checkpoint directory, normalization statistics, and inference code for ARX X5, Piper, and Piper X. Only the benchmark's environment key and task argument change. The policy receives a language instruction, three RGB views and a dual-arm end-effector state. It predicts a 50-step chunk. Batches are processed sequentially in active-environment order.

The following is a CPU interface check using the benchmark's `arx_x5` metadata. Run it from `policy/GeoRegAct` in the environment prepared above. Pass the absolute checkpoint directory containing `params/` and `assets/`.

```bash
# bash eval.sh BENCH TASK CHECKPOINT ENV_CFG ee SEED POLICY_GPU ENV_GPU POLICY_ENV CLIENT_ENV
export EVAL_ENV_TYPE=debug
for encoded in 0 1; do
    DEBUG_OBS_ENCODED="$encoded" JAX_PLATFORMS=cpu bash eval.sh \
        RoboDojo_real make_bread "$ASSETS/49999" arx_x5 ee 0 -1 -1 georegact georegact || exit 1
done
```

For the other two debug cases, substitute the task label and environment key below. The runtime looks up `env_cfg/<key>.yml` and `env_cfg/robot/_robot_info.json` next to the checkout. The XPolicyLab dimension table alone does not supply these files.

| Robot | Debug task label | Environment key | Metadata used in our CPU checks |
| --- | --- | --- | --- |
| ARX X5 | `make_bread` | `arx_x5` | Benchmark configuration for `dual_x5` |
| Piper | `stack_bowls` | `piper` | Local test fixture from XPolicyLab dimensions |
| Piper X | `cap_pen` | `piper_x` | Local test fixture from XPolicyLab dimensions |

For Piper and Piper X we used isolated debug metadata. Each fixture set `config.robot` to its environment key and copied the matching entry from `utils/robot/_robot_info.json` into the test workspace's robot table. All three entries specify two six-joint arms and a scalar gripper per arm. These fixtures provide dimensions only. Do not use them for deployment. Use the evaluation team's environment keys, camera mappings and calibration for hardware.

## Notes

The debug client uses synthetic images, a placeholder instruction and synthetic states. Task labels select no real scene in debug mode. Expect 10 episodes of 20 steps per image mode, followed by `[MAIN] eval finished`. Check the logs for errors. In `deploy.yml`, `ws_ping_interval_s` is 50 seconds and `ws_ping_timeout_s` is 120 seconds.

The checkpoint's real-world transform expects arm-local positions in metres, scalar-first quaternions, parallel arm bases 0.600 m apart and gripper values in [0, 1]. Verify those assumptions per robot before deployment. Debug checks do not establish training coverage, task success, or hardware compatibility.
