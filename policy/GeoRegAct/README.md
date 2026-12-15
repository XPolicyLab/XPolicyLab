# GeoRegAct

**Contributor:** [HangHang04](https://github.com/HangHang04) | **Paper:** — | **arXiv:** — | **Original code:** [GeoRegAct](https://huggingface.co/hanghang04/GeoRegAct/tree/a1c0422925a1156fb02347ca5395b062391d90c6/SLA)

GeoRegAct (Geometry-prior Regional Action Forecaster) is a dual-arm vision-language-action policy built on [SLA](https://github.com/OpenHelix-Team/Spatial-Forcing) and openpi's π0.5. We use a geometry teacher during training. At inference, eight learned queries pool quantized features from the head and wrist cameras, and the [action expert](https://huggingface.co/hanghang04/GeoRegAct/blob/a1c0422925a1156fb02347ca5395b062391d90c6/SLA/src/openpi/models/pi0_align.py) adds the result to its hidden states.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Run all commands from `policy/GeoRegAct` on Linux with Bash, Git and Conda. For the ARX X5 example, the benchmark directory should contain `XPolicyLab/`, `env_cfg/arx_x5.yml` and `env_cfg/robot/_robot_info.json`.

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

The [release](https://huggingface.co/hanghang04/GeoRegAct/tree/a1c0422925a1156fb02347ca5395b062391d90c6) includes the model source in `$SLA_ROOT`, the parameters in `$ASSETS/49999/params` and their normalization statistics in `$ASSETS/49999/assets`. The script checks both SHA-256 manifests. To check an existing copy, run `bash download.sh "$ASSETS" --verify-only`.

On first use, openpi fetches `gs://big_vision/paligemma_tokenizer.model`. For offline inference, cache it at `~/.cache/openpi/big_vision/paligemma_tokenizer.model` beforehand.

**To run checkpoint `49999`, go straight to [Evaluation](#evaluation).** The next two sections cover training.

## Data Processing

Prepare the Real recordings as LeRobot v2.1 datasets. Point `ROBODOJO_REAL_DATASET` at a single dataset containing `meta/info.json` or a directory containing `<task>/<robot>/meta/info.json` for each task and robot.

The [standard converter](../../scripts/transform_lerobot_v21_format.py) exports joints. GeoRegAct uses end-effector poses. For recordings with pose data, adapt the converter as follows.

- Build `observation.state` and `action` with `pack_robot_state(trajectory, "ee", dims, source_type="dataset", state_type=key)` from `XPolicyLab.utils.process_data`. Use `key="state"` and `key="action"` respectively, then index by frame. Joint-only recordings require calibrated pose conversion.
- Store both features as 16 values per frame, left arm first. Each arm contributes `[x, y, z, qw, qx, qy, qz, gripper]`.
- Use the XPolicyLab image helpers for RGB data. Store the head and wrist views under `observation.images.cam_high`, `observation.images.cam_left_wrist` and `observation.images.cam_right_wrist`. Keep the task mapping and `task_index` for language prompts.

```bash
# bash process_data.sh RoboDojo_real RUN ENV_CFG ee
export ROBODOJO_REAL_DATASET="$HOME/Datasets/robodojo_real_v21"
bash process_data.sh RoboDojo_real georegact arx_x5 ee
```

`process_data.sh` checks the prepared metadata and [computes normalization statistics](https://huggingface.co/hanghang04/GeoRegAct/blob/a1c0422925a1156fb02347ca5395b062391d90c6/SLA/scripts/compute_norm_stats.py) in `$SLA_ROOT/assets/train_robodojo_real_slavae/`. It leaves the downloaded checkpoint untouched.

## Training

We trained one policy on all 18 RoboDojo Real tasks for 50,000 steps on four GPUs. We used seed 42 and accumulated gradients over four global batches of 32 for an effective batch size of 128. The [learning-rate schedule](https://huggingface.co/hanghang04/GeoRegAct/blob/a1c0422925a1156fb02347ca5395b062391d90c6/SLA/src/openpi/external_config/train_robodojo_real_slavae.py) uses `decay_steps=30000`. The [trainer](https://huggingface.co/hanghang04/GeoRegAct/blob/a1c0422925a1156fb02347ca5395b062391d90c6/SLA/scripts/train_align.py) counts from zero, so the final checkpoint is `49999`.

```bash
# bash train.sh RoboDojo_real RUN ENV_CFG ee SEED GPU_IDS
hf download haofuly/SLA_base --local-dir "$ASSETS/SLA_base"
hf download haofuly/SLA_training_component --local-dir "$SLA_ROOT/checkpoints"
export SLA_BASE_CHECKPOINT="$ASSETS/SLA_base/params"
export OMNIVGGT_CHECKPOINT="$SLA_ROOT/checkpoints/omnivggt"
export TRAIN_STEPS=50000
WANDB_MODE=offline bash train.sh RoboDojo_real georegact arx_x5 ee 42 0,1,2,3
```

The component download provides `dinov2/dinov2_vitl14_reg4_pretrain.pth` and `omnivggt/OmniVGGT.safetensors` under `$SLA_ROOT/checkpoints`. For a nested dataset, the [loader](https://huggingface.co/hanghang04/GeoRegAct/blob/a1c0422925a1156fb02347ca5395b062391d90c6/SLA/src/openpi/training/data_loader.py) reads all directories matching `$ROBODOJO_REAL_DATASET/*/*`. The `arx_x5` argument to [train.sh](train.sh) labels the run without filtering the data.

New runs write to `$SLA_ROOT/checkpoints/train_robodojo_real_slavae/`. The public checkpoint contains inference parameters and normalization statistics only.

## Evaluation

ARX X5, Piper and Piper X share checkpoint `49999`, its normalization statistics and the same inference code. The policy takes an instruction, three RGB views and the dual-arm state. It predicts 50 steps of end-effector actions per request. Batched requests run sequentially in active-environment order.

### Real policy server

The evaluator supplies the Real client and calibrated robot configuration. This example starts the policy server on GPU 0 for a client on the same machine. Use the task, robot key, seed and port assigned by the evaluator.

```bash
conda activate georegact
export ASSETS="$HOME/models/GeoRegAct"
export SLA_ROOT="$ASSETS/SLA"
source runtime.sh
# bash setup_eval_policy_server.sh BENCH TASK CHECKPOINT ENV_CFG ACTION SEED GPU ENV PORT HOST
bash setup_eval_policy_server.sh RoboDojo_real make_bread "$ASSETS/49999" \
    arx_x5 ee 0 0 georegact 8000 127.0.0.1
```

For a remote client, follow the [split-machine setup](../../README.md). Use the public XPolicyLab client for the debug check below.

### CPU interface check

Run this check independently of the server example. `eval.sh` starts its own server. Pass the absolute path to the checkpoint directory containing `params/` and `assets/`.

```bash
# bash eval.sh BENCH TASK CHECKPOINT ENV_CFG ee SEED POLICY_GPU ENV_GPU POLICY_ENV CLIENT_ENV
conda activate georegact
export ASSETS="$HOME/models/GeoRegAct"
export SLA_ROOT="$ASSETS/SLA"
source runtime.sh
export EVAL_ENV_TYPE=debug
for encoded in 0 1; do
    DEBUG_OBS_ENCODED="$encoded" JAX_PLATFORMS=cpu bash eval.sh \
        RoboDojo_real make_bread "$ASSETS/49999" arx_x5 ee 0 -1 -1 georegact georegact || exit 1
done
```

We ran the XPolicyLab debug client with checkpoint `49999` and synthetic inputs. Each run completed 10 episodes of 20 steps. All six runs reached `[MAIN] eval finished` (1,200 steps total). This checks image transport, inference and action formatting. The client uses task names as labels and does not measure task success.

| Robot key | Task label | Plain RGB | Encoded RGB | Metadata |
| --- | --- | ---: | ---: | --- |
| `arx_x5` | `make_bread` | 200 steps | 200 steps | Benchmark `dual_x5` configuration |
| `piper` | `stack_bowls` | 200 steps | 200 steps | Local dimensions only |
| `piper_x` | `cap_pen` | 200 steps | 200 steps | Local dimensions only |

To repeat the Piper checks, use the corresponding task and robot key above. In a separate debug workspace, set `config.robot` in `env_cfg/<key>.yml` to the robot key and copy the corresponding entry from `XPolicyLab/utils/robot/_robot_info.json` into `env_cfg/robot/_robot_info.json`. These entries specify two six-joint arms and one gripper value per arm. Use them for interface tests only.

## Notes

Before hardware evaluation, verify the camera mappings and calibration for each robot. The policy expects arm-local positions in metres, parallel arm bases 0.600 m apart, scalar-first quaternions and gripper values in [0, 1].

The WebSocket ping interval and timeout in `deploy.yml` are 50 and 120 seconds respectively.
