# SWAM: RoboTwin EEF post-training and evaluation

**Contributor:** SWAM team | **Paper:** SWAM: Scaling World Action Models with Cross-Modal Alignment | **arXiv:** [2611.12870](https://arxiv.org/abs/2611.12870) | **Original code:** [shaaaaron/SWAM](https://github.com/shaaaaron/SWAM)

Post-train from the public SWAM pretrain weights or evaluate the released **12k
checkpoint**. Supports Aloha-AgileX, absolute 16D EEF actions (`ee`) and one
environment per server.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Start with this checkout at `$ROBOTWIN_ROOT/XPolicyLab`. Run all commands from
`policy/SWAM` and use absolute paths. To reuse a clean pinned checkout, set
`SWAM_ROOT` to its `dreamzero/` directory before running the script.
```bash
export ROBOTWIN_ROOT=/path/to/RoboTwin
cd "$ROBOTWIN_ROOT/XPolicyLab/policy/SWAM"
bash install.sh --source-only
export SWAM_ROOT="${SWAM_ROOT:-$PWD/upstream/dreamzero}"
```

Follow [SWAM setup](https://github.com/shaaaaron/SWAM/blob/7d5bc85ec086b9a7fc4bfe407b2c7e0ea1606dbc/docs/SETUP.md#1-training-environment)
from `$SWAM_ROOT/..` (Linux, Python 3.11.14, FFmpeg with AV1). Evaluation also
requires a separate [RoboTwin installation](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)
and assets. Return to `policy/SWAM`:

```bash
export POLICY_ENV=/path/to/swam-env
export ROBOTWIN_ENV=/path/to/robotwin-env
PYTHON_BIN="$POLICY_ENV/bin/python" bash install.sh
# Evaluation only:
PYTHON_BIN="$ROBOTWIN_ENV/bin/python" bash install.sh
```

`install.sh` installs adapter dependencies and checks the WebSocket server import;
it does not install the model/simulator stack or assets. It uses normal pip resolution,
which may change installed versions. Complete RoboTwin's asset/path setup and provide
its sibling `env_cfg/` directory before evaluation. OpenCV and FFmpeg must be available.

## Model Assets

Public checkpoint: [FreDERicia/SWAM posttrain](https://huggingface.co/FreDERicia/SWAM/tree/ac5032420608a426176ed8de5568f7c79ad322c8/posttrain).
The download script pins this revision, including `experiment_cfg/conf.yaml`.
Reuse existing files; otherwise download the checkpoint and base components:
```bash
export PATH="$POLICY_ENV/bin:$PATH"
# Choose the stage(s) needed:
bash download_checkpoint.sh /path/to/models/SWAM pretrain
bash download_checkpoint.sh /path/to/models/SWAM posttrain
hf download Wan-AI/Wan2.2-TI2V-5B \
  --local-dir /path/to/models/Wan2.2-TI2V-5B
hf download google/umt5-xxl --include '*token*' '*.json' 'spiece.model' \
  --local-dir /path/to/models/umt5-xxl
hf download Wan-AI/Wan2.1-I2V-14B-480P \
  models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth \
  --local-dir /path/to/models/Wan2.1-I2V-14B-480P
```

These commands require `huggingface_hub` and the `hf` CLI in the model environment.
Wan2.2 supplies the VAE and UMT5 text encoder; the Wan2.1 file is the CLIP image encoder.
Set the first path for training, the second for evaluation, and the remaining three for both:
```bash
export SWAM_PRETRAIN_PATH=/path/to/models/SWAM/pretrain
export SWAM_MODEL_PATH=/path/to/models/SWAM/posttrain
export SWAM_WAN_PATH=/path/to/models/Wan2.2-TI2V-5B
export SWAM_TOKENIZER_PATH=/path/to/models/umt5-xxl
export SWAM_IMAGE_ENCODER_PATH=/path/to/models/Wan2.1-I2V-14B-480P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth
```

The adapter overrides component paths in memory using the upstream loader.
It reads the checkpoint directly without rewriting files or creating symlink directories.
A complete existing local 12k checkpoint can be used with the same path settings.

## Data Processing

Use the [SWAM-Posttrain release](https://huggingface.co/datasets/FreDERicia/SWAM-Posttrain/tree/38a0cca07253dd64cb5a27dc29448f4c71dadbff)
instead of the default joint-space export. It uses LeRobot v2.1 keys with **16D
absolute EEF** state and action values, three RGB views and one directory per
task. The loader reads `meta/tasks_v1.jsonl` and the supplied exclusion lists
(2,500 clean episodes across 50 tasks, 2,484 eligible). No HDF5 conversion is needed.

```bash
export SWAM_DATA_ROOT="$PWD/data/lerobot_robotwin_eef_clean_50"
bash process_data.sh RoboTwin swam aloha_agilex ee
```

The script downloads and extracts the pinned dataset only if the root is absent.
Set it to an existing extracted dataset to validate it in place. The checkpoint
label is accepted for CLI compatibility; all runs share the same dataset.
Evaluation alone needs no training data.

## Training

The released recipe uses DMuon, 2 nodes with 8 GPUs each, micro batch 8,
global batch 128, seed 42 and 12,000 steps. Use identical absolute paths on
each node, including the shared checkout and output directory. Check the assets
and resolve the upstream Hydra config without starting Ray or training:

```bash
bash train.sh RoboTwin swam aloha_agilex ee 42 0,1,2,3,4,5,6,7 --check
```

Use a **dedicated** Ray cluster. Activate the model environment on each node,
set the same paths as above and replace the head IP below. The GPU list in
`train.sh` must match the GPUs exposed when Ray starts on each node.

```bash
export HEAD_IP=10.0.0.1
export RAY_ADDRESS="$HEAD_IP:6379"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONPATH="$SWAM_ROOT:$SWAM_ROOT/../dmuon:$SWAM_ROOT/..:${PYTHONPATH:-}"
# Head only:
ray start --head --node-ip-address="$HEAD_IP" --port=6379 --num-gpus=8
# Second node only:
ray start --address="$RAY_ADDRESS" --num-gpus=8
# Once both nodes have joined, on the head only:
bash train.sh RoboTwin swam aloha_agilex ee 42 0,1,2,3,4,5,6,7
```

The driver calls SWAM's `train_vla_sft.py` and exports the final checkpoint
with its native converter. It does not manage the Ray lifecycle. Use a fresh
run label; `SWAM_NNODES`, `MICRO_BATCH_SIZE`, `GLOBAL_BATCH_SIZE` and `MAX_STEPS`
override the defaults. Multi-node runs require dedicated 8-GPU nodes.
For a single node, pass ascending physical GPU IDs; the driver pins RLinf
workers to those IDs explicitly.
For this example, set `SWAM_MODEL_PATH=$PWD/checkpoints/RoboTwin-swam-aloha_agilex-ee-42`
to evaluate the export. Raw training logs and weights remain in `checkpoints/training/`.

## Evaluation

Run from `policy/SWAM` after the setup above:
```bash
export ROBOTWIN_TASK_CONFIG=demo_clean
export ROBOTWIN_TEST_NUM=1
bash eval.sh RoboTwin adjust_bottle swam-posttrain aloha_agilex ee 0 0 0 "$POLICY_ENV" "$ROBOTWIN_ENV"
```

Use `demo_randomized` for randomized scenes. `ROBOTWIN_TEST_NUM` defaults to 100;
`1` is a smoke test. Each invocation evaluates one task. The three zeros are the
seed, policy GPU ID and simulator GPU ID; both processes may use the same GPU.
The client uses RoboTwin's official evaluation entry and success criteria;
results are saved under `$ROBOTWIN_ROOT/eval_result/`.

Optional interface checks without simulation:
```bash
EVAL_ENV_TYPE=debug bash eval.sh RoboTwin adjust_bottle swam-posttrain aloha_agilex ee 0 0 0 "$POLICY_ENV" "$ROBOTWIN_ENV"
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboTwin adjust_bottle swam-posttrain aloha_agilex ee 0 0 0 "$POLICY_ENV" "$ROBOTWIN_ENV"
```

Cold loading and startup warmup can take several minutes; the launcher waits up to
1200 seconds for readiness. Keep one evaluation client per server. Check logs and
result files for rollout errors; process exit code alone does not establish success.

## Configuration and validation

`deploy.yml` supports `swam_root`, `model_path`, `wan_path`, `tokenizer_path` and
`image_encoder_path`, corresponding to the `SWAM_*` environment variables above.
Explicit configuration values take precedence over environment variables.

- Fixed checkpoint settings: `action_dim=16`, `action_horizon=48`, `video_history=8`.
- Each arm uses `[x,y,z,qw,qx,qy,qz,gripper]`, left then right; absolute EEF targets.
- First inference uses one frame; continuation uses eight frames at stride six.
- `eval_batch=false`. Joint control, RoboDojo and real hardware are outside this adapter's scope.
- The simulator robot is selected by `embodiment: [aloha-agilex]` in the task config.
  `arx_x5` is also accepted as an action-profile alias, not as a tested simulator robot.
- Tested hardware: **one 48 GB RTX 4090**. Policy inference exceeded 24 GB;
  a standard 24 GB 4090 has not been validated.

Tested source versions (not mandatory leaderboard revisions):

| Source | Commit |
|---|---|
| SWAM | `7d5bc85ec086b9a7fc4bfe407b2c7e0ea1606dbc` |
| RoboTwin | `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` |
| XPolicyLab base, plus this adapter | `4a9e3afd73b86a48c5db076f5cf9dbfbef1a180e` |

The tested XPolicyLab base includes the EEF helpers required here; RoboTwin's
pinned submodule is older. Model environment: Python 3.11 / PyTorch 2.6.0.
Simulator: Python 3.10 / PyTorch 2.4.1 / SAPIEN 3.0.0b1 / mplib 0.2.1 /
cuRobo 0.7.8 (`d64c4b005459db10c5dd867d8b30a87d5bda9bdb`).
Existing environments passed integration smoke tests; fresh installation steps were
statically checked. On 2026-11-28, direct loading of the original local 12k checkpoint
passed GPU evaluation on `adjust_bottle`: clean 2/2, randomized 2/2.
The same server handled all four episodes, including startup warmup, continuation
and episode resets. The training entry was checked through configuration resolution
and a CPU data batch. A single-node smoke test on eight 48 GB RTX 4090s
completed one optimizer step and exported seven BF16 evaluation shards.
Four such GPUs ran out of memory during backward at micro batch 1 (global
batch 128 and 4). To repeat the smoke test on a dedicated eight-GPU Ray head
without a second node:

```bash
SWAM_NNODES=1 MICRO_BATCH_SIZE=1 GLOBAL_BATCH_SIZE=8 MAX_STEPS=1 \
    bash train.sh RoboTwin smoke8 aloha_agilex ee 42 0,1,2,3,4,5,6,7
```

## Paper results

For official RoboTwin entries, see the [RoboTwin leaderboard](https://robotwin-platform.github.io/leaderboard).

[Per-task success rates](results.csv) from the SWAM paper, 100 trials per
task and setting across 50 tasks. These are author-reported results, separate
from the adapter smoke tests and any independent leaderboard evaluation.

| Easy (clean) | Hard (randomized) | Mean |
|---:|---:|---:|
| 89.04% | 63.72% | 76.38% |
