# VLA-Delta-0.5-Preview

**Contributor:** Metaphy.AI | **Paper:** VLA-∆ | **arXiv:** [2610.21306](https://arxiv.org/abs/2610.21306) | **Original code:** See this adapter

VLA-Delta-0.5-Preview is a vision-language-action (VLA) policy for bimanual manipulation. It uses the visual memory module from [Rex-M1-preview](../Rex_M1_preview/README.md) to incorporate past head-camera observations into action prediction. The [adapted VLA-∆ training pipeline](TRAINING.md) consists of three pretraining stages followed by full-parameter fine-tuning on downstream tasks. The evaluation adapter uses end-effector control for two ARX5 arms in the RoboDojo simulator.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

From a RoboDojo workspace containing this XPolicyLab checkout:

    cd XPolicyLab/policy/VLA_Delta_Preview
    bash install.sh
    conda activate vla_delta_preview

Set VLA_DELTA_CONDA_ENV to override the policy environment name. The evaluation client uses an installed RoboDojo environment. Model initialization resolves the Qwen3-VL-4B-Instruct architecture configuration via Hugging Face; offline environments must pre-cache that configuration as well as the processor files. No external model weights are needed at inference.

The installer adds PyAV and the ModelScope CLI to the policy environment.
For offline training and inference, set `VLA_DELTA_PROCESSOR_PATH` to a local Qwen3-VL-4B-Instruct
directory containing the eight files in [processor.sha256](processor.sha256).
The loader verifies each file against Qwen revision
`ebb281ec70b05090aa6165b016eac8ec08e71b17`. The [inference environment](evidence/runtime.txt)
records package versions on Python 3.12.16, CUDA 12.8 and RTX PRO 6000 Blackwell.
Build FlashAttention with the matching CUDA toolkit, PyTorch and a C++ compiler.

### Training base model

The training entry point defaults to [Xiaomi-Robotics-1-5B](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B).
Download its pinned `model_states.pt` and verify the SHA-256 digest with the following command.

    bash download_base.sh

The Rex-M1-preview adapter provides the XR1 implementation. Training from
`model_states.pt` uses the [bundled configuration](training/default_inference.json)
with the same normalization statistics as the published ModelScope checkpoint. See the [four-stage training recipe](TRAINING.md#checkpoint-provenance) for the training setup. Download the published files with
`bash download_checkpoint.sh`.

## Data Processing

For Stage 4, set `RAW` to the absolute path of the HDF5 input
directory and use a fresh data directory. This command converts all
tasks with the Rex-M1-preview converter and builds history thumbnails.

    RAW_DATA_ROOT="$RAW" bash process_data.sh RoboDojo delta arx_x5 ee

The optional fifth argument limits episodes per task for conversion tests.
For Stage 4, omit the limit and use the full conversion.

For Stages 1–3, use an [audited training bundle](TRAINING.md#inputs). The full training example below prepares `anchors.jsonl` once. The [smoke test](TRAINING.md#run) uses a separate `anchors_smoke.jsonl`.

## Training

**Pretraining (Stages 1–3)** begins with autoregressive prediction of text and discrete actions, followed by Slot warm-up and joint training. Stage 3 updates the full policy and the auxiliary heads.

**Downstream fine-tuning (Stage 4)** updates the full policy using only the action loss. Pass the [converted dataset](TRAINING.md#run) separately with `--downstream`. Gradients flow through the action expert, language model and vision encoder.

The [training recipe](TRAINING.md#training-stages) uses pooled observation features.
All four stages target 512 examples per optimizer update (32 GPUs × 16 examples).
See [launch options](TRAINING.md#run) for four 8-GPU nodes or fewer GPUs with
gradient accumulation.

Run Stage 4 alone from the default base with seed 0 on GPU 0. This single-GPU
example accumulates 32 batches of 16 per update.
The positional interface writes to `checkpoints/RoboDojo-delta-arx_x5-ee-0`.

    bash train.sh RoboDojo delta arx_x5 ee 0 0

Use a comma-separated GPU list for distributed training. To run all stages on one 32-GPU node,
set `BUNDLE` as described in [TRAINING.md](TRAINING.md#inputs).

    bash process_data.sh "$BUNDLE" anchors.jsonl
    bash train.sh --data "$BUNDLE/source/data" --annotations anchors.jsonl \
        --downstream "$PWD/data/RoboDojo-delta-arx_x5-ee" --output runs/full

## Evaluation

    bash eval.sh <bench> <task> <checkpoint> <robot> <action> <seed> <policy_gpu> <env_gpu> <policy_env> <eval_env>

For example:

    bash download_checkpoint.sh
    EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls "$PWD/checkpoints/VLA-Delta-0.5-Preview-Robodojo" arx_x5 ee 0 0 0 vla_delta_preview RoboDojo

Set DEBUG_OBS_ENCODED=1 for the encoded observation smoke test; use EVAL_ENV_TYPE=sim for the simulator run. Debug mode tests the interface, not task success.

**Unified action postprocessing（动作统一后处理过程）**

After validating the action chunk, the
deployment loop uses the latest wrist pose at each step to adjust only gripper
commands. It holds a detected grasp closed during transport and restores model
commands on opening intent or a sustained descent stall. Each arm and environment
has independent state. The same thresholds apply to all tasks. This step runs
inside the loop because future wrist observations are unavailable at prediction time.

The sixth argument selects the layout seed. Policy sampling defaults to that
seed. Set `VLA_DELTA_POLICY_SEED` to fix sampling separately. Each environment
has its own generator initialized with the same seed at reset. For a paired
comparison, keep both seeds and the checkpoint fixed and run with
`VLA_DELTA_POSTPROCESS=1` (default) and `VLA_DELTA_POSTPROCESS=0`. Result labels
record both settings. Passing an absolute checkpoint path preserves the load
path and uses a filename-safe label for output.

## Model Assets

See [local simulation results](LOCAL_RESULTS.md) for
the per-task scores.
[Checkpoint provenance](TRAINING.md#checkpoint-provenance) describes the
training output and the scope of the evaluation.

Use `modelscope-hub==0.7.3` and run `bash download_checkpoint.sh` in this directory. The script retrieves and checks the two files at the repository root on [ModelScope](https://www.modelscope.cn/models/hahacjx/VLA-Delta-0.5-Preview). Place model.pt and inference.json together under checkpoints/VLA-Delta-0.5-Preview-Robodojo/ or pass their directory as the checkpoint argument. model.pt is a complete model state dict and does not require a separate base or adapter. inference.json contains the model constructor arguments, normalization statistics and history settings. The exact download commands and file digests are supplied with the evaluation PR.

## Configuration

- model_dir: optional explicit checkpoint directory; overrides the checkpoint argument.
- action_length: leading actions to execute per prediction (15 by default).
- image_factor / image_max_pixels: current-frame resize settings.
- vlm_processor_path: processor repository ID or local path. Set VLA_DELTA_PROCESSOR_PATH to use a locally cached processor.
- default_prompt: fallback when the environment provides no instruction.
- eval_batch: enable the standard XPolicyLab batch loop.
