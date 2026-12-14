# VLA-∆-0.5-Preview

**Contributor:** See submission PR | **Paper:** Not provided | **arXiv:** Not provided | **Original code:** See this adapter

VLA-∆-0.5-Preview is a vision-language-action policy for bimanual manipulation. This eval-only adapter targets RoboDojo simulation with Dual ARX5 and end-effector control.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

From a RoboDojo workspace containing this XPolicyLab checkout:

    cd XPolicyLab/policy/VLA_Delta_Preview
    bash install.sh
    conda activate vla_delta_preview

Set VLA_DELTA_CONDA_ENV to override the policy environment name. The evaluation client uses an installed RoboDojo environment. Model initialization resolves the Qwen3-VL-4B-Instruct architecture configuration via Hugging Face; offline environments must pre-cache that configuration as well as the processor files. No external model weights are needed at inference.

## Data Processing

Not provided for this eval-only submission. The policy consumes live observations through XPolicyLab.

## Training

The training pipeline is not included in this submission (release ETA: TBD).

## Evaluation

    bash eval.sh <bench> <task> <checkpoint> <robot> <action> <seed> <policy_gpu> <env_gpu> <policy_env> <eval_env>

For example:

    EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls VLA_Delta_Preview arx_x5 ee 0 0 0 vla_delta_preview RoboDojo

Set DEBUG_OBS_ENCODED=1 for the encoded observation smoke test; use EVAL_ENV_TYPE=sim for the simulator run. Debug mode tests the interface, not task success.

### Gripper postprocessing

Before each action executes, the controller uses the latest measured wrist pose and the model's gripper target to detect closing, lifting, and transport. It commands a fully closed gripper while holding and checks the original model targets for sustained or explicit opening. The controller tracks each environment and arm separately and resets at the start of each episode.

## Model Assets

Place model.pt and inference.json together under checkpoints/VLA_Delta_Preview/ or pass their directory as the checkpoint argument. model.pt is a complete model state dict and does not require a separate base or adapter. inference.json contains the model constructor arguments, normalization statistics and history settings. The exact download commands and file digests are supplied with the evaluation PR.

## Configuration

- model_dir: optional explicit checkpoint directory; overrides the checkpoint argument.
- action_length: leading actions to execute per prediction (15 by default).
- image_factor / image_max_pixels: current-frame resize settings.
- vlm_processor_path: processor repository ID or local path. Set VLA_DELTA_PROCESSOR_PATH to use a locally cached processor.
- default_prompt: fallback when the environment provides no instruction.
- eval_batch: enable the standard XPolicyLab batch loop.
