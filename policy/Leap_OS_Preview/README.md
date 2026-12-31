# Leap-OS Preview

**Contributor:** WorldLeap | **Paper:** — | **arXiv:** — | **Original code:** Evaluator access to the frozen Leap-OS Preview runtime is arranged with WorldLeap.

Leap-OS Preview is a scripted manipulation system submitted for starred Agent evaluation on RoboDojo-Sim. The selected task determines the frozen runtime directory, and an instruction pattern selects the prewritten workflow. The adapter forwards benchmark observations to that runtime and returns joint targets for the ARX X5. Simulator development runs informed task-specific decisions. The source notes document simulator ground truth labels for some development outcomes.

Shared conventions, including argument meanings and split-machine deployment, are documented in the [XPolicyLab README](../../README.md). Official results are published on the [RoboDojo leaderboard](https://robodojo-benchmark.com/leaderboard?bench=sim).

## Installation

Use RoboDojo Verified v1.1 with Isaac Sim 5.1. Install the adapter in a dedicated XPolicyLab policy environment.

```bash
conda activate xpl
bash install.sh
```

The separate CUDA skill environment needs Python 3.11, torch 2.7.0+cu128, numpy 1.26.0, scipy 1.15.3, opencv-python-headless 4.11.0.86, transformers 5.22.1, tokenizers 0.23.3, huggingface_hub 1.33.0 and safetensors 0.8.0. Set `LEAP_SKILL_PYTHON` to the Python executable there. Set `LEAP_SERVER_LIBS` to the site-packages overlay if the Transformers dependencies were installed with `pip --target`.

## Data Processing

This eval-only adapter directly consumes observations from RoboDojo. It does not convert training data.

## Training

The submitted system uses prewritten workflows and upstream pretrained perception models. It has no team-trained checkpoint or training launcher.

## Evaluation

Set `LEAP_OS_ROOT` to the private runtime checkout at `308beb012b2e8157932cb98020ce62025f581a2d`. The launchers require `RoboDojo`, `default`, `arx_x5` and `joint`. The table in `tasks.tsv` maps each evaluation mode to its frozen runtime version. In `deploy.yml`, `rd_port` is the local skill server port, assigned when the launcher starts.

```bash
bash eval.sh RoboDojo stack_bowls default arx_x5 joint 0 0 0 xpl robodojo
```

## Model Assets

- Set `RDSK_SAM3` to the Transformers snapshot of [facebook/sam3](https://huggingface.co/facebook/sam3) at `3c879f39826c281e95690f02c7821c4de09afae7`. Access is gated.
- Set `RDSK_WEIGHTS` to a directory with the [metric indoor large Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf) snapshot at `depth_anything_v2_metric_indoor_large`. Use the snapshot revision from the evaluation record.
