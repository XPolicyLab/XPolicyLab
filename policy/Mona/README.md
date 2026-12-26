# Mona

**Contributor:** [Ola Dimensions](https://github.com/OlaDimensions) | **Paper:** To be released | **arXiv:** To be released | **Original code:** [This repository](./)

Mona is a robot policy developed by Ola Dimensions. It predicts bimanual end-effector poses and gripper commands from a language instruction, three camera views, and robot state. This evaluation-only adapter supports RoboDojo simulation with `arx_x5` and `ee` actions, in single or batched environments.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use Linux with the CUDA 12.8 toolkit and a GPU that supports BF16 and FlashAttention 2. Start in a RoboDojo workspace with `XPolicyLab/` and `env_cfg/` side by side. Run the remaining commands from the policy directory.

```bash
cd XPolicyLab/policy/Mona
conda create -n mona python=3.10 pip -y
conda activate mona
bash install.sh
```

The installer pins PyTorch, Transformers, FlashAttention and Liger Kernel to match the inference code. Building FlashAttention from source requires `nvcc` and a compatible C++ compiler. Set `MAX_JOBS` to limit build parallelism.

## Data Processing

Evaluation uses live RoboDojo observations. No dataset conversion is required.

## Training

Not included in this eval-only adapter.

## Evaluation

Prepare the [model assets](#model-assets) first. For a debug run, the policy environment can also host the client. Both runs use the actual model and require a GPU.

```bash
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls release arx_x5 ee 0 0 0 mona mona
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls release arx_x5 ee 0 0 0 mona mona
```

For simulation, replace `robodojo` with the name of your RoboDojo Conda environment. The simulator and policy share GPU 0 in this example.

```bash
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls release arx_x5 ee 0 0 0 mona robodojo
```

## Model Assets

The [Mona inference export](https://huggingface.co/OlaDimensions/Mona/tree/476c94fead782aed5150389f6ac4c939344e7b28) contains the weights and runtime configuration. The download script uses the pinned revision, verifies both SHA256 digests, and installs the files in `checkpoints/release/`. If the directory exists, the script verifies it without replacing any files.

```bash
bash download_checkpoint.sh
```

The policy also needs the [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) configuration, tokenizer and processor. It loads them automatically on first use. To prepare for offline evaluation, cache the pinned revision before disconnecting.

```bash
hf download Qwen/Qwen3-VL-4B-Instruct \
    --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 \
    --include '*.json' 'merges.txt'
export HF_HUB_OFFLINE=1
```

The Mona checkpoint supplies the network weights. Its visual position embeddings require the fixed 320 × 224 input resolution.

## Configuration

| [deploy.yml](deploy.yml) key | Purpose |
| --- | --- |
| `model_dir` | Override the checkpoint directory. Relative paths resolve from this policy directory. |
| `vlm_processor_path` | Hugging Face model ID or local Qwen configuration and processor directory. |
| `processor_revision` | Hub commit used by both the model configuration and processor. |
| `action_length` | Execute the first 15 actions by default. Set to `null` for the full 30-step horizon. |
| `eval_batch` | Track a separate observation history for each active environment when enabled. |
| `default_prompt` | Instruction to use when the observation has no instruction. |

## Acknowledgments

We thank Futian Lab and VisIncept for [Rex-M1-preview](../Rex_M1_preview/), Xiaomi Corporation for [Xiaomi-Robotics-1](../Xiaomi_Robotics_1/), and the Qwen, Hugging Face, XPolicyLab and RoboDojo teams.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for code licensing and attribution.
