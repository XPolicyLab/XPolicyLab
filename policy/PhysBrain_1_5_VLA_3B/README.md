# PhysBrain-1.5-VLA-3B

**Contributor:** DeepCybo | **Paper:** [PhysBrain 1.5 technical report](https://arxiv.org/abs/2609.14973) | **arXiv:** [2609.14973](https://arxiv.org/abs/2609.14973) | **Original code:** [PhysBrain-1.5-VLA-3B](https://github.com/DeepCybo-PhysAI/PhysBrain-1.5-VLA-3B)

This eval-only adapter runs PhysBrain-1.5-VLA-3B on RoboDojo with the ARX X5 robot and joint actions. The bundled inference implementation is in `physbrain_vla/`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Follow the [official RoboDojo installation guide](https://robodojo-benchmark.com/doc/usage/install-and-download/) to set up the simulator and its assets. Use this XPolicyLab checkout as the simulator's `RoboDojo/XPolicyLab` directory.

From the XPolicyLab root, create the policy environment and install the adapter dependencies:

```bash
cd policy/PhysBrain_1_5_VLA_3B
conda create -n physbrain-vla python=3.10 -y
conda activate physbrain-vla
bash install.sh
```

## Training

Fine-tuning is available in the model repository. For commands and configuration, see the [upstream training guide](https://github.com/DeepCybo-PhysAI/PhysBrain-1.5-VLA-3B#training).

## Model Assets

From the policy directory, download the [checkpoint fine-tuned on RoboDojo](https://huggingface.co/DeepCybo/PhysBrain-1.5-VLA-3B-RoboDojo):

```bash
python download_checkpoint.py
```

The script saves the weights, processor, and configuration files together in `checkpoints/PhysBrain-1.5-VLA-3B-RoboDojo/`.

Alternatively, to use a local bundle, link it under the same short name before evaluation:

```bash
mkdir -p checkpoints
ln -s /absolute/path/to/local/bundle checkpoints/PhysBrain-1.5-VLA-3B-RoboDojo
```

## Evaluation

From the policy directory:

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
```

Run `stack_blocks` on evaluation seed 0 from the same directory:

```bash
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_blocks PhysBrain-1.5-VLA-3B-RoboDojo \
  arx_x5 joint 0 0 0 physbrain-vla RoboDojo
```

See the [RoboDojo evaluation guide](https://robodojo-benchmark.com/doc/usage/quick-evaluation/) for result files and scoring.
