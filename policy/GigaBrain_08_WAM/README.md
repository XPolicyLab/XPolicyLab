# GigaBrain-0.8-WAM

**Contributor:** GigaAI | **Paper:** TBD | **arXiv:** TBD | **Original code:** TBD

`GigaBrain-0.8-WAM` builds upon our previous line of work, [GigaWorld-Policy](https://github.com/open-gigaai/giga-world-policy). This evaluation-only adapter supports `RoboDojo / arx_x5`; the inference code is vendored under `source/`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Model
`GigaBrain-0.8-WAM` innovatively upgrades the MoT architecture of [GigaWorld-Policy-0.5](https://arxiv.org/abs/2607.13960) to a DynamicMoT architecture, enabling more efficient model learning. Meanwhile, multi-view images are fed sequentially, making cross-embodiment learning more flexible and future world prediction simpler and more coherent. For World learning, it adopts event-level future world prediction with dynamically varying temporal horizons to model future world changes. For Action learning, it leverages embodiment priors and introduces the DecoupledAction technique to achieve embodiment-decoupled learning.

We leverage these innovative techniques to post-train the RSI-exploratory-pretrained base model on RoboDojo, achieving a score of 46.38 and a success rate of 40.50% (official RoboDojo metric, 54 configs, mean of seeds 0, 1, 2).

Stay tuned for our upcoming open-source release, where we will share more technical details.

## Installation

```bash
conda create -n gigabrain08-wam python=3.10 && conda activate gigabrain08-wam
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
cd XPolicyLab/policy/GigaBrain_08_WAM
bash install.sh
```

## Data Processing

Eval-only submission; no data processing script is provided.

## Training

Eval-only submission; training code will follow with the open-source release.

## Model Assets

```bash
bash download_checkpoint.sh   # Hugging Face open-gigaai/GigaBrain-0.8-WAM-RoboDojo-Sim -> checkpoints/GigaBrain-0.8-WAM-RoboDojo-Sim/
```

## Evaluation

```bash
bash eval.sh RoboDojo <task_name> GigaBrain-0.8-WAM-RoboDojo-Sim arx_x5 joint <seed> <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
# Example
bash eval.sh RoboDojo stack_blocks GigaBrain-0.8-WAM-RoboDojo-Sim arx_x5 joint 0 0 0 gigabrain08-wam robodojo
```

### Serving configuration

The server uses `source/configs/robodojo_eval.yaml`. Each replan samples 4 action chunks (noise seeds `seed + i * 7919`), executes the one closest to the unexecuted rest of the previous chunk (the medoid for an episode's first chunk) for at most 16 of its 32 steps, and then replans. Set `GWP_DEPLOY_CONFIG` to use another file.
