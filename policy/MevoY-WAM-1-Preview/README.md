# MevoY-WAM-1-Preview

**Contributor:** MevoY Team, AIRC, Midea Group | **Technical report:** [MevoY-WAM-1-Preview: Multi-Space World Modeling for Generalizable Robot Control](https://github.com/midea-ai/MevoY-WAM/blob/53aa835d601110776dad9e80e8aadd112f057b57/MevoY-WAM-1-Preview-Technical-Report.pdf) | **Original code:** [MevoY-WAM](https://github.com/midea-ai/MevoY-WAM/tree/53aa835d601110776dad9e80e8aadd112f057b57)

MevoY-WAM-1-Preview is a world-action model for the RoboTwin 2.0 Aloha-AgileX embodiment. It uses RGB and online Pointmap geometry with native end-effector actions, predicts 32 actions and executes eight at a time. The adapter uses the separately released implementation and does not vendor the model code or weights.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard), [RoboTwin Leaderboard](https://robotwin-platform.github.io/leaderboard).

## Installation

Use a clean Linux Python 3.12+ policy environment with CUDA PyTorch and a BF16-capable GPU, and the separate official RoboTwin simulator environment. The published result uses RoboTwin `11702113eb0ef07d57222e2de88770d020b925c5` and its XPolicyLab submodule `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`. The release verifies these evaluator revisions; install the adapter into that pinned benchmark checkout rather than replacing the evaluator with this PR's newer upstream commit.

```bash
# From the official RoboTwin workspace:
git checkout --detach 11702113eb0ef07d57222e2de88770d020b925c5
git submodule update --init --recursive XPolicyLab
export ROBOTWIN_ROOT="$PWD"
# In the policy environment, set MEVOY_WAM_ROOT to the checkout below.
git clone https://github.com/midea-ai/MevoY-WAM.git /path/to/mevoy-wam
git -C /path/to/mevoy-wam checkout --detach 53aa835d601110776dad9e80e8aadd112f057b57
export MEVOY_WAM_ROOT=/path/to/mevoy-wam
cp -r "$MEVOY_WAM_ROOT/integrations/robotwin/policy/MevoY-WAM-1-Preview" "$ROBOTWIN_ROOT/XPolicyLab/policy/"
bash "$ROBOTWIN_ROOT/XPolicyLab/policy/MevoY-WAM-1-Preview/install.sh" "$MEVOY_WAM_ROOT" "$ROBOTWIN_ROOT/XPolicyLab"
python -m mevoy_wam.install --benchmark robotwin --model MevoY-WAM-1-Preview
```

The install command fetches the selected checkpoint from the [gated Hugging Face model repository](https://huggingface.co/Midea-AIRC/MevoY-WAM/tree/35adf1fe7df15fcc7cafeab6d308ce0a80e19c97/robotwin/MevoY-WAM-1-Preview) and shared Wan assets, verifying their digests. Authenticate to Hugging Face with access to the model before downloading. For offline installation, use the release installer with `--from-dir` as described in its guide. Set `VJEPA_REPO` and `MEVOY_DA3_REPO` to clean public checkouts at the revisions specified in the [release policy guide](https://github.com/midea-ai/MevoY-WAM/tree/53aa835d601110776dad9e80e8aadd112f057b57/integrations/robotwin/policy/MevoY-WAM-1-Preview). Copy the installed `policy/mevoy_eval.py` bridge to the simulator checkout as well if the two machines are separate.

## Data Processing

The released training pipeline consumes the 50 official RoboTwin Clean demonstrations per task (2,500 total) from the pinned [RoboTwin dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/981caecb31217ba118ceecacf6862efba036dc6c), using the native HDF5 format rather than XPolicyLab LeRobot trajectories. It prepares native calibration, action indices and target supervision through the released public scripts. Use the [full data preparation instructions](https://github.com/midea-ai/MevoY-WAM/blob/53aa835d601110776dad9e80e8aadd112f057b57/posttrain/robotwin/README-preview.md#data-preparation-and-training) and [target annotation workflow](https://github.com/midea-ai/MevoY-WAM/blob/53aa835d601110776dad9e80e8aadd112f057b57/posttrain/robotwin/TARGET-BUNDLE.md).

The PR's `process_data.sh <stage> ...` forwards arguments to the corresponding released script; for example `bash process_data.sh native --help` describes the native preparation CLI. The supported stages are `archives`, `native`, `anchors`, `reviews`, `sam2`, `pack`, `bank`, and `audit`. No Randomized demonstrations are used for this post-training recipe.

## Training

The [released supervised post-training code](https://github.com/midea-ai/MevoY-WAM/blob/53aa835d601110776dad9e80e8aadd112f057b57/posttrain/robotwin/README-preview.md) contains the setup, training configuration, model initialization, training and export instructions. Download the distinct [pretrained initialization weights](https://huggingface.co/Midea-AIRC/MevoY-WAM/tree/35adf1fe7df15fcc7cafeab6d308ce0a80e19c97/pretrained/MevoY-WAM-1-Preview) rather than the benchmark fine-tuned checkpoint. Use a dedicated training environment and run `bash "$MEVOY_WAM_ROOT/posttrain/robotwin/setup-preview.sh" /path/to/new/training-backend` as described in the release guide. The wrapper `bash train.sh --help` shows the published training CLI; `bash train.sh <arguments from the release guide>` invokes the distributed training entry point with the documented `NPROC_PER_NODE` setting. The MevoY-WAM implementation and weights retain their non-commercial license; third-party terms remain applicable. This PR only contains the small XPolicyLab adapters and entry points.

## Evaluation

This policy requires `bench_name=RoboTwin`, `env_cfg_type=aloha_agilex`, `action_type=ee`, `eval_batch=false` and one environment per policy server. Use the pinned serial evaluator and released policy files installed above. The policy refreshes observations at each action, while producing exactly eight executed actions per inference. The launcher seed is the benchmark seed; the model seed is 42.

```bash
entry=MevoY-WAM-1-Preview
export EVAL_ENV_TYPE=sim
ROBOTWIN_SPLIT=demo_clean bash "$ROBOTWIN_ROOT/XPolicyLab/policy/$entry/eval.sh" \
  RoboTwin adjust_bottle "$entry" aloha_agilex ee 0 0 0 mevoy-policy robotwin-sim
ROBOTWIN_SPLIT=demo_randomized bash "$ROBOTWIN_ROOT/XPolicyLab/policy/$entry/eval.sh" \
  RoboTwin adjust_bottle "$entry" aloha_agilex ee 0 0 0 mevoy-policy robotwin-sim
```

Set `ROBOTWIN_EPISODES=1` for a standalone smoke test; replace the two environment names with your actual policy and simulator Conda environments. The released checkpoints use 10 denoising steps and 32/8 prediction/execution. See the [release policy guide](https://github.com/midea-ai/MevoY-WAM/tree/53aa835d601110776dad9e80e8aadd112f057b57/integrations/robotwin/policy/MevoY-WAM-1-Preview) for the exact evaluation configuration and optional sharding protocol.

### Results

| Setting | Successes / rollouts | Success rate |
| --- | ---: | ---: |
| Clean | 4640 / 5000 | 92.80% |
| Randomized | 4369 / 5000 | 87.38% |
| Overall | 9009 / 10000 | 90.09% |

[Full per-task results](results.md) and [machine-readable results with evaluation protocol](results.json) include all 50 tasks, with 100 accepted rollouts per task per split. Clean uses seen language instructions; Randomized uses unseen instructions.
