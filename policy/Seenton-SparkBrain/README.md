# Seenton-SparkBrain

**Contributor:** Seenton | **Paper:** N/A | **arXiv:** N/A | **Original code:** this directory

Seenton-SparkBrain is an evaluation-only vision-language agent for RoboDojo
simulation with the ARX X5 and joint actions. It writes Python actions from
three RGB views and robot state, using SAM 3 for segmentation and the cuRobo
planner bundled in `harness/vendor/runtime_support/` for motion planning.
The adapter runs one environment per policy server (`eval_batch: false`).

Shared conventions &mdash; argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` &mdash; are documented in the [XPolicyLab README](https://github.com/XPolicyLab/XPolicyLab#readme). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

In the source repository, run `python3 scripts/export_policy.py "$ROBODOJO_ROOT/XPolicyLab"`
from the repository root first. Skip this step for an already exported adapter.
Run the commands below in `<RoboDojo>/XPolicyLab/policy/Seenton-SparkBrain`.
Use a complete RoboDojo checkout with the public X5 assets and an installed
simulator environment. Run the following from this adapter directory on Linux
x86-64 with a CUDA 12 compatible NVIDIA driver. The example uses CUDA 12.6.

```bash
export POLICY_ENV=seenton
export SIM_ENV=RoboDojo
conda create -n "$POLICY_ENV" python=3.11 -y
conda activate "$POLICY_ENV"
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
bash install.sh
python -m pip check
export ROBODOJO_ROOT="$(cd ../../.. && pwd)"
export PYTHONPATH="$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab${PYTHONPATH:+:$PYTHONPATH}"
```

Accept the [SAM 3 license](https://huggingface.co/facebook/sam3) and sign
in with `hf auth login` before downloading the gated weights:

```bash
bash download_checkpoints.sh "$ROBODOJO_ROOT/checkpoints/sam3"
```

Alternatively set `SPARKBRAIN_SEGMENTER_CHECKPOINT` to an existing absolute path
to `sam3.pt`. On the policy host, supply `SPARKBRAIN_API_BASE` and `SPARKBRAIN_API_KEY`
through the environment for a Responses API endpoint serving `gpt-6.3-astra`.
Do not commit credentials. The [policy configuration](configs/Seenton-SparkBrain.yml)
uses high reasoning effort, a 180 s request timeout and a 90 s hold interval.
[deploy.yml](deploy.yml) defines the XPolicyLab connection and robot interface.

## Data Processing

No dataset conversion is required. The model uses the official instruction
and full detailed instruction, including any official Scoring section.
Live scores and rewards are not passed to the agent. It does not load
task cards, demonstration examples or skill graphs. Each episode starts
with a new conversation. See [Runtime inputs](INFORMATION.md).

## Training

This adapter performs inference only. There is no locally trained policy
checkpoint, training script or LeRobot dataset. The `public` argument below
is an evaluation label, not a set of learned weights.

## Evaluation

```bash
# Template: bash eval.sh RoboDojo TASK public arx_x5 joint SEED POLICY_GPU ENV_GPU POLICY_ENV SIM_ENV
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls public arx_x5 joint 0 0 0 "$POLICY_ENV" "$POLICY_ENV"
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo stack_bowls public arx_x5 joint 0 0 0 "$POLICY_ENV" "$POLICY_ENV"
EVAL_ENV_TYPE=sim EVAL_NUM=1 bash eval.sh RoboDojo insert_key public arx_x5 joint 0 0 0 "$POLICY_ENV" "$SIM_ENV"
```

Debug returns hold actions to check transport without calling the model.
Both debug commands should finish with `[MAIN] eval finished`. The simulator
command runs one layout and requires both the API and SAM 3. Set
`SPARKBRAIN_TRACE_DIR` only to a private directory outside the checkout to
retain episode traces.

See [Third-party sources and licenses](harness/THIRD_PARTY.md).
