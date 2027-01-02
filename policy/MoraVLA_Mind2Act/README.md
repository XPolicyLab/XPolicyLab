# MoraVLA for Mind2Act Sim

**Contributor:** MoraVLA contributors | **Paper:** N/A | **arXiv:** N/A | **Original code:** MoraVLA inference modules in this directory

This evaluation-only adapter serves the stock Mind2Act Clean client over WebSocket.
It includes the MoraVLA network, visual and state memory, dual-arm X5 kinematics
and trajectory postprocessing. The policy predicts TCP poses and returns joint
commands after inverse kinematics. The simulator and its client stay unchanged.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use a Linux CUDA environment with Python 3.12 in a checkout named `XPolicyLab`.
Run the following commands from the repository root. Keep the official
Mind2Act simulator and its pinned client in a separate environment.

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r policy/MoraVLA_Mind2Act/requirements.txt
export PYTHONPATH="$PWD/..:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest XPolicyLab.policy.MoraVLA_Mind2Act.test_launch \
    XPolicyLab.policy.MoraVLA_Mind2Act.mind2act.test_control \
    XPolicyLab.policy.MoraVLA_Mind2Act.mind2act.test_policy
```

## Data Processing

No training dataset conversion is needed. The evaluator supplies the instruction,
three channel-first RGB images and measured joint and gripper states. See the
[packet and control contract](mind2act/README.md) for memory and action semantics.

## Training

This package supports inference only. No training release date has been announced.

## Evaluation

Set `MORA_PYTHON` to the policy interpreter. Use one server per episode stream.
A dry run checks the profile without opening a checkpoint. Debug mode runs two
synthetic observations through the real model and WebSocket server and resets it.

```bash
cd policy/MoraVLA_Mind2Act
export MORA_PYTHON="$(command -v python)"
export CKPT=/path/to/steps_60000
export MORA_BACKBONE_CONFIG=/path/to/Qwen3.5-4B/config.json
bash eval.sh Mind2Act --dry-run
EVAL_ENV_TYPE=debug bash eval.sh Mind2Act --checkpoint "$CKPT" \
    --backbone-config "$MORA_BACKBONE_CONFIG"
```

For a local episode, set the public scene specification and asset root from the
same release. Use a new output directory on every launch. The client checkout
must match the evaluator's wire version `128e626278ef753fa8a86b16e3425a6359388b4c`.

```bash
export SPEC=/path/to/public/scene.json
export MIND2ACT_ASSET_ROOT=/path/to/public/scene_assets
export MIND2ACT_CLIENT_ROOT=/path/to/evaluator/pinned/XPolicyLab
export MIND2ACT_RUN_DIR=/path/to/new-run
export SIM_PYTHON=/path/to/isaac-sim/python.sh
bash eval.sh Mind2Act "$SPEC" "$CKPT" arx_x5 ee 0 0 0 "$MORA_PYTHON" "$SIM_PYTHON"
```

The positional task argument is the scene spec. The seed slot accepts 0 for the
standard protocol. The scene determines the instance and the policy draws
deterministic noise from the instruction and frame index. The environment
arguments accept executable paths, virtual environment paths or Conda names.

The equivalent named options also support custom profiles. Pass all three of
`--spec`, `--asset-root` and `--sim-python` to launch a local episode, or omit
all three to serve an external evaluator.

```bash
bash eval.sh Mind2Act --checkpoint "$CKPT" --backbone-config "$MORA_BACKBONE_CONFIG" \
    --client-source-root "$MIND2ACT_CLIENT_ROOT" --run-dir "$MIND2ACT_RUN_DIR" \
    --spec "$SPEC" --asset-root "$MIND2ACT_ASSET_ROOT" --sim-python "$SIM_PYTHON"
```

For external evaluation, wait for `$MIND2ACT_RUN_DIR/config/e2e.json`. Use that
file as the official client's `--config` argument with `--e2e`. It records hashes
of the weights, dataset statistics and policy configuration. Stop the server
after the last episode with `touch "$MIND2ACT_RUN_DIR/shutdown"`. Local mode
handles the shutdown and writes results under `$MIND2ACT_RUN_DIR/simulation`.

## Model Assets

Supply a local Mind2Act TCP checkpoint. This PR does not distribute weights.
A usable export contains `model.safetensors` (unsharded), `config.yaml`,
`dataset_statistics.json`, `tokenizer.json` and `processor_config.json` from
the same training run. Statistics must contain the
`robot_mind2act_arx_x5_joint_dual_eef:joint_eef_delta` profile. The separate
Qwen3.5-4B `config.json` supplies the backbone architecture. Checkpoint paths
use the shared XPolicyLab resolver. Bare names resolve under `checkpoints/`.
Use a StaticMemoryV3 model with the chat history prompt, 150 action channels,
50-frame chunks and ten denoising steps. TCP and flange exports can have
identical shapes. Check the training convention before running the adapter.

## Configuration

[deploy.yml](deploy.yml) selects `Mind2Act`, `arx_x5`, `ee`, 30 Hz, a 50-step
execution horizon and a single WebSocket stream. Use `--config` to supply an
external YAML file. CLI settings override the file. The client executes a
50 × 14 joint array and owns interpolation. The camera pitch is estimated from
the first head image by default. Set `--pitch 30` or `--pitch 35` for a known mount.
The two TCP offsets are 145 mm along local +X.

The server uses loopback and an available port. For a trusted private network
configure `--host`, `--port` and `--advertised-url`. Use `--source-commit` with a
full revision for source archives that lack Git metadata. `--model-id` changes
the display name. `--gpu-id` selects the server GPU and `--env-gpu-id` the
simulator GPU. The public Mind2Act CLI owns the episode loop and scoring.
The RoboDojo debug client uses a different packet format.
