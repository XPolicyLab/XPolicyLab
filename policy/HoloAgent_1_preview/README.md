# HoloAgent_1_preview

**Contributor:** HoloAgent_1_preview contributors | **Paper:** N/A | **arXiv:** N/A | **Original code:** [bundled Agent](agent/) ([provenance](agent/integrations/robodojo/SOURCE.md))

HoloAgent_1_preview pairs a language-model planner with the HWM0 action policy for single-room RoboDojo evaluation (`arx_x5`, `ee`, one environment). The vendored `agent/` runs locally; the RoboDojo SDK owns reset, termination and scoring.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use the RoboDojo SDK layout with `XPolicyLab/` beside `env_cfg/`. [HWM0 PR #286](https://github.com/XPolicyLab/XPolicyLab/pull/286) is a separate dependency, not part of this submission. From the XPolicyLab root:

```bash
cd policy/HoloAgent_1_preview
bash setup_hwm0.sh
bash setup_hwm0.sh --check
```

Setup reuses an existing `../HWM0` without replacing it. Otherwise it extracts only `policy/HWM0` at `05176a54c2b9118090f78fb466a1f22e18a12fb6` from local Git objects or a temporary GitHub fetch. It adds `/policy/HWM0/` to the local Git exclude file, never switches branches and never stages files. Before updating to a branch that tracks HWM0, move the local dependency and any weights outside the checkout.

For offline installation, use `bash setup_hwm0.sh --from /path/to/HWM0` with the pinned commit and tree metadata already in the local Git object store. Only manifest files matching the pinned blob hashes are copied. The read-only `--check` also runs before evaluation; it checks source symbols for the model, `infer_context`, rollout, memory and X5 helpers without importing CUDA libraries. It does not verify runtime packages, weights or inference. Evaluation never fetches code.

Follow the [HWM0 RoboDojo installation](../HWM0/README.md#installation) for its separate server environment, bundle and simulator. Run the following from `XPolicyLab/policy/HoloAgent_1_preview`. Replace `sim_env` with your SDK environment. The simulator imports the callback, so it also needs the Agent dependencies.

```bash
python3.11 -m venv .venv
export AGENT_PYTHON="$PWD/.venv/bin/python"
bash install.sh
export SIM_ENV=sim_env
conda run -n "$SIM_ENV" python -m pip install -r requirements.txt
```

## Data Processing

Unsupported (eval-only). The planner consumes live observations, not a training dataset.

## Training

Unsupported (eval-only). There is no separately trained Agent checkpoint or Agent training entry point. HWM0 supplies the pretrained actor.

## Evaluation

Run from this directory. The last two arguments accept Conda names or absolute Python executable paths.

```text
bash eval.sh RoboDojo TASK BUNDLE arx_x5 ee SEED POLICY_GPU ENV_GPU POLICY_ENV SIM_ENV
```

### Quick Start

After [installation](#installation) and [downloading the posttrain bundle](#model-assets), run the following from `XPolicyLab/policy/HoloAgent_1_preview`. Set `PLANNER_PROVIDER_URL` to your vision-capable Responses API base URL and supply `HORIZON_ROBOT_AGENT_API_KEY` through your secret manager. The example uses GPU 0 for HWM0 and GPU 1 for RoboDojo. Replace `sim_env` with your SDK environment.

```bash
export AGENT_PYTHON="$PWD/.venv/bin/python"
export PLANNER_MODEL=gpt-6.2-astra
export PLANNER_REASONING_EFFORT=medium
: "${PLANNER_PROVIDER_URL:?Export your Responses API base URL}"
: "${HORIZON_ROBOT_AGENT_API_KEY:?Export your planner API key}"

BUNDLE="$(cd ../HWM0 && pwd)/HWM-0-RoboDojo"
POLICY_ENV="$(cd ../HWM0 && pwd)/.venv/bin/python"
SIM_ENV=sim_env
EVAL_ENV_TYPE=sim EVAL_NUM=1 bash eval.sh \
  RoboDojo insert_tubes "$BUNDLE" arx_x5 ee 0 0 1 "$POLICY_ENV" "$SIM_ENV"
```

This runs one `insert_tubes` episode from seed 0. Use a fresh SDK result directory and check `layout_id` and `success` in the SDK's `_result.json`. The model and reasoning effort above are evaluation settings, not built-in defaults.

The SDK must provide both `obs.instruction` and `obs.extra_info.detailed_instruction`. The planner monitors progress and normally calls HWM0, which plans from the original task instruction. The planner can use direct motion tools for targeted corrections before returning control to HWM0.

### Debug without the planner

Check the real HWM0 model and WebSocket path without Isaac Sim or planner credentials. The debug client lacks the SDK episode lifecycle, so these commands use HWM0's single-environment rollout, not the planner or its `infer_context` bridge.

```bash
BUNDLE="$(cd ../HWM0 && pwd)/HWM-0-RoboDojo"
POLICY_ENV="$(cd ../HWM0 && pwd)/.venv/bin/python"
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls "$BUNDLE" arx_x5 ee 0 0 0 "$POLICY_ENV" "$SIM_ENV"
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo stack_bowls "$BUNDLE" arx_x5 ee 0 0 0 "$POLICY_ENV" "$SIM_ENV"
```

### Full RoboDojo evaluation

HoloAgent-1 + HWM-0 used `PLANNER_MODEL=gpt-6.2-astra` and `PLANNER_REASONING_EFFORT=medium`. Across all five dimensions, adding the planner raised the overall success rate from 41.72% to 51.18% (+9.46 percentage points).

| Dimension | Episodes | Standalone HWM-0 PS | Standalone HWM-0 SR (%) | HoloAgent-1 + HWM-0 PS | HoloAgent-1 + HWM-0 SR (%) | Tokens (M) |
|:--|--:|--:|--:|--:|--:|--:|
| Generalization | 600 | 44.48 | 37.67 | 53.96 | 47.00 | 0.554 |
| Precision | 400 | 40.55 | 32.75 | 46.98 | 39.75 | 0.402 |
| Long-Horizon | 400 | 60.83 | 47.00 | 63.46 | 50.50 | 0.512 |
| Memory | 300 | 65.93 | 65.67 | 80.05 | 78.67 | 0.395 |
| Open | 400 | 30.25 | 25.50 | 46.76 | 40.00 | 0.477 |
| Overall (excluding Open) | 1,700 | 52.95 | 45.77 | 61.11 | 53.98 | — |
| **Overall (including Open)** | **2,100** | **48.41** | **41.72** | **58.24** | **51.18** | **0.479** |

Overall PS and SR give each included dimension equal weight, regardless of episode count. Tokens (M) reports the average total tokens per episode in millions for HoloAgent-1 + HWM-0 only.

### Single-episode simulator validation

The RoboDojo SDK reported success on `insert_tubes` (seed 0, layout 0, `arx_x5`, `ee`): 1 episode, 311 of 500 steps, 10 HWM0 predictions. This is a single integration check, not a benchmark success rate.

The run used the HWM0 posttrain bundle, `gpt-6.2-astra` as the planner model ID, and two separate H20 jobs. The jobs ran `setup_eval_policy_server.sh` and `setup_eval_env_client.sh` directly, with `inference_batch_size: 1` in the server's HWM0 configuration. The `eval.sh` example above launches both processes on one machine instead. `EVAL_NUM=1` limits the episode count, not the layout ID. The validation exposed only `insert_tubes_0.json` in the seed-0 layout directory and checked `layout_id` and `success` in the SDK's `_result.json`.

## Model Assets

Pass the posttrain bundle **directory**, not a run name. `eval.sh` verifies `SHA256SUMS` and records its digest. If not already downloaded during installation, run in the HWM0 environment from this directory:

```bash
(cd ../HWM0 && bash download_checkpoint.sh HorizonRobotics/HWM-0-RoboDojo \
  ab252e359fdbf0e3aba46398e8d9e263b4d6fcea ./HWM-0-RoboDojo)
```

## Configuration

- Simulation requires `AGENT_PYTHON` (absolute executable), `PLANNER_MODEL`, `PLANNER_PROVIDER_URL` (Responses provider base URL) and `HORIZON_ROBOT_AGENT_API_KEY` (supply through your secret manager).
- `HRA_OUTPUT_ROOT` defaults to the launch directory. Each simulation run creates a unique directory for Agent receipts and `hwm0-inference.json`.
- `deploy.yml` describes the client (`protocol: ws`, `eval_batch: false`). The server uses [HWM0's config](../HWM0/deploy.yml) for denoising and inference. The callback fixes `code-as-policy-subtask-planner`, `hwm_first`, one chunk of at most 32 actions per actor call and no VLA review.
- `eval.sh` launches a single environment on one machine. Separate jobs require external orchestration and a reachable policy server. Real-world and batched execution are unsupported.

## Notes

Run CPU tests without the simulator or model weights:

```bash
"$AGENT_PYTHON" -m pip install pytest
PYTHONPATH=../../.. "$AGENT_PYTHON" -m pytest -q tests
```

See [LICENSE](LICENSE) and [source attribution](agent/integrations/robodojo/SOURCE.md).
