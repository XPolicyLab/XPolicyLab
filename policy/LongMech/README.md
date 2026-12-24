# LongMech

**Contributor:** LongShine AI Research (Dongping Liu, [@dpdp5592](https://github.com/dpdp5592)) | **Paper:** LongRua-Mech: Agency Above, Accountability Below for Compositional Robot-Use Agents | **arXiv:** Pending (upon official evaluation release) | **Original code:** https://github.com/LongShine-AI-Research/LongRua-Mech

Evaluation-only, RGB-only Contract-Governed Robot-Use Agent (**LongRua-Mech**) adapter for RoboDojo (`arx_x5`, `action_type: joint`). It separates episode-local Python composition and geometry-preconditioned routing above the policy boundary from non-overridable host custody, opt-in geometry-typed release admission, shadow-only multi-view wrist refinement telemetry, and native-action-rate contact control below.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

### Option A: Inside an XPolicyLab checkout (`policy/LongMech`)

From `XPolicyLab/policy/LongMech` with the policy Python environment active:

```bash
cd XPolicyLab/policy/LongMech
bash install.sh
```

Set `LONGMECH_SRC_DIR=/path/to/LongRua-Mech` before running `bash install.sh` to install `longmech` from a local source checkout instead of GitHub.

### Option B: From a `LongRua-Mech` source checkout

From the `LongRua-Mech` repository root with the policy Python environment active:

```bash
export XPOLICYLAB_ROOT=/path/to/XPolicyLab
bash integrations/xpolicylab/LongMech/install.sh "$XPOLICYLAB_ROOT"
```

The environment client imports `deploy.py`, so install `longmech`, `numpy`, and `pillow` in the environment Python environment as well. The XPolicyLab simulator launcher expects its checkout directory to be named `XPolicyLab`.

## Data Processing

Unsupported. This is an evaluation-only adapter: `process_data.sh` is omitted and it does not convert or consume offline training datasets.

## Training

Unsupported. This is an evaluation-only, training-free agent adapter: `train.sh` is omitted and no trained VLA weights exist to release.

## Model Assets

LongMech uses one frozen open-weights segmentation model (**SAM 3**, `facebook/sam3:sam3.pt`) on whitelisted RGB views (`cam_head`, `cam_left_wrist`, `cam_right_wrist`). Download it into `checkpoints/` (or point `LONGMECH_SAM3_URL` to a loopback SAM 3 service, or set `SAM3_CHECKPOINT_PATH`) and verify the locked SHA-256 before official simulation evaluation:

```bash
cd "$XPOLICYLAB_ROOT/policy/LongMech"
bash download_assets.sh
python -m longmech.runtime.freeze \
  --deploy deploy.yml \
  --require-locked \
  --verify-checkpoint
```

## Evaluation

Standard XPolicyLab entry point:

```bash
cd "$XPOLICYLAB_ROOT/policy/LongMech"
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env_or_uv_path> <eval_env_conda_env>
```

### Encoded debug smoke test (no simulator or GPU required)

Run from the installed adapter directory in an environment with `XPolicyLab` and `longmech` installed (with the official embodiment config at `../env_cfg/robot/_robot_info.json` relative to the XPolicyLab root):

```bash
EVAL_ENV_TYPE=debug \
  bash eval.sh RoboDojo debug no-checkpoint arx_x5 joint 0 0 0 current current

EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 \
  bash eval.sh RoboDojo debug no-checkpoint arx_x5 joint 0 0 0 current current
```

`DEBUG_OBS_ENCODED=1` exercises server-side decoding across encoded RGB inputs. Both runs must reach `[MAIN] eval finished` with no tracebacks.

### Simulation evaluation

For RoboDojo simulation (`EVAL_ENV_TYPE=sim`), supply provider credentials and the pinned model snapshot:

```bash
export OPENAI_API_KEY=...
export LONGMECH_MODEL_SNAPSHOT=...
EVAL_ENV_TYPE=sim \
  bash eval.sh RoboDojo <task_name> no-checkpoint arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

Set `LONGMECH_PICTURES_BEHIND=1` if the evaluator delivers the previous step's camera image alongside the current joint state. Use `LONGMECH_DEPLOY_CONFIG` to select an alternative YAML profile and inspect resolved settings via `python -m longmech config --deploy deploy.yml`.

## Configuration

### Extra `deploy.yml` keys

Beyond the shared XPolicyLab fields (`policy_name`, `protocol`, `host`, `port`, `bench_name`, `task_name`, `ckpt_name`, `env_cfg_type`, `seed`, `action_type`, `gpu_id`, `eval_batch`), `deploy.yml` defines:

| Key | Default | Role |
| --- | --- | --- |
| `agent.model` | `gpt-6.3-astra` | API model identifier used by `AgentConfig` (model-agnostic: update alongside `freeze.api_model_id` to evaluate any newer model without modifying `LongRua-Mech`). |
| `agent.reasoning_effort` | `high` | Shared reasoning effort passed to the provider runtime. |
| `agent.runtime` | `codex` | Episode runtime (`codex`, `openai`, `claude`, or `dsh`). |
| `agent.builtin_spine` | `true` | Exposes generic acquisition/transfer spine bindings (`longmech.mechanisms.spine`). |
| `agent.spine_policy` | `preconditioned` | Prompt routing policy (`preconditioned`, `strict`, or `none`). |
| `agent.enable_servo_tools` | `true` | Enables unified native-action-rate contact servo (`serve`). |
| `agent.host_guards` | `false` | Default `host_guards` setting (`false` in `freeze08`); opt in to binding `PlacementGuard` via `host_guards: true` or `LONGMECH_RELEASE_GUARD=1` (and `LONGMECH_ADVISORY_GUARDS=1` for advisory logging). |
| `agent.enable_refinement` | `true` | Enables read-only multi-view local wrist target refinement (recorded as `shadow-only` telemetry in `freeze08` without mutating control targets). |
| `freeze.*` | submission lock | Snapshot pinning env (`LONGMECH_MODEL_SNAPSHOT`), model-agnostic `agent.model == freeze.api_model_id` lock, SAM 3 asset SHA-256 verification, and deterministic `pinned_env`. |

### Supported model runtimes

| Runtime | Setup |
| --- | --- |
| `codex` | Codex CLI on `PATH`, CLI login or `OPENAI_API_KEY`, and writable temporary storage (`LONGMECH_CODEX_SCRATCH` overrides temp dir). Launches once per episode with an isolated temporary `CODEX_HOME`. |
| `openai` | `OPENAI_API_KEY` (or `LONGMECH_API_KEY_ENV`), optional `OPENAI_BASE_URL` / `LONGMECH_BASE_URL`. |
| `claude` | `ANTHROPIC_API_KEY`, optional `ANTHROPIC_BASE_URL`. |
| `dsh` | Chat Completions gateway in `DSH_BASE_URL`, optional `DSH_API_KEY`. |

### Divergence from `policy/demo_policy/deploy.py`

`deploy.py` extends `demo_policy/deploy.py` to enforce the RoboDojo Agent Track §2/§6 boundary:

- Projects every `TASK_ENV.get_obs()` through `ObservationEnvelope.from_raw` (`policy_observation`) so unwhitelisted fields (depth, ground-truth poses, task metadata) never cross to the model server, and forwards only host-counted `action_receipt` (`step`, `pictures_behind`) without reading internal evaluator attributes.
- Polls `get_action` asynchronously (`None` while the episode agent executes) and converts an early completion sentinel (`[]`) into bounded joint-hold steps until `TASK_ENV.is_episode_end()`, ensuring the evaluator alone owns episode termination.
- Sends no outcome payload on `close_episode`.

## Notes

- Supports `action_type: joint`, `env_cfg_type: arx_x5`, and `num_envs: 1` (`eval_batch: false`; batch methods enforce `num_envs == 1`).
- Each episode writes audit telemetry (`episode_record.json`, `prompt.txt`, `cells.jsonl`, `codex_events.jsonl`, `codex_stderr.txt`) under `LONGMECH_RESULT_DIR` (default `results/`).
- Ablation YAML variants (`deploy.none.yml`, `deploy.strict.yml`, `deploy.advisory.yml`, `deploy.high.yml`) are omitted or kept external when packaging only the official frozen `LongMech` submission profile.
