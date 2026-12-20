# FlashRUA

**Contributor:** Zhongguancun Academy | **Paper:** FlashRUA: Slow-Early, Fast-Late Robot-Use Agents via Amortized Action Queues, Quick Preemption, and Queue-Level RL | **arXiv:** [2612.13580](https://arxiv.org/abs/2612.13580) | **Original code:** [synsis/FlashRUA](https://github.com/synsis/FlashRUA)

Evaluation-only, pure-RGB Programmable Action-Queue agent for RoboDojo (`bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`). FlashRUA pairs frontier multimodal reasoning (`OPENAI_BASE_URL` / `OPENAI_API_KEY`, default `gpt-6.3-astra-max`) with open-source Metric-3D perception (`SAM3` + `Depth-Anything-V2-Metric` + `FoundationStereo`), a persistent 3 mm voxel-hashed `MetricSceneMap`, swept-path obstacle clearance, and flange-local rigid-body spout-pivot kinematics. Strictly non-privileged: uses ONLY public RGB cameras (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) and encoder proprioception (zero ground-truth state, zero simulator depth, zero task-name branching).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Following all merged XPolicyLab adapters (`Mibot_RUA`, `PhysicalRSI`, `Era0`, `Meituan_Robotics_0`, `Spark_0`), FlashRUA uses **one** isolated policy environment (`policy_env`, arg 9) and leaves RoboDojo's existing `eval_env` (arg 10) untouched:

- **Policy + perception environment** (`policy_env`, arg 9, default `policy/FlashRUA/.venv`, Python 3.11): hosts XPolicyLab WebSocket server (`websockets==16.0`), `SAM3`, `Depth-Anything-V2-Metric`, and `FoundationStereo` in one conflict-free environment (`requirements-policy.txt`, pinned `numpy==1.26.4`, `timm==1.0.17`, `ftfy==6.1.1`, `iopath==0.1.10`, `omegaconf==2.3.0`, `Pillow==12.2.0`, `pip check` clean).
- **Evaluation environment** (`eval_env`, arg 10 — RoboDojo's existing Isaac Sim environment): untouched except checking lightweight pure-Python client deps (`requirements-client.txt`, matching `Mibot_RUA` bounds plus `httpx`). PyTorch / Isaac Sim packages in `eval_env` are never modified.

```bash
cd XPolicyLab/policy/FlashRUA
bash install.sh --eval-python "$(conda run -n RoboDojo which python)"
```

Optionally pass `--policy-python /path/to/flashrua_policy/bin/python` to install into an existing conda/venv environment instead of `policy/FlashRUA/.venv`, or `--skip-torch` if compatible CUDA PyTorch (`>=2.4`) is already installed.

## Data Processing

Unsupported. This is an eval-only adapter: `process_data.sh` is omitted and no dataset conversion is required.

## Training

Unsupported. This is an eval-only adapter: `train.sh` is omitted. Actions are produced at evaluation time using the configured multimodal API and open-source pretrained perception weights.

## Model Assets

Download pinned open-source perception repositories and weights (`FoundationStereo 23-51-11`, `Depth-Anything-V2-Metric-Indoor-Base`, `dinov2`, `timm edgenext_small`, and `SAM3`) into `policy/FlashRUA/checkpoints/models` (or `$FLASHRUA_MODELS_DIR`):

```bash
# facebook/sam3 is a gated HuggingFace repo; export HF_TOKEN after accepting its license,
# or place sam3.pt manually at policy/FlashRUA/checkpoints/models/sam3/sam3.pt.
HF_TOKEN=<your_hf_token> bash policy/FlashRUA/download_checkpoints.sh policy/FlashRUA/.venv/bin/python
```

## Evaluation

Standard XPolicyLab single-machine evaluation (`action_type` must be `joint`; `eval_batch` is `false`):

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_API_KEY="<your-api-key>"

bash policy/FlashRUA/eval.sh \
  RoboDojo general_pickup flashrua_clean arx_x5 joint 0 0 0 flashrua_policy RoboDojo
```

`eval.sh` automatically launches local `SAM3` (`python -m flashrua.env.robodojo.serve_perception`) and `Metric-3D` (`python -m flashrua.env.robodojo.serve_metric3d`) sidecars using `policy_env` on free loopback ports unless `FLASHRUA_SAM3_URL` and `FLASHRUA_METRIC3D_URL` are already provided, waits for `/health`, runs the official client in `eval_env`, and terminates process groups cleanly on exit.

### Offline Debug Wiring Check (No Simulator or LLM API Required)

```bash
EVAL_ENV_TYPE=debug bash policy/FlashRUA/eval.sh \
  RoboDojo stack_bowls no-checkpoint arx_x5 joint 0 0 0 <policy_env> <eval_env>

EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash policy/FlashRUA/eval.sh \
  RoboDojo stack_bowls no-checkpoint arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

In debug mode, `eval_one_episode` exercises the full `while not task_env.is_episode_end()` loop and decodes all three RGB streams through `XPolicyLab.utils.process_data.decode_image_bit` when `DEBUG_OBS_ENCODED=1`, completing with `[MAIN] eval finished`.

## Configuration

Extra `deploy.yml` keys beyond the standard XPolicyLab set:

- `result_dir`: default output directory tag (`./eval_result/`)
- `obs_transform_pipeline`: observation schema tag (`xspark-v1.0`)
- `flashrua`: default agent configuration applied before environment-variable overrides (`rd_arch`, `model`, `thinking_policy`, `thinking_high_level`, `hybrid_base_effort`, `thinking_max_tokens`, `history_image_horizon`, `max_turns`, `max_seconds`, `kv_cache_mode`, `max_uncached_input_tokens`).

| Environment Variable | `deploy.yml` Default | Description |
| --- | --- | --- |
| `OPENAI_BASE_URL` / `FLASHRUA_API_URL` | *(required)* | OpenAI-compatible Responses API base URL (automatically added to `NO_PROXY`) |
| `OPENAI_API_KEY` / `FLASHRUA_API_KEY` | *(required)* | API key for the multimodal planner |
| `FLASHRUA_MODEL` | `gpt-6.3-astra-max` | Planner model ID (swap any Responses-API model without code edits) |
| `FLASHRUA_KV_CACHE_MODE` | `on` | Batch image-window pruning (`trig=40`) for high KV cache hit rate |
| `FLASHRUA_MAX_TOTAL_IMAGES` | `0` | Optional proactive total `input_image` cap (`0` = message window only with automatic HTTP 400 cap self-healing) |
| `FLASHRUA_FALLBACK_API_URL` / `FLASHRUA_FALLBACK_API_KEY` | *(optional)* | Optional secondary OpenAI-compatible Responses endpoint for automatic mid-episode failover |
| `FLASHRUA_MAX_UNCACHED_INPUT_TOKENS` | `0` | Optional per-episode uncached token cap (`0` = uncapped) |
| `FLASHRUA_MAX_TURNS` | `150` | Maximum agent tool-calling turns per episode |
| `FLASHRUA_MODELS_DIR` | `checkpoints/models` | Root directory for open-source perception weights |
| `FLASHRUA_SAM3_URL` / `FLASHRUA_METRIC3D_URL` | *(auto-started)* | Reuse pre-running perception servers when evaluating in parallel |
| `FLASHRUA_TRACE_DIR` | `<tmp>/flashrua_hybrid_traces` | Optional per-episode JSONL execution trace directory |

## Notes

- **Failures and restarts**: `PhysXFatalError` and `PhysXBrokenError` propagate unchanged to RoboDojo's native monitor. Unrecoverable external infrastructure errors (such as connection/API outages) persist RoboDojo's resume manifest and exit with code `99` so `scripts/eval_policy.sh` replays the layout under the same `ROBODOJO_RUN_ID`.
- **Self-contained export**: `python scripts/export_xpolicylab_adapter.py <XPolicyLab/policy/FlashRUA>` exports a self-contained adapter directory bundling `runtime/flashrua/` for direct XPolicyLab PR submission.
- **Image decoding**: All XPolicyLab camera buffers (raw arrays, raw bytes, and 1-D uint8 buffers) are decoded via `XPolicyLab.utils.process_data.decode_image_bit`. `Image.open` in the runtime is used solely for internal HTTP PNG/JPEG transport between the agent and its own local perception services.
