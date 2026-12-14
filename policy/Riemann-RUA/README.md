# Riemann-RUA

**Contributor:** Riemann-RUA Team | **Paper:** Riemann-RUA (Pending) | **arXiv:** Pending | **Original code:** https://github.com/bl-wang1/Riemann-RUA

`Riemann-RUA` is a self-contained RoboDojo pure-RGB policy adapter connecting a single frozen fine-tuned **Riemann-RUA-27B** model served via `vLLM` (at native `640×480` resolution) to a sandboxed Python execution runtime (`robot.*`, `np`, `math`, vendored under `runtime/`) over the standard XPolicyLab WebSocket protocol. Supported: `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint` (`eval_batch: false`).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard). Local Seed-0 reference results (42 tasks, 2,100 episodes): [docs/summary.md](docs/summary.md).

## Installation

`policy/Riemann-RUA/` is self-contained (its eval-only inference runtime, static ARX X5 URDF assets, and static system prompts are vendored under `policy/Riemann-RUA/runtime/`). Activate your policy server conda environment (Python >= 3.11) with a CUDA-compatible `vllm>=0.19.0` installation and run:

```bash
conda activate <policy_conda_env>
cd <XPolicyLab>/policy/Riemann-RUA
bash install.sh
# Optionally pass INSTALL_VLLM=1 to install vllm>=0.19.0 via pip
```

No extra packages are required in the RoboDojo simulator (`eval_env`) conda environment; `deploy.py` uses only the Python standard library.

## Data Processing

**Eval-only submission** — `process_data.sh` is intentionally omitted in this inference adapter (training release ETA: TBD). The evaluated frozen **Riemann-RUA-27B** checkpoint is publicly released at [`bolwang/Riemann-RUA-27B`](https://huggingface.co/bolwang/Riemann-RUA-27B) (see [docs/submission_compliance.md](docs/submission_compliance.md)).

## Training

**Eval-only submission** — `train.sh` is intentionally omitted in this inference adapter (training release ETA: TBD).

## Evaluation

```bash
cd <XPolicyLab>/policy/Riemann-RUA
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>
```

Checkpoint resolution for local `vLLM` mode (`setup_eval_policy_server.sh`):
- Explicit local checkpoint directory path (e.g., `./checkpoints/Riemann-RUA-27B`) or `RIEMANN_RUA_MODEL_DIR`: used directly (fails cleanly if missing, no silent fallback).
- Hugging Face repo ID (e.g., `bolwang/Riemann-RUA-27B`): passed directly to `vLLM`.
- Bare checkpoint label (no `/`): resolved via `XPolicyLab.utils.checkpoint_resolver.resolve_checkpoint_root` (checks standard `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/` layout).

### 1. Debug Mode Smoke Check (No Simulator or vLLM Required)

Verify the XPolicyLab policy server, WebSocket serialization, and `deploy.py` loop using `EVAL_ENV_TYPE=debug` (and `DEBUG_OBS_ENCODED=1` to exercise encoded RGB frame decoding):

```bash
EVAL_ENV_TYPE=debug bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>

EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

### 2. RoboDojo Simulator Evaluation — Local Auto-Launched `vLLM` (Default)

Pass the local `Riemann-RUA-27B` checkpoint directory (or Hugging Face repo ID / XPolicyLab checkpoint label) as `ckpt_name` (arg 3). `setup_eval_policy_server.sh` automatically launches a dedicated BF16 `vLLM` server on `policy_gpu_id` (auto-sizing `--tensor-parallel-size` to the GPU count in `policy_gpu_id` with native `640×480` `max_pixels=327680`) and terminates it cleanly on exit:

```bash
EVAL_ENV_TYPE=sim bash eval.sh \
  RoboDojo stack_bowls ./checkpoints/Riemann-RUA-27B arx_x5 joint 0 0 1 <policy_conda_env> <eval_env_conda_env>
```

### 3. RoboDojo Simulator Evaluation — External `vLLM` Endpoint Override

To connect to an already-running OpenAI-compatible `vLLM` server, set `RIEMANN_RUA_API_BASE` (or `api_base` in `deploy.yml`):

```bash
export RIEMANN_RUA_API_BASE="http://127.0.0.1:18380/v1"
export RIEMANN_RUA_MODEL="Riemann-RUA-27B"
# Optional if your endpoint enforces Bearer auth:
# export RIEMANN_RUA_MODEL_KEY_ENV="OPENAI_API_KEY"
# export OPENAI_API_KEY="<your-key>"

EVAL_ENV_TYPE=sim bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

## Model Assets

Download the public frozen **Riemann-RUA-27B** (BF16, ~51 GB) checkpoint from Hugging Face (`https://huggingface.co/bolwang/Riemann-RUA-27B`) with the bundled helper script:

```bash
bash download_checkpoint.sh ./checkpoints/Riemann-RUA-27B
# Defaults to HF_REPO_ID="bolwang/Riemann-RUA-27B" (override via arg 2 or HF_REPO_ID / HF_REVISION)
```

For full hardware sizing (1×80 GB, 2×80 GB, or 4×32 GB GPU), standalone `vLLM` launch commands, native `640×480` (`max_pixels=327680`) requirements, and SHA-256 verification, see [docs/riemann_rua_27b_serving.md](docs/riemann_rua_27b_serving.md).

## Configuration

Model-specific keys in `deploy.yml` (in addition to the 10 standard XPolicyLab keys `policy_name`, `protocol`, `host`, `port`, `bench_name`, `task_name`, `env_cfg_type`, `seed`, `action_type`, `eval_batch`, plus optional `ckpt_name` / `gpu_id`):

| Key | Default | Description |
| --- | --- | --- |
| `ckpt_name` | `bolwang/Riemann-RUA-27B` | Local path, Hugging Face repo ID, or XPolicyLab checkpoint label for `Riemann-RUA-27B`. |
| `api` / `api_base` | `openai` / `""` | OpenAI-compatible API mode; empty `api_base` auto-launches local `vLLM`, non-empty connects externally. |
| `model` | `Riemann-RUA-27B` | Served model name passed to `vLLM` (`--served-model-name`) and OpenAI requests. |
| `model_key_env` | `""` | Optional environment variable name holding a Bearer API key for authenticated external endpoints. |
| `reasoning_effort` | `""` | Optional top-level reasoning effort override (kept empty when using `extra_body.chat_template_kwargs`). |
| `temperature` / `max_tokens` | `0.0` / `24576` | Deterministic greedy decoding and per-turn token limit (thinking + tool call). |
| `context_window_tokens` | `65536` | Context projector budget matching `vLLM` `--max-model-len 65536`. |
| `stream` / `history_reasoning` | `false` / `false` | Synchronous completions; prior reasoning traces are not fed back into subsequent turns. |
| `tool_choice` | `required` | Enforces structured tool calls (`python`, `finish`). |
| `compact_progress_history` / `deduplicate_images` | `true` / `true` | Bounded context projection and duplicate-frame deduplication. |
| `context_reprojection_retries` / `retries` | `1` / `10` | Automatic context-overflow reprojection retries and transient HTTP transport retries. |
| `request_timeout_s` | `600.0` | Per-request timeout for long-thinking 27B turns. |
| `extra_body.chat_template_kwargs.enable_thinking` | `true` | Enables native thinking mode (paired with `VLLM_REASONING_PARSER`). |
| `motion` / `prompt_profile` | `v1` / `enhanced` | Single static uniform motion limit (`0.15 rad/step`, `0.02 m`, `8°`) and harness prompt profile. |
| `local_seg` | `true` | Pure-RGB task-agnostic local color/contrast segmenter. |
| `skills` / `ladder` / `depth` | `false` | Disabled; zero task-specific skills, ladders, or depth inputs. |
| `images_max` / `images_low` | `16` / `12` | Rolling image window matching `vLLM` `--limit-mm-per-prompt '{"image":16,"video":0}'`. |
| `max_turns` / `budget_s` | `80` / `1800.0` | Episode turn limit and actor wall-time budget. |
| `poll_s` / `wrap_up_s` | `20.0` / `30.0` | WebSocket keep-alive poll interval during LLM turns and episode-thread shutdown timeout. |
| `result_dir` | `results` | Output directory (relative to `RIEMANN_RUA_RESOURCE_ROOT` or absolute via `RIEMANN_RUA_RESULT_DIR`) for per-episode artifacts. |

`vLLM` serving environment overrides in `setup_eval_policy_server.sh`: `VLLM_TP_SIZE` (auto-detected from `policy_gpu_id`), `VLLM_MAX_MODEL_LEN=65536`, `VLLM_MAX_NUM_SEQS=8`, `VLLM_GPU_MEM_UTIL=0.88`, `VLLM_MIN_PIXELS=65536`, `VLLM_MAX_PIXELS=327680` (native `640×480` without downscaling), `VLLM_ENABLE_THINKING=true`, `VLLM_REASONING_PARSER`, `VLLM_TOOL_CALL_PARSER`, `VLLM_USE_FLASHINFER_SAMPLER=0`, `VLLM_EXTRA_ARGS`.

## Notes

- **Self-Contained Adapter Layout**: `runtime/` vendors the complete eval-only `Riemann-RUA` package (`runtime/src/riemann_rua/`), static ARX X5 URDF/mesh assets, and static 6-part RoboDojo system prompts (`runtime/prompts/robodojo/`), with zero skill library or per-task recipes. `docs/` contains the compliance disclosure, 27B serving guide, Seed-0 evaluation summary, and development log.
- **RoboDojo Compliance**: Full architecture, observation/execution boundary, prompt/context inventory, and disclosure live in [docs/submission_compliance.md](docs/submission_compliance.md) and [docs/development_log.md](docs/development_log.md).
- **Evaluation Summary**: Seed-0 2,100-episode RoboDojo evaluation results for `Riemann-RUA-27B` live in [docs/summary.md](docs/summary.md).
- **Observation Boundary & `deploy.py` Divergence**: Unlike `demo_policy/deploy.py`, `deploy.py` polls `get_action` across `{"riemann_rua": "wait"}` keep-alives during multi-second VLM turns and passively holds the last validated observed joint pose if the agent calls `finish()` before `TASK_ENV.is_episode_end()` returns `True`. It invokes only `TASK_ENV.is_episode_end()`, `TASK_ENV.get_obs()`, and `TASK_ENV.take_action(action)` and sends `obs={}` to `trial_end`.
- **Batching**: `eval_batch` must remain `false` (one agent session runs per episode).
