# RoboDojo Deployment via XPolicyLab (`Riemann-RUA-27B`)

`policy/Riemann-RUA/` is a **self-contained drop-in XPolicyLab adapter** ([`policy/Riemann-RUA/`](../)) configured for the single frozen **Riemann-RUA-27B** (BF16) checkpoint served via `vLLM` at native `640×480` resolution.

## Adapter Contents

- `model.py` — `Model(ModelTemplate)` policy wrapper exposing the vendored `./runtime/src` package and delegating to `riemann_rua.adapters.robodojo.xpl.PolicyHost`.
- `deploy.py` — Stdlib-only RoboDojo client calling **only** `TASK_ENV.is_episode_end()`, `TASK_ENV.get_obs()`, and `TASK_ENV.take_action(action)`, sending `{}` to `trial_end`.
- `deploy.yml` — Standard XPolicyLab configuration (`eval_batch: false`, `protocol: ws`, `env_cfg_type: arx_x5`) plus `Riemann-RUA-27B` inference defaults (`context_window_tokens: 65536`, `images_max: 16`, `max_tokens: 24576`, `temperature: 0.0`, `tool_choice: required`, `deduplicate_images: true`, `request_timeout_s: 600.0`, `enable_thinking: true`).
- `setup_eval_policy_server.sh` — Launches a dedicated local BF16 `Riemann-RUA-27B` `vLLM` server on `policy_gpu_id` (auto-sizing `--tensor-parallel-size` to the GPU count and enforcing native `640×480` `max_pixels=327680`) and tears it down cleanly on exit, OR connects directly to an external OpenAI-compatible `vLLM` endpoint when `RIEMANN_RUA_API_BASE` / `api_base` is set. Skips `vLLM` in `EVAL_ENV_TYPE=debug` mode.
- `download_checkpoint.sh` — Downloads the public frozen 27B checkpoint from Hugging Face Hub (optional `HF_TOKEN` for higher Hub rate limits).
- `install.sh` — Installs official `XPolicyLab` and the vendored `./runtime[xpolicylab]` package (and optionally `vllm>=0.19.0` when `INSTALL_VLLM=1`) with zero external repository clone required.
- `eval.sh`, `setup_eval_env_client.sh` — Standard 10-argument XPolicyLab evaluation scripts.
- `runtime/` — Vendored eval-only `Riemann-RUA` Python package (`runtime/src/riemann_rua/`), static ARX X5 URDF/mesh assets, and static 6-part RoboDojo system prompts (`runtime/prompts/robodojo/`).
- `docs/` — Compliance disclosure, 27B `vLLM` serving guide, Seed-0 evaluation summary, development log, and licenses.
- `README.md` — XPolicyLab-formatted adapter guide and eval-only disclosure.

## Setup Inside XPolicyLab

1. Copy `policy/Riemann-RUA/` into `<XPolicyLab>/policy/Riemann-RUA/`.
2. Install the vendored runtime (and ensure a CUDA-compatible `vllm>=0.19.0` is installed in the policy conda environment if using local auto-launched `vLLM`):

   ```bash
   conda activate <policy_conda_env>
   cd <XPolicyLab>/policy/Riemann-RUA
   bash install.sh
   ```

3. Download the public frozen 27B checkpoint (`bolwang/Riemann-RUA-27B`):

   ```bash
   cd <XPolicyLab>/policy/Riemann-RUA
   bash download_checkpoint.sh ./checkpoints/Riemann-RUA-27B
   ```

## Verification & Evaluation Commands

### 1. Debug Mock Verification (`EVAL_ENV_TYPE=debug`)

Runs the full WebSocket server + client stack without a GPU simulator or `vLLM` process (test both raw arrays and encoded JPEG/NumPy buffers):

```bash
cd <XPolicyLab>/policy/Riemann-RUA
EVAL_ENV_TYPE=debug bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>

EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

### 2. Full RoboDojo Simulation — Local Auto-Launched `Riemann-RUA-27B` `vLLM` (`EVAL_ENV_TYPE=sim`)

Pass your local 27B checkpoint directory (or Hugging Face repo ID / XPolicyLab checkpoint label) as `ckpt_name` (arg 3). Use a single 80 GB GPU (`policy_gpu_id=0` -> `TP=1`) or two 80 GB GPUs (`policy_gpu_id=0,1` -> `TP=2`):

```bash
cd <XPolicyLab>/policy/Riemann-RUA
EVAL_ENV_TYPE=sim bash eval.sh \
  RoboDojo stack_bowls ./checkpoints/Riemann-RUA-27B arx_x5 joint 0 0 1 <policy_conda_env> <eval_env_conda_env>
```

### 3. Full RoboDojo Simulation — External `vLLM` Server Override

To connect to an already-running OpenAI-compatible `vLLM` server (for example when sharing one multi-GPU `vLLM` server across concurrent RoboDojo workers):

```bash
cd <XPolicyLab>/policy/Riemann-RUA
EVAL_ENV_TYPE=sim \
RIEMANN_RUA_API_BASE="http://127.0.0.1:18380/v1" \
RIEMANN_RUA_MODEL="Riemann-RUA-27B" \
bash eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

For standalone `vLLM` serving flags (including the mandatory `max_pixels=327680` setting), see [`docs/riemann_rua_27b_serving.md`](riemann_rua_27b_serving.md); for Seed-0 2,100-episode benchmark results, see [`docs/summary.md`](summary.md).

## Compliance & Interface Notes

- **Single-environment execution**: `eval_batch: false` (each episode runs an independent `HarnessEpisode` with fresh state).
- **No privileged access**: `deploy.py` never inspects `TASK_ENV.success`, `reward_manager`, `step_lim`, `take_action_cnt`, `task_name`, `eval_seed`, or `env_seeds`.
- **Early finish behavior**: If the agent invokes `finish()` before `TASK_ENV.is_episode_end()`, `deploy.py` passively holds the last observed joint positions until the simulator ends the episode naturally.
- **Image contract**: `model.py` never decodes, re-encodes, or channel-swaps `uint8` RGB images provided by XPolicyLab.
