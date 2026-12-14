# Serving the `Riemann-RUA-27B` Checkpoint (`vLLM`)

This guide explains how to download, launch, verify, and connect the single frozen **Riemann-RUA-27B** (BF16, ~51 GB) checkpoint used by **riemann-rua-harness** for RoboDojo evaluation.

---

## 1. Checkpoint Identity & Download

- **Model**: `Riemann-RUA-27B` (BF16, ~51 GB weights, 18 safetensors shards)
- **Hugging Face Repository**: [`bolwang/Riemann-RUA-27B`](https://huggingface.co/bolwang/Riemann-RUA-27B) (Public)
- **Served Model Name**: `Riemann-RUA-27B`
- **SHA-256 Verification Manifest** (verified via `sha256sum config.json tokenizer.json tokenizer_config.json processor_config.json chat_template.jinja model.safetensors.index.json`):

| Artifact | Expected Value |
| :--- | :--- |
| Hugging Face Repo & Revision | `bolwang/Riemann-RUA-27B` @ `1274c2f9a678e8e8528a687b63132db5fcdd86d4` |
| `config.json` SHA-256 | `191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab` |
| `model.safetensors.index.json` SHA-256 | `97cbded85836118d0707ef159b1df7b658a66744282f52a01783629fd1c968b` |
| `processor_config.json` SHA-256 | `65bdf19dc706d7c02a9376e4dd8b0fccbb497cdc4ff2ef0520fc3fa0ee37cbc3` |
| `chat_template.jinja` SHA-256 | `af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375` |
| `tokenizer.json` SHA-256 | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| `tokenizer_config.json` SHA-256 | `fb349aaa482510fcaebd68921ef6c3e2e9f85b50d2e24178e609011ddf725409` |
| System Prompt (`runtime/prompts/robodojo/`) SHA-256 | `53d8f65e174e172212a8194682c480a6dc23f56304c14a1b26963c0bf4da062b` |

### Downloading via `download_checkpoint.sh`

The checkpoint repository is public (no token required; optionally set `HF_TOKEN` for higher Hub rate limits):

```bash
bash policy/Riemann-RUA/download_checkpoint.sh ./checkpoints/Riemann-RUA-27B
# Equivalent explicit form:
# HF_REPO_ID="bolwang/Riemann-RUA-27B" bash policy/Riemann-RUA/download_checkpoint.sh ./checkpoints/Riemann-RUA-27B
```

---

## 2. Hardware & Software Requirements

- **GPU**:
  - **Single-GPU Serving (`TP=1`)**: 1× 80 GB GPU (A100-80G / H100-80G). BF16 weights occupy ~51 GB; use `--tensor-parallel-size 1 --max-num-seqs 8 --gpu-memory-utilization 0.88`.
  - **High-Concurrency Serving (`TP=2`, Recommended for Multi-Episode Sweeps)**: 2× 80 GB GPUs with `--tensor-parallel-size 2 --max-num-seqs 16 --gpu-memory-utilization 0.88`.
  - **32 GB Consumer/Workstation GPUs (`TP=4`, e.g., 4× RTX 5090)**: Pass `policy_gpu_id=0,1,2,3` to `eval.sh` (`setup_eval_policy_server.sh` auto-detects `TP=4`; ~28.1 GiB/GPU with default `max_model_len=65536`, `max_num_seqs=8`). Optional extra flags can be forwarded via `VLLM_EXTRA_ARGS` (e.g., `VLLM_EXTRA_ARGS="--disable-flashinfer-autotune"`).
- **Software**:
  - Python `3.11` or `3.12`
  - CUDA-matched PyTorch + `vLLM >= 0.19.0` (verified on `vLLM 0.34.0`, `transformers 5.22.2`)
  - Riemann-RUA policy environment installed via `bash policy/Riemann-RUA/install.sh` (supports both `pip` and `uv pip`)
  - **Headless Isaac Sim `hangDetector` Note**: Omniverse Kit's default `isaaclab.python.kit` enables a 120 s `hangDetector` that invokes `zenity --question` when a single VLM turn takes >= 120 s. On standard headless Linux hosts without `zenity` (or where `zenity` returns non-zero), evaluation continues normally; ensure no custom `zenity` wrapper on `PATH` returns exit code `0`.

---

## 3. Standalone `vLLM` Launch Command (Native `640×480` Zero-Downscaling)

> **Critical Resolution Requirement**: RoboDojo camera frames are `640×480`. Always keep `--mm-processor-kwargs '{"min_pixels":65536,"max_pixels":327680}'` so images are encoded at exact native `640×480` (`30×40` patch grid) without downscaling. Lowering `max_pixels` (e.g., to `262144`) distorts pixel coordinates and degrades manipulation accuracy.

```bash
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export VLLM_USE_FLASHINFER_SAMPLER=0

python -u -m vllm.entrypoints.cli.main serve ./checkpoints/Riemann-RUA-27B \
  --host 0.0.0.0 \
  --port 18380 \
  --served-model-name "Riemann-RUA-27B" \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --max-model-len 65536 \
  --max-num-seqs 8 \
  --gpu-memory-utilization 0.88 \
  --seed 0 \
  --limit-mm-per-prompt '{"image":16,"video":0}' \
  --mm-processor-kwargs '{"min_pixels":65536,"max_pixels":327680}' \
  --chat-template-content-format openai \
  --no-enable-prefix-caching \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --default-chat-template-kwargs '{"enable_thinking":true}'
```

> **Notes on Cache Stability & Determinism**:
> - Keep `--no-enable-prefix-caching` enabled for multi-turn multimodal stability.
> - On `vLLM 0.19–0.33` where `--mamba-cache-mode` is exposed, `setup_eval_policy_server.sh` automatically appends `--mamba-cache-mode align`. On `vLLM >= 0.34`, cache alignment follows `--no-enable-prefix-caching` automatically.
> - Keep `VLLM_USE_FLASHINFER_SAMPLER=0` for deterministic `temperature=0.0` greedy decoding.
> - For 2× 80 GB GPUs, set `CUDA_VISIBLE_DEVICES=0,1`, `--tensor-parallel-size 2`, and `--max-num-seqs 16`.

---

## 4. Health & Tool-Call Verification

```bash
curl -s http://127.0.0.1:18380/health && echo "OK"
curl -s http://127.0.0.1:18380/v1/models
```

Optional chat + reasoning parser check:

```bash
curl -s http://127.0.0.1:18380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Riemann-RUA-27B",
    "temperature": 0.0,
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Reply with OK."}],
    "chat_template_kwargs": {"enable_thinking": true}
  }'
```

---

## 5. Connecting Riemann-RUA (`policy/Riemann-RUA/`) to `vLLM`

### Mode A — Automatic Local `vLLM` (Default)

Leave `api_base: ""` in `policy/Riemann-RUA/deploy.yml` and pass the local checkpoint directory (or Hugging Face repo ID) as `ckpt_name` (arg 3). `setup_eval_policy_server.sh` automatically sets `--tensor-parallel-size` to the number of GPUs in `policy_gpu_id` (e.g., `0` -> `TP=1`, `0,1` -> `TP=2`), launches `vLLM` with `max_pixels=327680`, waits for `/health`, and tears it down cleanly on exit:

```bash
EVAL_ENV_TYPE=sim bash policy/Riemann-RUA/eval.sh \
  RoboDojo stack_bowls ./checkpoints/Riemann-RUA-27B arx_x5 joint 0 0 1 <policy_conda_env> <eval_env_conda_env>
```

### Mode B — External / Shared `vLLM` Server

Point `RIEMANN_RUA_API_BASE` (or `api_base` in `policy/Riemann-RUA/deploy.yml`) at an already-running `vLLM` endpoint:

```bash
export RIEMANN_RUA_API_BASE="http://<vllm-host>:18380/v1"
export RIEMANN_RUA_MODEL="Riemann-RUA-27B"
# Only needed if your external proxy/gateway enforces Bearer auth:
# export RIEMANN_RUA_MODEL_KEY_ENV="RIEMANN_RUA_MODEL_API_KEY"
# export RIEMANN_RUA_MODEL_API_KEY="<your-key>"

EVAL_ENV_TYPE=sim bash policy/Riemann-RUA/eval.sh \
  RoboDojo stack_bowls eval arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

---

## 6. Client Inference Hyperparameters (Exact Match with `deploy.yml`)

| Parameter | Value | Notes |
| :--- | :---: | :--- |
| `api` | `openai` | OpenAI-compatible `/v1/chat/completions` |
| `model` | `Riemann-RUA-27B` | Matches `--served-model-name` |
| `temperature` | `0.0` | Greedy deterministic evaluation |
| `max_tokens` | `24576` | Per-turn generation limit (thinking + tool call) |
| `context_window_tokens` | `65536` | Matches `--max-model-len 65536` |
| `images_max` / `images_low` | `16` / `12` | Matches `--limit-mm-per-prompt '{"image":16,"video":0}'` |
| `max_turns` / `budget_s` | `80` / `1800.0` | Episode turn limit and actor wall-time budget |
| `request_timeout_s` | `600.0` | Per-request timeout for 27B reasoning turns |
| `stream` | `false` | Synchronous completion |
| `history_reasoning` | `false` | Do not feed prior reasoning traces back into context |
| `tool_choice` | `required` | Enforces structured tool calls (`python`, `finish`) |
| `compact_progress_history` | `true` | Bounded context projection (`riemann-rua-complete-turns-v2`) |
| `deduplicate_images` | `true` | Deduplicate identical frames in request history |
| `extra_body.chat_template_kwargs.enable_thinking` | `true` | Enables native thinking mode |
