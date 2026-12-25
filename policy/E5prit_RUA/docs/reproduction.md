# Reproduction Guide

This guide walks through setting up, verifying, and evaluating **E5prit_RUA** (`env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`) on a single 8× RTX 4090 host using the standard XPolicyLab WebSocket interface.

## 1. Hardware & Environment Layout

Recommended GPU assignment on an 8×4090 node:

| Component | Default GPU | Port | Python Environment | Key Dependencies |
| --- | :---: | :---: | --- | --- |
| RoboDojo simulator (`eval_env`) | `3–7` | — | RoboDojo Isaac Sim env | `websockets==12.0` |
| Policy server (`policy_env`) | `0` (CPU/client) | dynamic | Dedicated policy env (`install.sh`) | Python `>=3.10`, `websockets>=14.0`, `requirements.txt` |
| SAM 3.1 service | `0` | `8035` | `sam3` env (Python `3.12`) | `torch==2.10.0+cu128`, `services/requirements-sam3.txt`, `sam3@8a0d491` |
| MoGe-3 service | `1` | `8034` | `sam3` env or dedicated env (Python `3.12`) | `torch==2.10.0+cu128`, `services/requirements-moge3.txt`, `MOGE_SRC` |
| 4D-WAM service | `2` | `8036` | `policy_env` or dedicated env (Python `3.11`) | `torch==2.10.0+cu128`, `services/requirements-wam4d.txt` |

Required CLI tool on the policy host for `EVAL_ENV_TYPE=sim`:
- `codex` CLI (`0.177.3` tested) authenticated via `CODEX_HOME` / `E5PRIT_RUA_CODEX_HOME`.

## 2. Standalone XPolicyLab PR Layout

Export a clean standalone copy of `policy/E5prit_RUA/` ready to drop into `XPolicyLab/policy/E5prit_RUA/` with:

```bash
PYTHON_BIN=<policy_python> bash scripts/export_xpolicylab_pr.sh /path/to/XPolicyLab/policy/E5prit_RUA
```

The export script copies the self-contained `policy/E5prit_RUA/` tree (including `e5prit_rua/`, `pyproject.toml`, `LICENSE`, `third_party/`, `scripts/generate_wrist_silhouettes.py`, and `tests/test_host_isolation.py`), excludes cache/weight directories, checks zero symlinks and zero local-path leaks, and runs `bash -n` and `py_compile`.

All remaining commands below run inside `policy/E5prit_RUA/` (either the symlinked dev directory or the exported standalone PR directory).

## 3. Install Dependencies

1. **Policy server (`policy_env`)**:
   ```bash
   PYTHON_BIN=<policy_python> bash install.sh
   ```
2. **Three local GPU services** (`sam3`, `moge3`, `wam4d`):
   ```bash
   INSTALL_TORCH=1 \
   SAM3_PYTHON=<sam3_python> \
   MOGE3_PYTHON=<moge3_python> \
   WAM4D_PYTHON=<wam4d_python> \
   SAM3_REPO=/path/to/sam3 \
   MOGE_SRC=/path/to/moge3_src \
   bash services/install_services.sh all
   ```
   - Set `INSTALL_TORCH=0` (default) when `torch==2.10.0+cu128` and `torchvision==0.25.0+cu128` are already installed.
   - `SAM3_REPO` points to a local checkout of `https://github.com/facebookresearch/sam3` at commit `8a0d491` (installed via `pip install -e "${SAM3_REPO}" --no-deps`).
   - `MOGE_SRC` points to a directory containing `MoGe/`, `utils3d/`, and `FlexGEMM/` (from `microsoft/MoGe`, `EasternJournalist/utils3d-moge@62f09d58509485564e24d5d9f6aac9ee9ebc0c37`, and `JeffreyXiang/FlexGEMM@b2fadb29d41846c7981ade6801ffc689fae119cf`). Sharing the `sam3` env keeps `numpy<2` intact.
   - Individual manifests are in `services/requirements-sam3.txt`, `services/requirements-moge3.txt`, and `services/requirements-wam4d.txt`.

## 4. Download Checkpoints & Official Preview Videos

Ensure `HF_TOKEN` is configured (required for gated `facebook/sam3.1`), then run:

```bash
PYTHON_BIN=<policy_python> bash download_checkpoint.sh ./weights
```

Expected assets and verified SHA-256 digests:

| Asset | Source | Local Path | SHA-256 |
| --- | --- | --- | --- |
| MoGe-3 | `Ruicheng/moge-3-vitg` (rev `6ef26c5a4b4148dab5ccaacdb08b72dc66380475`) | `weights/moge3/model.pt` | `ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c` |
| SAM 3.1 | `facebook/sam3.1` (`sam3.1_multiplex.pt`, gated) | `weights/sam3/sam3.1_multiplex.pt` | `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6` |
| 4D-WAM GAE4D | `E5prit/e5prit_4dwam` @ `69e3a35a56260fe00714560c682dbf71c4a164e8` | `weights/wam4d/weights/gae4d/gae4d_encoder.safetensors` | `c7420fabda0a789a715fd3d17ad096f2764247b02ae245b8d85d7d72b9e8c1c8` |
| 4D-WAM PhysBrain | `E5prit/e5prit_4dwam` @ `69e3a35a56260fe00714560c682dbf71c4a164e8` | `weights/wam4d/weights/physbrain/model.pt` | `38c774596e6474c15eb8a0a5021bf8ae4dde3b48b054243064e42e97cbe44750` |
| 4D-WAM Policy | `E5prit/e5prit_4dwam` @ `69e3a35a56260fe00714560c682dbf71c4a164e8` | `weights/wam4d/weights/wam4d/best.safetensors` | `6ae2ce7298df0b879fbf2eb4fc6d2fc1f850310c35aa95c0768d40dc935e2381` |
| Preview Videos | `RoboDojo-Benchmark/RoboDojo` dataset (rev `72891601`) | `weights/preview_videos/` | Verified RGB-only `.mp4` (zero symlinks/trajectory files) |

Notes:
- `download_checkpoint.sh` prefers the `hf` CLI (`huggingface_hub >= 1.x/2.x`) and falls back automatically to the Python `huggingface_hub` API (`hf_hub_download` / `snapshot_download`), avoiding the deprecated `huggingface-cli` stub.
- Skip preview-video download with `SKIP_PREVIEW_VIDEOS=1`. At runtime, `weights/preview_videos` is auto-discovered without setting any environment variable; override with `E5PRIT_RUA_DEMO_VIDEO_ROOT=/path/to/preview_videos` or disable with `E5PRIT_RUA_DEMO_VIDEO_ROOT=none`.
- Legacy `facebook/sam3` (`sam3.pt`) remains supported via `SAM3_HF_REPO=facebook/sam3 SAM3_HF_FILE=sam3.pt`.
- `E5prit/e5prit_4dwam` must be publicly accessible (or accessed via `HF_TOKEN`) when running `download_checkpoint.sh`. A locally staged bundle containing `runtime/` and `weights/{gae4d,physbrain,wam4d}` can also be passed directly via `WAM4D_ROOT=/path/to/wam4d_bundle`.
- The bundled CAD silhouette archive `e5prit_rua/core/ops/assets/wrist_finger_silhouettes.npz` can be regenerated cleanly from public RoboDojo URDF/STL/camera assets via:
  ```bash
  ROBODOJO_ROOT=/path/to/RoboDojo python3 scripts/generate_wrist_silhouettes.py \
      --output /tmp/wrist_finger_silhouettes.npz \
      --provenance /tmp/provenance.json
  ```

## 5. Start & Verify Local GPU Services

```bash
SAM3_PYTHON=<sam3_python> \
MOGE3_PYTHON=<moge3_python> \
WAM4D_PYTHON=<wam4d_python> \
SAM3_CHECKPOINT=./weights/sam3/sam3.1_multiplex.pt \
MOGE_CHECKPOINT=./weights/moge3/model.pt \
MOGE_SRC=/path/to/moge3_src \
WAM4D_ROOT=./weights/wam4d \
bash services/start_services.sh start

<policy_python> services/verify_services.py --strict-identity
```

Optional flags: `SAM3_REPO`, `SAM3_TEMP_ROOT`, `SAM3_GPU`, `MOGE3_GPU`, `WAM4D_GPU`, `SAM3_PORT`, `MOGE3_PORT`, `WAM4D_PORT`, `SERVICE_LOG_DIR`, `MOGE_EXPECTED_SHA256`, `SAM3_EXPECTED_SHA256`, `WAM4D_EXPECTED_GAE4D_SHA256`, `WAM4D_EXPECTED_PHYSBRAIN_SHA256`, `WAM4D_EXPECTED_WAM4D_SHA256`. `verify_services.py --strict-identity` checks SHA-256 digests, revisions, and non-mock status across SAM 3.1, MoGe-3, and 4D-WAM (plus statelessness on 4D-WAM).

Check status or stop cleanly:

```bash
bash services/start_services.sh status
bash services/start_services.sh stop
```

## 6. Pre-Evaluation Checks (Zero-LLM, Zero-Sim)

Run from the exported PR root (or dev repo root):

```bash
# 1. Host-mode isolation, deploy.yml lock, preview-video discovery, and tool-lockdown tests
ROBODOJO_ROOT=/path/to/RoboDojo <policy_python> -B -m unittest discover -s tests -p "test_host_isolation.py" -v
# Standalone check without ROBODOJO_ROOT also passes (pytest also works if installed):
<policy_python> -B -m unittest discover -s tests -p "test_host_isolation.py" -v

# 2. Official XPolicyLab loopback WebSocket debug closed loops (plain & encoded observations)
cd /path/to/XPolicyLab/policy/E5prit_RUA
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls default arx_x5 joint 0 0 0 <policy_env> <eval_env>
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls default arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

Both debug loops must report `[E5prit_RUA][DEBUG] wiring ok: mcp=8 sdk=80 cad=wrist_finger_silhouettes.npz` and exit with `[MAIN] eval finished`.

## 7. Configure Codex CLI & Run Official Simulator Evaluation (`EVAL_ENV_TYPE=sim`)

Configure credentials in a private directory (never committed to Git). At runtime, credential lookup follows: `agent.codex_home_source` in `deploy.yml` (default `null`) -> `E5PRIT_RUA_CODEX_HOME` -> `CODEX_HOME` -> `~/.codex`.

### Option A — Provided Codex `auth.json` (direct authentication)

```bash
export E5PRIT_RUA_CODEX_HOME="${HOME}/.codex-e5prit"
mkdir -p "${E5PRIT_RUA_CODEX_HOME}"
chmod 700 "${E5PRIT_RUA_CODEX_HOME}"
cp /path/to/provided/auth.json "${E5PRIT_RUA_CODEX_HOME}/auth.json"
chmod 600 "${E5PRIT_RUA_CODEX_HOME}/auth.json"
```

- No `config.toml` or custom provider entry is required for direct Codex account authentication (`deploy.yml` already locks `agent.model: "gpt-6.3-astra"`, `agent.effort: xhigh`, `critic.model: "gpt-6.3-astra"`, `critic.effort: high`, and auto-discovers `weights/preview_videos`).
- Alternatively, place `auth.json` directly at `${HOME}/.codex/auth.json` (mode `600`) and run `eval.sh` without setting extra environment variables.
- Never commit `auth.json` or any API key to Git. On every episode, `E5prit_RUA` copies `auth.json` (and sanitized `config.toml`, if present) into a fresh per-episode temporary `CODEX_HOME` for both the main agent and the visual critic, and deletes that temporary directory on exit.

### Option B — OpenAI-compatible Responses API (`config.toml` + `OPENAI_API_KEY`)

```bash
export E5PRIT_RUA_CODEX_HOME="${HOME}/.codex-e5prit"
mkdir -p "${E5PRIT_RUA_CODEX_HOME}"
chmod 700 "${E5PRIT_RUA_CODEX_HOME}"
cat > "${E5PRIT_RUA_CODEX_HOME}/config.toml" <<'EOF'
model = "gpt-6.3-astra"
model_provider = "custom"
model_reasoning_effort = "xhigh"

[model_providers.custom]
name = "custom"
base_url = "https://<your-responses-api-endpoint>/v1"
wire_api = "responses"
env_key = "OPENAI_API_KEY"
supports_websockets = false
EOF
export OPENAI_API_KEY="<your-api-key>"
```

### Run `EVAL_ENV_TYPE=sim`

`deploy.yml` locks the default evaluation settings (`agent.model: "gpt-6.3-astra"`, `agent.effort: xhigh`, `critic.model: "gpt-6.3-astra"`, `critic.effort: high`, auto-discovered `weights/preview_videos`, `eval_batch: false`). No extra model/effort overrides are needed:

```bash
cd /path/to/XPolicyLab/policy/E5prit_RUA
E5PRIT_RUA_CODEX_HOME="${E5PRIT_RUA_CODEX_HOME}" \
E5PRIT_RUA_TRACE_DIR=/path/to/traces \
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls default arx_x5 joint 0 0 3 <policy_env> <eval_env>
```

Override defaults only when running ablations or custom endpoints (`E5PRIT_RUA_MODEL`, `E5PRIT_RUA_EFFORT`, `E5PRIT_RUA_CRITIC_ENABLED`, `E5PRIT_RUA_CRITIC_MODEL`, `E5PRIT_RUA_CRITIC_EFFORT`, `E5PRIT_RUA_SAM3_URL`, `E5PRIT_RUA_DEPTH_URL`, `E5PRIT_RUA_WAM_URL`, `E5PRIT_RUA_DEMO_VIDEO_ROOT`).

Note on episode isolation: every episode writes traces to a fresh pure-UUID directory `ep-<uuid12>` under `E5PRIT_RUA_TRACE_DIR`, runs Codex inside an ephemeral empty working directory with built-in shell/exec/view_image tools disabled, and cleans up its temporary `CODEX_HOME` after snapshotting `token_usage.json`.

## 8. XPolicyLab PR Integration Checklist

When submitting `E5prit_RUA` to `XPolicyLab/XPolicyLab`:
1. Export a clean self-contained directory via `bash scripts/export_xpolicylab_pr.sh /path/to/XPolicyLab/policy/E5prit_RUA`.
2. Add `[E5prit_RUA](policy/E5prit_RUA/README.md)` to the Integrated Policies table (and update the policy count) in **both** `XPolicyLab/README.md` and `XPolicyLab/README_zh.md`.
3. Register `"E5prit_RUA"` in `XPolicyLab/tests/test_adapter_deploy_loops.py::CUSTOM_LOOPS` (because `deploy.py` uses `{"wait": True}` / `{"finish": True}` keepalive polling with `eval_batch: false`).
