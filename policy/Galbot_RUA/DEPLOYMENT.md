# Galbot_RUA Official Deployment & Evaluation Guide

This document describes the standard deployment, pre-evaluation verification, and official evaluation workflow for **Galbot_RUA** on the **RoboDojo Agent Track** (`bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`). Following these steps and passing all five verification checks ensures consistent runtime behavior and reproducible evaluation performance.

---

## 1. Quick Deployment Overview

1. **Prepare the host environment**: Enable `bubblewrap` (`bwrap --unshare-user`) on the Linux policy host/container, install CUDA-enabled `torch` and `torchvision` in the policy Conda environment, and run `bash install.sh`.
2. **Download and verify required assets**: Run `bash download_assets.sh --with-demos`, verify the `SAM 3.1` checkpoint SHA-256 digest, and confirm all three official demonstration sub-trees are present.
3. **Configure the LLM gateway and environment variables**: Export the provided `OPENAI_BASE_URL` and `OPENAI_API_KEY`, pin `GALBOT_MODEL=gpt-6.3-astra`, `GALBOT_REASONING_EFFORT=max`, `GALBOT_STRICT_MODEL_MATCH=1`, and export explicit absolute paths for all assets and runtime directories.
4. **Run the 5-step pre-evaluation verification checklist**: Pass unit tests, isolated sandbox package import checks, a `SAM 3.1` GPU inference smoke test, a streaming LLM gateway connectivity check, and an offline wiring + single-episode end-to-end canary check.
5. **Run official evaluation**: Launch single-environment evaluation (`eval_batch: false`, `num_envs=1`) via `scripts/robodojo.sh eval` or `eval.sh`, with an outer per-episode wall-clock budget of at least 5400 seconds (10800 seconds recommended).

---

## 2. System & Framework Prerequisites

### 2.1 Hardware & Memory Planning
- **GPU**: NVIDIA CUDA-capable GPU supporting `bfloat16` and TF32 (Ampere / Ada / Blackwell recommended).
  - Policy server (`SAM 3.1` local inference): ~7–8 GB VRAM per instance
  - Simulator (RoboDojo / Isaac Sim): ~8–9 GB VRAM per instance
- **Recommended GPU allocation**:

| Deployment Mode | Minimum VRAM per GPU | Notes |
| --- | --- | --- |
| Split GPU (`policy_gpu_id != env_gpu_id`) | >= 16 GB per GPU | Recommended; isolates segmentation from simulation rendering |
| Shared GPU (`policy_gpu_id == env_gpu_id`) | >= 24 GB (32 GB / 48 GB recommended) | ~15–17 GB combined VRAM per episode |
| Multi-process parallel evaluation | ~16 GB per concurrent episode | Each policy process loads its own `SAM 3.1` instance; stay within VRAM limits and **<= 28** concurrent episodes total |

- **CPU & RAM**: Reserve >= 8 CPU cores and >= 32 GB RAM per concurrent evaluation instance.
- **Run directory storage (`GALBOT_RUN_DIR`)**: Must reside on a local POSIX filesystem (NVMe/SSD recommended) supporting `chmod 0700` private directories and Unix domain sockets. Do **not** point `GALBOT_RUN_DIR` to an object-storage FUSE mount.

### 2.2 Software & Framework Versions
- **Operating system**: Linux (Ubuntu 20.04 / 22.04 / 24.04) with `bubblewrap` (`bwrap`) and unprivileged user namespaces (`--unshare-user`) enabled.
- **RoboDojo evaluator**: `RoboDojo-Benchmark/RoboDojo` commit `a2bf7a7e` or newer (includes post-policy terminal checks in `src/eval_client/eval_env.py#L920-L934`).
- **XPolicyLab framework**: `XPolicyLab/XPolicyLab` commit `e17e8b09` or newer (includes `XPolicyLab/utils/action_chunks.py`).
- **Python**: Python 3.10 or 3.11 in the policy Conda environment with a CUDA-compatible build of `torch` and `torchvision`.

---

## 3. Installation & Sandbox Configuration

### 3.1 Install and Verify `bubblewrap`
Galbot_RUA runs generated Python cells inside a network-isolated `bubblewrap` sandbox. Install `bubblewrap` on the policy host/container and verify unprivileged user namespaces work:

```bash
sudo apt-get update && sudo apt-get install -y bubblewrap

# Must exit with status 0
bwrap --unshare-user --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 -- /usr/bin/true
```

> **Container Note (Docker / Kubernetes)**: Default container security profiles often block `--unshare-user`. If the verification command above fails inside a container, enable unprivileged user namespaces in the container configuration (for example, `--security-opt seccomp=unconfined --security-opt apparmor=unconfined` or the equivalent cluster security policy).

### 3.2 Install Policy Dependencies
Copy `policy/Galbot_RUA` into `<ROBO_DOJO_ROOT>/XPolicyLab/policy/Galbot_RUA`, activate the policy Conda environment (with CUDA `torch` and `torchvision` pre-installed), and run:

```bash
cd <ROBO_DOJO_ROOT>/XPolicyLab/policy/Galbot_RUA
bash install.sh
```

`install.sh` installs XPolicyLab (editable), required Python packages (`numpy`, `scipy`, `Pillow`, `opencv-python-headless`, `pyarrow`, `PyYAML`, `jsonschema`, `openai`), and the pinned `sam3` dependency (`facebookresearch/sam3@31cb7e624e4fe95301b1be1d4e809111593d2e45`).

### 3.3 Verify Isolated Sandbox Package Mounts
At runtime, the sandbox launcher mounts the host policy Python runtime and scientific `site-packages` read-only into `/opt/worker-site`. Run this verification command inside the activated policy Conda environment:

```bash
export GALBOT_WORKER_PYTHON="$(realpath "$(which python)")"
export GALBOT_WORKER_SITE_PACKAGES="$(python -c 'import numpy, pathlib; print(pathlib.Path(numpy.__file__).resolve().parent.parent)')"

bwrap --unshare-user --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind "$(dirname "$(dirname "${GALBOT_WORKER_PYTHON}")")" "$(dirname "$(dirname "${GALBOT_WORKER_PYTHON}")")" \
  --ro-bind "${GALBOT_WORKER_SITE_PACKAGES}" /opt/worker-site \
  --setenv PYTHONPATH /opt/worker-site \
  -- "${GALBOT_WORKER_PYTHON}" \
  -c "import numpy, PIL, cv2, scipy; print('sandbox ok:', numpy.__version__, cv2.__version__, scipy.__version__)"
```

If your environment uses symlinked virtualenvs or Conda environments, keep `GALBOT_WORKER_PYTHON` and `GALBOT_WORKER_SITE_PACKAGES` exported during evaluation.

---

## 4. Required Model & Demonstration Assets

Both assets below are **mandatory**:

1. **SAM 3.1 Checkpoint** (`facebook/sam3.1`, file `sam3.1_multiplex.pt`)
   - Expected SHA-256: `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`
2. **Official RoboDojo Demonstrations** (`RoboDojo-Benchmark/RoboDojo` dataset, revision `7289160159f9`)
   - `<GALBOT_OFFICIAL_DEMO_ROOT>/data/` must contain all three sub-trees:
     - `data/RoboDojo/*/arx_x5/preview_video/**`
     - `data/RoboDojo/*/arx_x5/meta/tasks.parquet`
     - `data/RoboDojo_ee_lerobot_v30_video/**`

Download and verify both assets:

```bash
cd <ROBO_DOJO_ROOT>/XPolicyLab/policy/Galbot_RUA

# Default (HuggingFace for both SAM 3.1 and official demonstrations):
bash download_assets.sh --with-demos

# Alternative (ModelScope mirror for SAM 3.1 + HuggingFace for demonstrations):
bash download_assets.sh modelscope --with-demos

# 1. Verify SAM 3.1 SHA-256
sha256sum "${GALBOT_SAM_CHECKPOINT:-./checkpoints/sam3.1_multiplex.pt}"
# Expected: 0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6

# 2. Verify official demonstration layout
ls -d "${GALBOT_OFFICIAL_DEMO_ROOT:-./official_demos}/data/RoboDojo" \
      "${GALBOT_OFFICIAL_DEMO_ROOT:-./official_demos}/data/RoboDojo_ee_lerobot_v30_video"
```

> **Important**: `GALBOT_OFFICIAL_DEMO_ROOT` must point to the **parent directory of `data/`** containing the complete dataset tree shared across all tasks. Do not point it to a single-task subdirectory, and do not omit `RoboDojo_ee_lerobot_v30_video/` (required for accurate gripper contact and grasp keyframe extraction).

---

## 5. LLM API Gateway & Environment Configuration

For official evaluation, we provide a dedicated **OpenAI Responses API compatible gateway endpoint** and credentials. Export the following environment variables in the policy server launch environment:

```bash
# === 1. Provided LLM API Gateway ===
export OPENAI_BASE_URL="https://<PROVIDED_GATEWAY_HOST>/v1"
export OPENAI_API_KEY="<PROVIDED_API_KEY>"

# === 2. Fixed Model & Reasoning Configuration ===
export GALBOT_MODEL="gpt-6.3-astra"
export GALBOT_REASONING_EFFORT="max"
export GALBOT_STRICT_MODEL_MATCH="1"

# === 3. Required Local Assets & Runtime Paths ===
export GALBOT_SAM_CHECKPOINT="<ABS_PATH>/checkpoints/sam3.1_multiplex.pt"
export GALBOT_OFFICIAL_DEMO_ROOT="<ABS_PATH>/official_demos"
export GALBOT_RUN_DIR="<ABS_LOCAL_POSIX_PATH>/galbot_rua_runs"
export GALBOT_CELL_TIMEOUT_S="180"

# === 4. Sandbox Python Mounts (recommended for Conda/venv) ===
export GALBOT_WORKER_PYTHON="$(realpath "$(which python)")"
export GALBOT_WORKER_SITE_PACKAGES="$(python -c 'import numpy, pathlib; print(pathlib.Path(numpy.__file__).resolve().parent.parent)')"
```

### Gateway Connectivity & Network Requirements
- **Protocol**: The policy client uses the standard OpenAI **Responses API** (`/v1/responses`) with **SSE streaming (`stream=true`)**. Connect directly to the provided `OPENAI_BASE_URL`; do **not** interpose a Chat Completions translation proxy or non-streaming buffering reverse proxy.
- **Timeouts & Field Passthrough**: If outbound traffic passes through a corporate proxy or firewall, allow long-lived HTTPS SSE connections with single-request read timeouts of **>= 300 seconds** (600 seconds recommended), and preserve all Responses API payload fields (`reasoning`, `include`, `store`, `parallel_tool_calls`, `prompt_cache_key`).
- **Client Timeout & Retry Defaults**: `DirectResponsesClient` defaults to a 300-second request timeout (`GALBOT_REQUEST_TIMEOUT_S=300`) and up to 8 exponential-backoff retries on transient HTTP 408/409/429/5xx or stream-disconnect errors (`GALBOT_API_MAX_RETRIES=8`).
- **Concurrency Sizing**: Keep total parallel evaluation concurrency at **<= 28 concurrent episodes** (and within the gateway rate-limit quota provided for the evaluation run) to avoid HTTP 429 throttling and upstream queueing delays.

---

## 6. Pre-Evaluation Verification Checklist (5 Steps)

Complete all five checks below before launching full benchmark evaluation.

### Check 1: Unit Tests
```bash
cd <ROBO_DOJO_ROOT>/XPolicyLab/policy/Galbot_RUA
PYTHONPATH=. pytest -q tests/test_public_geometry_and_demo.py
```

### Check 2: SAM 3.1 GPU Inference Smoke Test
```bash
cd <ROBO_DOJO_ROOT>/XPolicyLab/policy/Galbot_RUA
PYTHONPATH=. python - <<'PY'
import os, numpy as np
from galbot_rua.runtime.hosts.sam3_local import LocalSam3

sam = LocalSam3(checkpoint=os.environ["GALBOT_SAM_CHECKPOINT"])
img = np.full((480, 640, 3), 128, dtype=np.uint8)
img[180:300, 260:380] = (220, 40, 40)
res = sam.segment(img, text_prompt="red square", min_score=0.05)
assert res.found and res.mask is not None and res.mask.any(), f"SAM 3.1 failed: {res}"
print("SAM 3.1 GPU smoke OK:", {"score": round(res.score, 4), "box": res.box})
PY
```

### Check 3: LLM Gateway Connectivity & Model Identity Smoke Test
```bash
cd <ROBO_DOJO_ROOT>/XPolicyLab/policy/Galbot_RUA
PYTHONPATH=. python - <<'PY'
from galbot_rua.model_client import DirectResponsesClient

client = DirectResponsesClient()
out, usage = client.decide(
    instructions="Reply with OK only.",
    history=[{"role": "user", "content": [{"type": "input_text", "text": "ping"}]}],
    tools=[],
    reasoning_effort="low",
)
print("Gateway smoke OK:", {"model": client.last_response_model, "id": client.last_response_id, "usage": usage})
PY
```
Verify that the returned `model` matches `gpt-6.3-astra` with no timeout or `ModelIdentityError`.

### Check 4: Offline Protocol & Wiring Check (No Simulator / No API Call)
```bash
cd <ROBO_DOJO_ROOT>/XPolicyLab/policy/Galbot_RUA
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo deposit_coin no-checkpoint arx_x5 joint 0 0 0 <POLICY_CONDA_ENV> <EVAL_CONDA_ENV>
```

### Check 5: Single-Episode End-to-End Canary
Run one lightweight task (for example, `deposit_coin`, `seed=0`) end-to-end and inspect `${GALBOT_RUN_DIR}/ep_*/policy_logs/`:
- `audit-manifest.json` reports `model: "gpt-6.3-astra"`, `model_drift_detected: false`, and non-zero `input_tokens` and `cached_tokens`.
- `turns.jsonl` and `usage.jsonl` are populated without `OfficialDemoRequiredError` or segmentation failures.
- The official RoboDojo evaluator completes cleanly and writes a valid `_result.json`.

---

## 7. Official Evaluation Commands & Runtime Guidelines

### Fixed Configuration (`policy/Galbot_RUA/deploy.yml`)
Keep `policy/Galbot_RUA/deploy.yml` unmodified:
- `policy_name: Galbot_RUA`
- `protocol: ws`
- `env_cfg_type: arx_x5`
- `action_type: joint`
- `eval_batch: false` (single-environment execution; `num_envs` must be `1`)

### Standard Launch Commands

**Option A — Official RoboDojo Wrapper (Recommended)**
```bash
cd <ROBO_DOJO_ROOT>
bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/Galbot_RUA \
  --task "${TASK_NAME}" \
  --ckpt no-checkpoint \
  --policy-env <POLICY_CONDA_ENV> \
  --env-cfg arx_x5 \
  --action-type joint \
  --seed 0

# Summarize completed task results
bash scripts/robodojo.sh summarize
```

**Option B — Direct Policy Script**
```bash
cd <ROBO_DOJO_ROOT>/XPolicyLab/policy/Galbot_RUA
bash eval.sh RoboDojo "${TASK_NAME}" no-checkpoint arx_x5 joint 0 <POLICY_GPU_ID> <ENV_GPU_ID> <POLICY_CONDA_ENV> <EVAL_CONDA_ENV>
```

### Runtime Timeouts & Audit Archival
- **Server cold-start wait**: `eval.sh` waits up to `1200s` for the policy server to load `SAM 3.1` on startup.
- **WebSocket keep-alive polling**: During LLM reasoning, `model.py` emits a `WAIT` heartbeat every `20s` (`poll_s=20.0`), which `deploy.py` transparently polls until actions are ready. Do not treat consecutive `WAIT` responses as a hang.
- **Per-episode wall-clock budget**: Typical episodes complete in **10–25 minutes**; complex long-horizon or high-precision tasks (e.g., `pack_objects_into_box`, `fasten_screws`, `imitate_sorting_sequence`) may require **35–60 minutes**. Configure any outer per-episode timeout to **>= 5400 seconds** (10800 seconds recommended).
- **Audit logs**: Retain `${GALBOT_RUN_DIR}/ep_*/policy_logs/` (`turns.jsonl`, `usage.jsonl`, `audit-manifest.json`) alongside the official RoboDojo `eval_result/` records.

---

## 8. Troubleshooting

| Symptom | Likely Cause | Resolution |
| --- | --- | --- |
| `bwrap: setting up uid map` / permission denied | Container blocks unprivileged user namespaces | Enable `--unshare-user` in container security options and re-run Section 3.1. |
| `ModuleNotFoundError: No module named 'cv2'` (or `scipy`/`numpy`) inside sandbox | Symlinked Conda/venv `site-packages` not auto-mounted | Explicitly export `GALBOT_WORKER_PYTHON` and `GALBOT_WORKER_SITE_PACKAGES` per Section 3.3. |
| `OfficialDemoRequiredError` | `GALBOT_OFFICIAL_DEMO_ROOT` missing, wrong path level, or incomplete download | Point to the parent of `data/` containing both `RoboDojo/` and `RoboDojo_ee_lerobot_v30_video/`. |
| `FileNotFoundError: SAM 3.1 checkpoint not found` or segmentation fails to initialize | `GALBOT_SAM_CHECKPOINT` unset or wrong path | Run `bash download_assets.sh`, explicitly export `GALBOT_SAM_CHECKPOINT`, verify SHA-256, and re-run Check 2. |
| `ModelIdentityError`, HTTP 429, or request timeouts | Gateway URL/model mismatch, proxy buffering SSE, or concurrency above quota | Verify Section 5 settings and concurrency limits; re-run Check 3. |
| `RuntimeError: RoboDojo started N environments` | Batch evaluation enabled or `num_envs > 1` | Keep `eval_batch: false` and `num_envs=1`. |
| CUDA / Vulkan OOM during parallel runs | Too many concurrent `SAM 3.1` + simulator processes on one GPU | Split `policy_gpu_id` and `env_gpu_id` or reduce per-GPU concurrency (~16 GB per combined episode). |
