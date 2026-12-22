# TwinRUA installation and verification

Run every command below from the **XPolicyLab root**. Use a separate shell for the SAM3 service. The evaluation launcher is `policy/TwinRUA/eval.sh`. If you change into `policy/TwinRUA/`, use `bash eval.sh` there.

## Prerequisites

- Use Linux x86-64 and a Python 3.11 or 3.12 policy environment. The examples use Python 3.12. Keep RoboDojo's simulator environment separate.
- The checkout must sit at `<workspace>/XPolicyLab/` alongside `<workspace>/env_cfg/`. The model reads `arx_x5.yml`, robot dimensions and the referenced simulation configuration from that tree, including in debug mode. Copy the matching tree to a separate policy host as well.
- Put a C99 compiler named `cc` on `PATH`. [projection.py](runtime/twin_rua/services/twin/projection.py) invokes `cc -std=c99` with additional build flags to compile `raster.c` when the shared library is absent.
- Use a host with Linux Landlock ABI 4 or later for both filesystem and TCP controls. Check the ABI in the actual policy environment below.
- Official evaluation also needs the ARX-X5 assets, model API access and local SAM3 on a CUDA-capable NVIDIA GPU.

## Policy environment

```bash
conda create -n twinrua-policy python=3.12 -y
conda activate twinrua-policy
bash policy/TwinRUA/install.sh
python -m pip check
```

[install.sh](install.sh) installs XPolicyLab and `policy/TwinRUA/runtime/` in editable mode, including the `xpolicylab,twin,robodojo,benchmarks` extras. It prints the imported `twin_rua` path. Expect it to end in `policy/TwinRUA/runtime/twin_rua/__init__.py`. Leave `TWIN_RUA_SRC` unset for the submission. An explicit override must point to a runtime containing `pyproject.toml`.

### Codex sandbox preflight

Ubuntu 24.04 can restrict unprivileged user namespaces. On those hosts Bubblewrap in `codex-cli 0.147.0` fails to configure loopback before the Operator's shell starts. The [Landlock launcher](runtime/twin_rua/agents/codex/landlock_exec.py) applies kernel rules before starting each Codex app-server. Shells and Python processes inherit them. This needs no namespace setup or AppArmor changes.

```bash
python -c 'from twin_rua.agents.codex.landlock_exec import abi_version; print(abi_version())'
```

Expect ABI 4 or higher for both filesystem and TCP controls. ABI 1–3 apply filesystem rules only. On ABI 0 the launcher warns on stderr and runs both roles without Landlock or an SDK sandbox. On supported kernels setup errors stop launch unless `TWIN_RUA_LANDLOCK_OPTIONAL=1` explicitly allows an unconfined fallback. Leave it unset for evaluation.

The Operator can read session inputs and write to `work/`, session `scratch/`, its Codex state and isolated XDG directories. `TMPDIR`, `TMP` and `TEMP` point to `scratch/.tmp/`. Zsh uses `TMPPREFIX` there for heredocs, and Matplotlib uses its own subdirectory. The Maintainer writes to a separate `maintainer-home/`. Keep these directories separate from executable runtime trees. See the [full filesystem and TCP rules](docs/submission_compliance.md#codex-process-isolation) for device access, allowed ports and limits.

## ARX-X5 geometry

The usual asset directory is `<workspace>/Assets/Robots/x5/`. Check for nonempty `X5A.urdf`, `curobo.yml`, nine link STL meshes and two camera GLB meshes.

```bash
bash policy/TwinRUA/download_checkpoint.sh
```

For a separate policy host, stage the same 13 files from a mounted or copied asset directory.

```bash
python policy/TwinRUA/tools/download_assets.py --stage-x5-from /path/to/RoboDojo/Assets/Robots/x5
python policy/TwinRUA/tools/download_assets.py --verify-x5
```

The verifier prefers a staged `policy/TwinRUA/calibration/X5A.urdf` over the workspace copy. Episode startup also supports an explicit `x5_urdf_path` or `TWIN_RUA_X5_URDF` first and checks the chosen asset directory. Do not commit generated `policy/TwinRUA/calibration/`.

## Local SAM3

Official evaluation uses local SAM3. Request access to [facebook/sam3](https://huggingface.co/facebook/sam3) and authenticate with Hugging Face. The downloader defaults to revision `3c879f39826c281e95690f02c7821c4de09afae7` for `sam3.pt`. Keep this revision for reproduction.

In the service shell, use Python 3.12 and the following direct setup. Install the embedded package without the policy extras here so the service can use `opencv-python`. The example uses the CUDA 12.8 PyTorch wheels.

```bash
conda create -n twinrua-sam3 python=3.12 -y
conda activate twinrua-sam3
python -m pip install -e policy/TwinRUA/runtime
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0 torchvision==0.22.0
python -m pip install sam3==0.1.4 einops decord opencv-python psutil
python policy/TwinRUA/tools/download_assets.py --sam3
python -m twin_rua.services.perception.server \
  --checkpoint policy/TwinRUA/checkpoints/sam3/sam3.pt \
  --cuda-device 0 --host 127.0.0.1 --port 18762 \
  --max-batch-size 32 --batch-wait-ms 5
```

Leave the server running. In the policy shell, check readiness and set the endpoint.

```bash
export TWIN_RUA_SAM_URL=http://127.0.0.1:18762
curl --fail --noproxy 127.0.0.1 "$TWIN_RUA_SAM_URL/healthz"
```

An explicit `sam3_url` in [deploy.yml](deploy.yml) takes precedence. With `sam3_url: null` and no environment URL, the planner receives `--no-sam3`. This degraded mode is unvalidated for task performance.

## API access

The policy server checks `TWIN_RUA_API_KEY`, then `DEEPSEEK_API_KEY`, then the file named by `TWIN_RUA_API_KEY_FILE`. There is no `OPENAI_API_KEY` fallback. Set the key outside the repository. For file-based access, leave the first two variables unset.

```bash
export TWIN_RUA_API_KEY_FILE=/path/to/private/key-file
```

Direct DeepSeek Files uploads request a 14400 s lifetime. An optional shared broker requests 86400 s. For broker mode, supply `TWIN_RUA_API_KEY` in the broker shell and start the broker in the policy environment.

```bash
python -m twin_rua.provider.backends.deepseek.file_broker \
  --host 127.0.0.1 --port 19118 --state-dir /path/to/broker-state --namespace evaluation
```

Set `TWIN_RUA_DEEPSEEK_FILES_BROKER_URL=http://127.0.0.1:19118` and `TWIN_RUA_DEEPSEEK_FILES_STATE_DIR` in each worker's environment. Use a separate writable parent directory for each worker because the Maintainer and Visual Critic create sibling state directories. See the [role settings](docs/submission_compliance.md#model-requests).

## Preflight verification

Run these checks in the active policy environment.

```bash
for f in policy/TwinRUA/*.sh policy/TwinRUA/tools/*.sh; do bash -n "$f" || exit 1; done
python -m py_compile policy/TwinRUA/*.py policy/TwinRUA/tools/*.py
python -m compileall -q policy/TwinRUA/runtime/twin_rua
diff -rq policy/TwinRUA/runtime/skills policy/TwinRUA/runtime/twin_rua/resources/skills

for encoded in 0 1; do
  EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED="$encoded" \
    bash policy/TwinRUA/eval.sh RoboDojo debug api arx_x5 joint 0 0 0 "$CONDA_PREFIX" "$CONDA_PREFIX"
done
```

Both debug runs should reach `[MAIN] eval finished` without tracebacks. These CPU checks cover plain RGB and server-side decoding of encoded camera buffers. They skip the planner, external API, SAM3 and simulator. For the simulator command, see [Evaluation](README.md#evaluation).
