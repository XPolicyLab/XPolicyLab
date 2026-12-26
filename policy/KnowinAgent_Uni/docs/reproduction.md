# Reproduction Guide

The commands are in the policy [README](../README.md). This page is the same procedure from a fresh machine, with the checks each script actually performs. All paths are relative to `XPolicyLab/policy/KnowinAgent_Uni/` unless stated.

There is no training step. `train.sh` prints that and exits. `process_data.sh` does not convert a dataset. With `KNOWIN_AGENT_DEMO_VIDEO_ROOT` unset it exits immediately. With the variable set, it verifies that the directory exists with no symlinks, no trajectory/state files (`.parquet`, `.h5`, `.hdf5`, `.npz`, `.pt`, `.pth`, or `.pkl`), valid MP4 `ftyp` headers strictly under `<task>/arx_x5/preview_video/`, and matching SHA-256 checksums if `preview_manifest.json` is present.

## Workspace

The adapter expects the standard RoboDojo layout, with XPolicyLab as the `XPolicyLab/` submodule and this directory copied to `XPolicyLab/policy/KnowinAgent_Uni/`:

```text
RoboDojo/                       # contains scripts/eval_policy.sh and env_cfg/
└── XPolicyLab/                 # contains setup_policy_server.py and utils/
    └── policy/KnowinAgent_Uni/
```

`eval.sh` takes the XPolicyLab checkout from `XPOLICYLAB_ROOT`, or `../..` when unset, and exits with `set XPOLICYLAB_ROOT to the XPolicyLab checkout` if that directory lacks `setup_policy_server.py` or `utils/`. The RoboDojo root is `ROBODOJO_ROOT`, or the parent of the XPolicyLab checkout.

## Offline tests

Python 3.10 or newer:

```bash
cd runtime
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev,vision]"
pytest -q
```

`pytest` runs `runtime/tests/` only. It does not start the simulator, Docker, perception services, or the model API.

## Official episode

```bash
export EVAL_PYTHON=/path/to/robodojo/env/bin/python   # RoboDojo evaluation interpreter
export SERVER_PYTHON="${EVAL_PYTHON}"                  # policy-server interpreter
export TASK=stack_blocks
export POLICY_GPU=0                                    # MoGe-3 and SAM3
export ENV_GPU=0                                       # simulator
export KNOWIN_AGENT_CODEX_HOME="${HOME}/.codex-knowin"
export KNOWIN_AGENT_DEMO_VIDEO_ROOT=""                 # optional

bash install.sh "${EVAL_PYTHON}" "${SERVER_PYTHON}"
PYTHON=python3.12 bash services/install_services.sh --fetch-weights
docker build --build-arg CODEX_VERSION=0.177.3 -f services/client.Dockerfile -t knowin-agent-codex:local services
python3 services/omni_imgwin_gw.py >"${TMPDIR:-/tmp}/knowin-omni-gw.log" 2>&1 &
```

`install.sh` installs the XPolicyLab websocket server/client dependencies (`websockets`, `msgpack`, `msgpack-numpy`, `pyyaml`, `pydantic`, plus `numpy`, `opencv-python-headless`, and `h5py` when absent, pinning any existing `numpy` version so simulator packages are preserved) into both interpreters, installs `pillow` (when absent) and `runtime/` with `--no-deps` into the policy-server interpreter, and verifies both server and client imports.

`install_services.sh` requires Python 3.12. It builds `services/.venv-moge3` and `services/.venv-sam3` with `torch==2.9.1` and `torchvision==0.24.1` from the CUDA 12.8 index. `--fetch-weights` runs `download_checkpoint.sh`, which downloads the pinned checkpoints into `services/weights/` and refuses a file whose SHA-256 does not match:

| Role | Repository | Revision | File | SHA-256 |
| --- | --- | --- | --- | --- |
| Depth | `Ruicheng/moge-3-vitg` | `6ef26c5a4b4148dab5ccaacdb08b72dc66380475` | `model.pt` | `ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c` |
| Segmentation | `facebook/sam3` | `3c879f39826c281e95690f02c7821c4de09afae7` | `sam3.pt` | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |

The Docker image installs `@openai/codex@0.177.3` on Node 22. `test_config.json` references the tag `knowin-agent-codex:local`.

The optional gateway listens on `127.0.0.1:18765` and forwards to `https://api.openai.com:443` (override via `OMNI_UPSTREAM_HOST`). Codex is configured to call `http://omni-gw.local:18765/v1`. The container proxy accepts that hostname only when `omni-gw.local:18765` is in `isolation.allowed_hosts`. Write both files, then start the episode:

```bash
mkdir -p "${KNOWIN_AGENT_CODEX_HOME}"
cat >"${KNOWIN_AGENT_CODEX_HOME}/config.toml" <<'EOF'
model = "gpt-6.3-astra"
model_provider = "responses_gw"
model_reasoning_effort = "xhigh"

[model_providers.responses_gw]
name = "responses_gw"
base_url = "http://omni-gw.local:18765/v1"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
EOF
cat >"${TMPDIR:-/tmp}/knowin-agent-isolation.json" <<'EOF'
{
  "kind": "docker",
  "image": "knowin-agent-codex:local",
  "internal_network": "knowin-agent-internal",
  "allowed_hosts": ["omni-gw.local:18765"]
}
EOF
export KNOWIN_AGENT_AGENT_ISOLATION="${TMPDIR:-/tmp}/knowin-agent-isolation.json"

# Place your own Codex auth.json in ${KNOWIN_AGENT_CODEX_HOME} before this command.
if [[ -n "${KNOWIN_AGENT_DEMO_VIDEO_ROOT}" ]]; then
  bash process_data.sh
fi
bash eval.sh RoboDojo "${TASK}" none arx_x5 joint 0 \
  "${POLICY_GPU}" "${ENV_GPU}" "${SERVER_PYTHON}" "${EVAL_PYTHON}"
```

`eval.sh` arguments, in order: benchmark name (`RoboDojo`), task name, checkpoint name (`none`, not read), environment config (`arx_x5`), action type (`joint`), seed, policy GPU, simulator GPU, policy-server environment, evaluation environment. Each environment argument may be a Python path, a virtualenv directory, or a conda environment name; the evaluation environment may also be the literal `uv` (meaning `${ROBODOJO_ROOT}/.venv`).

On `EVAL_ENV_TYPE=sim` the script starts both perception services, starts `setup_policy_server.py`, waits up to 1800 seconds, then runs the RoboDojo client. The client exports `OMNI_KIT_ACCEPT_EULA=YES` when it activates a virtualenv. Scores are produced by the official evaluator.

Service logs: `${TMPDIR:-/tmp}/knowin-agent-services/depth.log` and `sam3.log`. Episode traces: `KNOWIN_AGENT_TRACE_DIR`, or `${TMPDIR:-/tmp}/knowin_agent_traces/` on the policy server when that variable is unset. `test_config.json` sets the model, reasoning effort, Docker image, and the hang guards (10800 s wall clock, 400 decisions, 240 executions, 8 resumes, 12000 s tool timeout). Episode step limits are never read or exposed; termination is governed exclusively by the evaluator's public `is_episode_end()`.

## Preview videos

The **only** permitted source for `KNOWIN_AGENT_DEMO_VIDEO_ROOT` is the official Hugging Face dataset [`RoboDojo-Benchmark/RoboDojo`](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) (revision `72891601`, official `preview_video/*.mp4` files under `data/`). External or custom videos are prohibited. The reader searches `<root>/<task>/arx_x5/preview_video/` and `<root>/RoboDojo/<task>/arx_x5/preview_video/`. A name ending in `_random` also searches the name with that suffix removed. The head file must be a regular file with an `ftyp` header, named `cam_head.mp4`, `head.mp4`, or `episode_*_cam_head.mp4`. Wrist files use `cam_left_wrist.mp4` / `left_wrist.mp4` / `episode_*_cam_left_wrist.mp4` and `cam_right_wrist.mp4` / `right_wrist.mp4` / `episode_*_cam_right_wrist.mp4`. Symlinks are rejected. Run `bash process_data.sh` before evaluation to verify directory layout, absence of symlinks/trajectory files, and optional `preview_manifest.json` SHA-256 hashes. Decoding uses OpenCV, then `ffmpeg` and `ffprobe`.

`services/omni_imgwin_gw.py` exposes `http://127.0.0.1:18765/health` with `observed_models`, `observed_fingerprints`, and `model_drift_detected` to monitor upstream provider-side model changes during a run.

## Debug wiring

`EVAL_ENV_TYPE=debug` skips the perception services and does not call the model. The XPolicyLab debug client exchanges joint holds and the adapter writes `debug.json`. `KNOWIN_AGENT_DRY_RUN=1` is accepted only in this mode. Add `DEBUG_OBS_ENCODED=1` to make the debug client send encoded camera images.

```bash
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo "${TASK}" none arx_x5 joint 0 \
  "${POLICY_GPU}" "${ENV_GPU}" "${SERVER_PYTHON}" "${EVAL_PYTHON}"
```

## When a step stops

| Message | Where to look |
| --- | --- |
| `set XPOLICYLAB_ROOT to the XPolicyLab checkout` | The directory is not at `XPolicyLab/policy/KnowinAgent_Uni/`, or `XPOLICYLAB_ROOT` lacks `setup_policy_server.py` / `utils/` |
| `Python 3.12 is required` | `PYTHON` passed to `install_services.sh` is not 3.12 |
| `checkpoint SHA-256 mismatch` | The downloaded weight does not match the pin; delete `services/weights/` and run `download_checkpoint.sh` again |
| `Service startup failed` | `depth.log` or `sam3.log` under the service log directory |
| `policy server failed to start` | The wait exceeded 1800 seconds, or the server process exited |
| `non-video trajectory/state file found` | `KNOWIN_AGENT_DEMO_VIDEO_ROOT` contains a trajectory file |
