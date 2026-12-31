# BetaHarness

**Contributor:** Xibei Chen (BetaHarness Team) | **Paper:** TBD | **arXiv:** TBD | **Original code:** This directory and its bundled wheel (third-party attributions in [NOTICE](NOTICE) and [docs/sources.md](docs/sources.md)).

BetaHarness (`Clean-Verify`) is an evaluation-only, hosted-model agent adapter for the RoboDojo Agent Track (`RoboDojo / arx_x5 / joint`, one environment per server). Using only public RGB observations, public proprioception, the official Detail Description, and optional official preview videos, it combines a **first-principles ARX X5 motion controller** (SDK-speed joint/Cartesian interpolation, unified endpoint tracking feedback, confirmed-command gripper hold, explicit pose/symmetry control, and synchronized smooth home), **3D Preview v2** (CAD trajectory overlay and nominal swept-clearance inspection), and **Verify v2.2** (optional official-demo comparison boards and independent public-evidence finish verification).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

| Topic | Document |
|---|---|
| Runtime boundaries, model/API disclosure, tool inventory, and review safeguards | [Agent disclosure](docs/agent_submission.md) |
| Version changelog, control-layer provenance, and independent bench verification | [Development and evaluation log](docs/development_log.md) |
| Adapter verification, Debug runs, and evaluator log diagnostics | [Adapter compatibility](docs/compatibility.md) |
| Wheel source inspection, licenses, and robot/media/software provenance | [Sources](docs/sources.md) |

## Installation

Use a dedicated Linux x86-64 CPython 3.11 policy environment. Place this checkout in a directory named `XPolicyLab` beside the public benchmark `env_cfg/` directory, and keep the simulator in its own environment. Run from the benchmark root:

```bash
conda create -y -n bh-policy python=3.11 pip
conda activate bh-policy
cd XPolicyLab/policy/BetaHarness
bash install.sh
python check_bundle.py
```

`install.sh` verifies the bundled wheel SHA-256, installs the hash-locked binary dependencies, validates the installed package, loads the native CAD preview library and static robot mesh, and configures import roots inside the policy environment. It installs the pinned Codex CLI (`0.167.0`) under `.local/bin/` unless `BETAHARNESS_CODEX_BIN` points to an already installed binary matching the expected digest. Use a fresh environment to avoid OpenCV conflicts; OpenCV requires FFmpeg video support and standard Linux GL/GLib runtime libraries.

**Offline installation.** Supply a directory containing the 37 wheels listed in `frozen/dependencies.sha256`, and place the verified Linux CLI at `../bin/codex` or set `BETAHARNESS_CODEX_BIN` to its absolute path:

```bash
bash install.sh /absolute/path/to/wheels
```

For a separate **Debug-only** client without a simulator, create a second lightweight environment rather than overlaying onto the simulator environment:

```bash
conda create -y -n bh-debug python=3.11 pip
conda run -n bh-debug python -m pip install --only-binary=:all: --require-hashes --no-deps -r requirements-debug.txt
conda run -n bh-debug python -m pip check
```

This policy uses a hosted model (`gpt-6.3-astra`). There is no local checkpoint, learned policy, VLA, external perception server, or SAM service. Pass `demo` as the `ckpt_name` placeholder.

## Data Processing

Unsupported. Evaluation-only adapter; no dataset conversion is required. `process_data.sh` exits with status 2.

## Training

Unsupported. Evaluation-only hosted-model agent; no training or fine-tuning step exists. `train.sh` exits with status 2.

## Model Assets

The only task-side media used by BetaHarness are the official RoboDojo preview videos pinned in [assets/official_demos.json](assets/official_demos.json) (dataset revision `7289160159f99f9a65d3dc56921b053e14676326`). Download them before launching the policy server, or verify an existing local copy:

```bash
# Option 1: download into official/data/RoboDojo (run in bh-policy)
bash download_assets.sh --decode

# Option 2: verify an existing local copy (export the same variable on the policy host)
export BETAHARNESS_DATA_ROOT=/absolute/path/to/data/RoboDojo
bash download_assets.sh --verify-only --decode
```

At runtime, the policy checks `BETAHARNESS_DATA_ROOT` first (when set), then `official/data/RoboDojo`, and finally `<benchmark>/data/RoboDojo`. The runtime never initiates downloads. If a task has no valid three-camera preview triplet (or fails validation), the agent cleanly falls back to current-episode observations only.

## Evaluation

### Gateway configuration and preflight

Set credentials **only on the policy host** through the operator's secret store; no API keys or accounts are bundled.

```bash
export BETAHARNESS_BASE_URL='https://YOUR-AUTHORIZED-GATEWAY/v1'
export BETAHARNESS_API_KEY_ENV=OPENAI_API_KEY
# Supply OPENAI_API_KEY via the operator's environment; do not commit credentials.
export BETAHARNESS_RESULT_DIR="$HOME/bh-output"
python -I preflight.py stack_bowls
python -I -m unittest discover -s tests -v
```

Both actor and optional finish-reviewer roles use `gpt-6.3-astra` with `reasoning_effort: high` and default service tier over a streaming OpenAI-compatible Responses endpoint supporting PNG image inputs, structured JSON outputs, and actor function namespaces (`store=false`). A chat-completions-only endpoint is not sufficient.

The actor keeps one temporary `prompt_cache_key` per episode. `BETAHARNESS_PROMPT_CACHE_KEY=auto` (default) drops the field on an explicit unsupported-parameter response. Use `0` to omit it or `1` to require it. Both clients honor standard HTTPS proxy and CA settings (`HTTPS_PROXY`, `NO_PROXY`, `SSL_CERT_FILE`, `SSL_CERT_DIR`) with certificate verification enabled. Loopback connections bypass proxies and redirects are disabled.

`preflight.py` validates local configuration, native libraries, demo decoding, and file digests offline without contacting the API; pass `--allow-missing` to exercise the no-demo fallback.

### Same-machine launch

Run from `XPolicyLab/policy/BetaHarness`. The policy server runs on CPU plus external API calls; simulator GPUs are managed by the caller.

```bash
# Official XPolicyLab Debug check (RGB and framework-encoded JPEG)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls demo arx_x5 joint 0 0 0 bh-policy bh-debug
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo stack_bowls demo arx_x5 joint 0 0 0 bh-policy bh-debug

# Simulation evaluation
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo "$TASK" demo arx_x5 joint 0 0 0 bh-policy "$SIM_ENV"
```

### Split-machine deployment and server lifecycle

Follow the [shared XPolicyLab deployment guide](../../README.md) using `setup_eval_policy_server.sh` and `setup_eval_env_client.sh` with matching public task arguments. Restrict WebSocket access to the authorized evaluation client.

- `deploy.py` invokes only `reset`, `update_obs`, and `get_action` on the policy client and `get_obs`, `take_action`, and `is_episode_end` on `TASK_ENV`.
- For long reasoning turns, the paired server/client scripts enable 55-second pending replies (`BETAHARNESS_PUBLIC_POLL=1`): `deploy.py` consumes an empty pending reply without calling `take_action` or re-sending the observation.
- After an explicit policy finish, the worker retires and the adapter emits stationary joint holds until native episode termination; only the native evaluator determines episode completion and score.
- Each WebSocket server binds to a single evaluation ID; stop the client first and start a fresh policy server for each independent evaluation run.

## Configuration

Additional `deploy.yml` keys beyond the standard XPolicyLab fields:

| Key | Value / Default | Meaning |
|---|---|---|
| `action_type` | `joint` | Dual ARX X5 joint-space action targets (14 values total: 6 arm joint targets and 1 normalized gripper target per arm) |
| `eval_batch` | `false` | Single environment per policy server |
| `request_timeout_s` | `3060.0` | Recommended client RPC timeout ceiling (s) |
| `budget_s` | `3000` | Per-episode policy worker wall-clock budget starting at first observation (s) |
| `robot` | `robodojo_xpl_rgb` | Public dual-X5 RGB interface (no depth, no simulator state) |
| `primitives` | `no-vla` | General Python control/preview tools; no VLA checkpoint |
| `runtime` | `codex` | Pinned Codex CLI (`0.167.0`) actor transport |
| `model` | `gpt-6.3-astra` | Hosted model identifier for both actor and reviewer |
| `reasoning_effort` | `high` | Reasoning effort sent to the Responses endpoint |
| `capture_lag` | `0` | Current-step RGB capture alignment |
| `v2_flags` | `compliant_base,preview_v2` | Fixed task-general profile (clean-room X5 control + `3D Preview v2`) |
| `images` | `on-demand` | On-demand attachment of preview/reference/history PNGs |
| `feedback` | `pure` | Public execution feedback only (no evaluator hints) |
| `result_dir` | `./results` | Reference output directory label; runtime output path is controlled by `BETAHARNESS_RESULT_DIR` (default `./results`) |

## Notes

- **What the agent sees**: three public RGB camera streams, dual-arm joint positions and normalized gripper openings, optional public end-effector poses/calibration, the official `detailed_instruction`, and (when present) the current task's official preview MP4 triplet. It never sees the seed, layout identifier, simulator ground-truth state, hidden step limits, or evaluator/reward code.
- **Image-decoding and boundary greps (`CONTRIBUTING.md` compliance)**: `XPolicyLab` decodes all environment observations on the server; `policy/BetaHarness/*.py` and `tests/*.py` have `0` hits for `cv2.imdecode`, `cv2.imencode`, `COLOR_BGR2RGB`, `COLOR_RGB2BGR`, `np.frombuffer`, `Image.open`, `step_lim`, `take_action_cnt`, `end_flag`, and `reward_manager`. Across all 47 bundled wheel modules, the only two image-helper hits are: (1) `betaharness/demo_reference.py:124` (`cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)` immediately after `cv2.VideoCapture.grab()/retrieve()` strictly for decoding local official MP4 preview videos, matching the `CONTRIBUTING.md` media-adapter exception); and (2) `betaharness/openai_runtime.py:87` (`Image.open(io.BytesIO(data))` strictly for downscaling internal agent-encoded PNG attachments).
- **Robot, camera, and software constants**: Kinematics, joint limits, speed references, gripper span, and link geometry derive strictly from public specifications (`X5A.urdf`, `Assets/Robots/x5/robot_config.yml`, `env_cfg/robot/dual_x5.yml`, ARX5 SDK `config.h`, and public link STL meshes; see [docs/sources.md](docs/sources.md)). Same-frame public camera calibration matrices take precedence whenever present; nominal fallback camera parameters in `robodojo_sight.py` match the public RoboDojo camera configuration (`env_cfg/camera/camera_config.yml`, `env_cfg/camera/template.py`, `env_cfg/arx_x5.yml`). General task-agnostic software engineering choices (control bench interval, 2D demo-board cropping, read-only history frame indexing, and RGB operating guidelines) are documented separately in [docs/sources.md](docs/sources.md).
- **Model version auditing and runtime budget**: Because `gpt-6.3-astra` is a hosted model alias without a downloadable weight hash, per-episode diagnostics record timestamps, delivery events, usage, and provider-returned `model` and optional `system_fingerprint` in `upstream.jsonl`, alongside configured `model` and `reasoning_effort` in `result.json`, for cross-episode consistency auditing. Under standard official concurrency (`3 × 8 × 1 = 24` parallel environments), full benchmark evaluation completes well within the 72-hour official window.
- Inspect per-episode records (`standard.json`, `host-ledger.json`, `trajectory-previews.jsonl`, `verification.jsonl`, `upstream.jsonl`, `result.json`) as documented in [docs/compatibility.md](docs/compatibility.md).
