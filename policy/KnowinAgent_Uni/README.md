# KnowinAgent_Uni

**Contributor:** [zcyverygood](https://github.com/zcyverygood) | **Paper:** [Technical Report (arXiv:2612.01893)](https://arxiv.org/abs/2612.01893) | **arXiv:** [2612.01893](https://arxiv.org/abs/2612.01893) | **Project Page:** [KnowinAgent-for-RoboDojo](https://robo-harness.github.io/KnowinAgent-for-RoboDojo/) | **Original code:** [KnowinAgent-RoboDojo](https://github.com/Robo-Harness/KnowinAgent-RoboDojo) (runtime bundled in `runtime/knowin_agent/`)

`KnowinAgent_Uni` (**KnowinAgent-Uni** `v1.1`, `knowin-agent` `1.1.0`) is an eval-only coding-agent entry for the RoboDojo Agent Track (`bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`). In each episode an isolated Codex CLI agent (`gpt-6.3-astra`, reasoning `xhigh`) reads the three RGB cameras, proprioception and the task's official detailed instruction, and writes Python against a general robotics SDK whose end-effector motions become joint targets through ARX X5 inverse kinematics. `runtime/` holds the agent package (`knowin_agent`) and its offline tests; `services/` holds the two local perception services (MoGe-3 depth, SAM3 segmentation).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

The agent runs inside the XPolicyLab policy server (`model.py`) and communicates with the RoboDojo evaluation client (`deploy.py`) strictly over the standard XPolicyLab WebSocket RPC protocol (`reset` / `update_obs` / `get_action`). Deployment uses a policy-server Python environment, the RoboDojo evaluation environment, two Python 3.12 environments for the perception services, Docker, and a Codex home with your own credentials.

```bash
cd XPolicyLab/policy/KnowinAgent_Uni
bash install.sh <eval_env_python> [<policy_server_python>]
PYTHON=python3.12 bash services/install_services.sh --fetch-weights
docker build --build-arg CODEX_VERSION=0.177.3 -f services/client.Dockerfile -t knowin-agent-codex:local services
```

- `install.sh` installs XPolicyLab WebSocket server/client dependencies (`websockets>=14`, `msgpack`, `msgpack-numpy`, `pyyaml`, `pydantic`, plus `numpy`, `opencv-python-headless`, and `h5py` when absent, preserving any existing `numpy` version) into both interpreters, installs `pillow` (when absent) and `runtime/` (`--no-deps`) into the policy-server interpreter (default: the evaluation interpreter), and verifies both server and client imports. OpenCV is optional for preview video decoding (falls back to `ffmpeg`/`ffprobe`).
- `services/install_services.sh` creates `services/.venv-moge3` and `services/.venv-sam3` with `torch==2.9.1` / `torchvision==0.24.1` (CUDA 12.8 wheels). It refuses any interpreter other than Python 3.12. `--fetch-weights` runs `download_checkpoint.sh` (see Model Assets).
- The Docker image installs `@openai/codex@0.177.3` on Node 22; `test_config.json` refers to the tag `knowin-agent-codex:local`.

## Data Processing

Unsupported: eval-only entry, no dataset conversion and no LeRobot data. `process_data.sh` only checks an optional directory of official RoboDojo preview RGB videos sourced exclusively from Hugging Face [`RoboDojo-Benchmark/RoboDojo`](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) (pinned revision `72891601`, `preview_video/*.mp4` files only; external or custom videos are prohibited). With `KNOWIN_AGENT_DEMO_VIDEO_ROOT` unset it exits immediately; with it set, it rejects symlinks, trajectory/state files (`.parquet`, `.h5`, `.hdf5`, `.npz`, `.pt`, `.pth`, `.pkl`), and any `.mp4` outside `<task>/arx_x5/preview_video/`, and verifies SHA-256 checksums if `preview_manifest.json` is present.

```bash
KNOWIN_AGENT_DEMO_VIDEO_ROOT=/path/to/preview_videos bash process_data.sh
```

## Training

Unsupported: eval-only entry, no network is trained or finetuned. `train.sh` prints that and exits. The perception services use the unmodified public checkpoints listed under Model Assets.

## Evaluation

Before the first episode, start the model gateway and write the Codex configuration (Configuration lists every variable):

```bash
# Optional loopback image-window gateway: listens on 127.0.0.1:18765, forwards to https://api.openai.com:443 (override via OMNI_UPSTREAM_HOST).
python3 services/omni_imgwin_gw.py >"${TMPDIR:-/tmp}/knowin-omni-gw.log" 2>&1 &

# Private Codex home with your own auth.json (never committed).
export KNOWIN_AGENT_CODEX_HOME="${HOME}/.codex-knowin"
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

# The container proxy reaches the gateway only when its authority is listed.
cat >"${TMPDIR:-/tmp}/knowin-agent-isolation.json" <<'EOF'
{
  "kind": "docker",
  "image": "knowin-agent-codex:local",
  "internal_network": "knowin-agent-internal",
  "allowed_hosts": ["omni-gw.local:18765"]
}
EOF
export KNOWIN_AGENT_AGENT_ISOLATION="${TMPDIR:-/tmp}/knowin-agent-isolation.json"
```

Then, from this directory:

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> joint <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
# Example
bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 <policy_env> <eval_env>

# Offline wiring check: no simulator, no perception services, no model calls
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

- `ckpt_name` is not read; pass `none`. `<policy_env>` and `<eval_env>` may each be a conda environment name, a virtualenv directory, or a path to a `python` executable; `<eval_env>` may also be `uv`, meaning `${ROBODOJO_ROOT}/.venv`.
- `eval.sh` keeps the standard 10 arguments and flow of `policy/demo_policy/eval.sh`. Differences: in `sim` mode the policy-server script first starts both perception services on `<policy_gpu_id>` (skip with `KNOWIN_AGENT_START_SERVICES=0`); the server is waited for up to 1800 s; the server runs in its own process group so cleanup stops the whole tree; and the client calls RoboDojo's `scripts/eval_policy.sh` directly when `<eval_env>` is a virtualenv.
- `deploy.py` follows `policy/demo_policy/deploy.py` directly: it calls `model_client.call(func_name="reset")`, streams observations via `model_client.call(func_name="update_obs", obs=obs)`, requests action chunks via `model_client.call(func_name="get_action")`, validates every chunk with `validate_action_chunk(actions, TASK_ENV)`, and interacts with `TASK_ENV` strictly through its public `is_episode_end()`, `get_obs()`, and `take_action()` methods (with a final `reset` on episode exit so the server tears down the episode container cleanly).
- `model.py` hosts the per-episode agent worker over `RpcRoboDojoBackend` in `sim` mode (emitting 1-step action chunks, with 1-tick locked joint-hold keepalive ticks whenever a reasoning turn exceeds `KNOWIN_AGENT_WS_KEEPALIVE_S`, default `90 s`, safely under the `120 s` WebSocket request timeout) and returns 1-step joint-hold chunks `[hold]` in `debug` mode.
- Scores are written by the official evaluator; the adapter does not compute them. Episode traces go to `KNOWIN_AGENT_TRACE_DIR` (or `${TMPDIR:-/tmp}/knowin_agent_traces/` when unset) on the policy server.

## Model Assets

There are no trained policy weights. The only checkpoints are two unmodified public perception models, pinned by revision and SHA-256 and checked again at every service start:

```bash
bash download_checkpoint.sh [<python with huggingface_hub>]   # writes services/weights/
```

| Role | Repository | Revision | File | SHA-256 |
| --- | --- | --- | --- | --- |
| Depth | `Ruicheng/moge-3-vitg` | `6ef26c5a4b4148dab5ccaacdb08b72dc66380475` | `model.pt` | `ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c` |
| Segmentation | `facebook/sam3` | `3c879f39826c281e95690f02c7821c4de09afae7` | `sam3.pt` | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |

## Configuration

`deploy.yml` has the standard key set only; `action_type` defaults to `joint`. The episode configuration is `test_config.json`: model `gpt-6.3-astra`, reasoning `xhigh`, Docker isolation with image `knowin-agent-codex:local`, and hang guards (10800 s wall clock, 400 decisions, 240 program executions, 8 resumes, 12000 s MCP tool timeout). Episode step limits are never read or exposed to the agent; termination is governed exclusively by the evaluator's public `is_episode_end()`.

| Variable | Role |
| --- | --- |
| `KNOWIN_AGENT_CODEX_HOME` | Policy-server directory with `auth.json` and `config.toml`; default `~/.codex` |
| `KNOWIN_AGENT_AGENT_ISOLATION` | Policy-server JSON file that replaces `agent.isolation` in `test_config.json` |
| `KNOWIN_AGENT_CODEX_BIN` | Codex binary on the policy server, default `codex` |
| `KNOWIN_AGENT_PYTHON` | Python for the agent's MCP subprocess, default the policy-server interpreter |
| `KNOWIN_AGENT_MODEL` / `KNOWIN_AGENT_EFFORT` | Override `agent.model` / `agent.effort` |
| `KNOWIN_AGENT_DEMO_VIDEO_ROOT` | Optional root of official preview `.mp4` videos on the policy server |
| `KNOWIN_AGENT_TRACE_DIR` | Episode trace directory on the policy server |
| `KNOWIN_AGENT_WS_KEEPALIVE_S` | Policy-server keepalive hold interval during long reasoning turns, default `90` s |
| `KNOWIN_AGENT_DEPTH_URL` / `KNOWIN_AGENT_SAM3_URL` | Service URLs, default `http://127.0.0.1:8034` / `:8035` |
| `KNOWIN_AGENT_DEPTH_MODE` | `service` (default) or `none` |
| `KNOWIN_AGENT_START_SERVICES` | `0` skips launching the perception services |
| `KNOWIN_AGENT_LAUNCH_PYTHON` | Python that runs `eval.sh`'s server wrapper, default `python3` |
| `XPOLICYLAB_ROOT` / `ROBODOJO_ROOT` | Override the XPolicyLab checkout (default `../..`) and the RoboDojo root (default its parent) |
| `OMNI_GW_HOST` / `OMNI_GW_PORT` / `OMNI_UPSTREAM_HOST` | Gateway bind address (default `127.0.0.1:18765`) and upstream (default `api.openai.com`) |

## Notes

- **Model and API.** Codex CLI `0.177.3` runs `gpt-6.3-astra` against any OpenAI-compatible Responses API endpoint (default `api.openai.com`), optionally via the loopback image-window gateway `services/omni_imgwin_gw.py`. The gateway forwards requests unchanged up to 48 `input_image` items; above that it keeps the first 6 images and replaces the oldest intermediate images, in batches of 24, with a fixed text placeholder. It adds no other content. Sampling parameters are provider defaults. A Visual Critic (fresh Codex session, same model, reasoning `high`, no tools, at most 2 calls per episode, 300 s timeout) may review the final scene.
- **Version pinning, drift monitoring, and evaluator access.** `gpt-6.3-astra` is a provider-side alias without a dated snapshot, so the served backend may change over time. Every Codex session records the reported model name in the host-private audit log, and `services/omni_imgwin_gw.py` passively inspects upstream response metadata (`model` and `system_fingerprint`) without altering forwarded payloads, exposing `observed_models`, `observed_fingerprints`, and `model_drift_detected` on `/health` and emitting `[gw][MODEL_DRIFT_WARNING]` if either changes mid-run. Any detected mid-run change is logged and disclosed alongside the evaluation record rather than selectively discarding or re-running episodes. The model is not deterministic, so a layout can end differently on another run. Official evaluators may point to any OpenAI-compatible Responses API endpoint via `OMNI_UPSTREAM_HOST` and `KNOWIN_AGENT_CODEX_HOME/config.toml`; for official RoboDojo leaderboard certification, dedicated test API credentials/quota will be privately provided to the evaluation committee upon request.
- **What the agent sees & camera calibration constants.** RGB from `cam_head`, `cam_left`, `cam_right`; joint states, end-effector poses and gripper openings; camera calibration when the evaluator provides it; and `extra_info["detailed_instruction"]`. It never reads depth, step limits, internal step counters, internal flags, the seed, the layout, simulator object states, reward managers or success flags. `deploy.py` accesses `TASK_ENV` strictly via `is_episode_end()`, `get_obs()`, and `take_action()`, communicating with the policy server exclusively through `model_client` RPC. When `TASK_ENV.get_obs()` omits `camera_calibration` (as under official `env_cfg/arx_x5.yml` with `intrinsic_matrix: false, extrinsic_matrix: false`), the runtime falls back strictly to static hardware constants in `runtime/knowin_agent/backends/robodojo/rig_constants.json` derived from public RoboDojo files (`env_cfg/arx_x5.yml`, `env_cfg/camera/camera_config.yml`, `env_cfg/camera/template.py`, `X5A.urdf`) paired with online `t=0` proprioceptive base calibration—no per-episode privileged or randomized state is ever read. This matches the question raised in [RoboDojo issue #102 (Q9)](https://github.com/RoboDojo-Benchmark/RoboDojo/issues/102); should the committee rule against static calibration constants derived from public config files, we will adjust accordingly.
- **Preview videos.** When `KNOWIN_AGENT_DEMO_VIDEO_ROOT` is set, the **only** permitted source is the official Hugging Face dataset [`RoboDojo-Benchmark/RoboDojo`](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) (revision `72891601`, official `preview_video/*.mp4` files under `<root>/<task>/arx_x5/preview_video/` or `<root>/RoboDojo/<task>/arx_x5/preview_video/`; a `_random` task also checks its base task name). External or custom videos are prohibited. `process_data.sh` enforces directory layout, rejects symlinks and non-`.mp4` trajectory files, and verifies `preview_manifest.json` SHA-256 checksums when present. Skills synthesized from them (`synthesize_episode_skill`) live only for that episode and are logged to the episode trace.
- **Runtime budget.** Although `test_config.json` sets `wall_seconds = 10800` as an emergency hang guard, empirical runtime across 170 local evaluation episodes (`docs/development.md` §5.1) was mean `8.0 min` (`478.7 s`), median `7.6 min` (`453.4 s`), P95 `13.9 min` (`833.8 s`), and max `23.2 min` (`1392.5 s`). At `24×` concurrency (`3×8×1`), `1,700` episodes (`34 × 50`) project to `~9.4 hours` (`0.39 days`) and `2,300` episodes (`46 × 50`) to `~12.7 hours` (`0.53 days`), well within the 72-hour official evaluation limit.
- **Containment.** The agent runs in a read-only `--internal` Docker container. Its only network path is an allowlisting CONNECT proxy; with the isolation file above, the only reachable authority is `omni-gw.local:18765`. There is no cross-episode memory.
- **Image-decoding greps.** No adapter code reads XPolicyLab trajectory data. `model.py` never decodes. Hits from the standard greps: `COLOR_BGR2RGB` in `runtime/knowin_agent/perception/demo_video.py` immediately follows `cv2.VideoCapture.read()` on a preview `.mp4`; `np.frombuffer` in the same file reads raw `rgb24` frames piped from `ffmpeg` for the same videos; `Image.open` in `runtime/knowin_agent/perception/services.py`, `runtime/knowin_agent/agents/context.py`, `services/moge3_service.py` and `services/sam3_service.py` decodes PNG/JPEG images the adapter itself encoded (service requests and responses, the agent's own saved frames).
- **Offline tests.** `cd runtime && python -m pip install -e ".[dev,vision]" && pytest -q`. They start no simulator, Docker, service or model call.
- **More documentation.** [Architecture](docs/architecture.md), [Perception services](docs/perception-services.md), [Reproduction](docs/reproduction.md), [Development log](docs/development.md).
