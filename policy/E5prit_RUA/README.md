# E5prit_RUA

**Contributor:** E5prit Team | **Paper:** Technical report in preparation | **Original code:** Self-contained in this directory (see [docs/reproduction.md](docs/reproduction.md))

`E5prit_RUA` is a universal Robot-Use Agent (RUA) adapter for RoboDojo (`env_cfg_type=arx_x5`, `action_type=joint`, `eval_batch=false`). It pairs a Codex-driven MCP/SDK reasoning runtime (8 MCP tools and 80 sandboxed robotics/vision callables) with local SAM 3.1 segmentation, MoGe-3 metric depth estimation, and a 4D-WAM action service running on a single 8× RTX 4090 host.

Shared conventions, CLI arguments, and data formats live in the [XPolicyLab README](../../README.md); official benchmark results are tracked on the [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Install adapter and policy-server dependencies in the policy Python environment (Python >= 3.10, `websockets >= 14.0`):

```bash
bash install.sh
```

Note: `policy_env` requires `websockets >= 14.0` (providing `websockets.asyncio.server`, in a dedicated policy Python environment created with `bash install.sh`), distinct from RoboDojo's Isaac Sim `eval_env`. Set `E5PRIT_RUA_DEMO_VIDEO_ROOT` if read-only preview reference videos are staged outside the default `weights/preview_videos` path.

The standalone perception services (`services/sam3_service.py`, `services/moge3_service.py`) and 4D-WAM service (`services/wam4d_service.py`) use Python stdlib HTTP (`http.server`) and run in their respective model environments; install manifests and helper script are provided at `services/requirements-{sam3,moge3,wam4d}.txt` and `services/install_services.sh`. See [docs/reproduction.md](docs/reproduction.md) for full single-host setup.

The `codex` CLI must be installed and authenticated on the policy host for `EVAL_ENV_TYPE=sim`.

## Model Assets

Download required checkpoints with:

```bash
PYTHON_BIN=<policy_python> bash download_checkpoint.sh ./weights
```

- **MoGe-3**: `Ruicheng/moge-3-vitg` (`model.pt`, pinned revision `6ef26c5a4b4148dab5ccaacdb08b72dc66380475`, SHA-256 verified by `download_checkpoint.sh`).
- **SAM 3.1**: `facebook/sam3.1` (`sam3.1_multiplex.pt`, SHA-256 verified by `download_checkpoint.sh` and `sam3_service.py`, gated repository requiring `HF_TOKEN`). Backward compatibility with legacy `facebook/sam3` (`sam3.pt`) is retained via `SAM3_HF_REPO=facebook/sam3 SAM3_HF_FILE=sam3.pt` (auto-detected `image` backend, SHA-256 verified).
- **4D-WAM**: [`E5prit/e5prit_4dwam`](https://huggingface.co/E5prit/e5prit_4dwam) (pinned revision `69e3a35a56260fe00714560c682dbf71c4a164e8`, containing cleaned `runtime/` and `weights/{gae4d,physbrain,wam4d}`; `weights/physbrain/model.pt` and all 3 core weight SHA-256 digests are verified by `download_checkpoint.sh`, overridable via `WAM4D_HF_REPO` / `WAM4D_HF_REVISION` or local `WAM4D_ROOT`).
- **Official Preview Videos**: `RoboDojo-Benchmark/RoboDojo` dataset (`revision 72891601`, RGB-only `*/arx_x5/preview_video/**/*.mp4` -> `./weights/preview_videos`, downloaded by `download_checkpoint.sh`, skippable via `SKIP_PREVIEW_VIDEOS=1`, auto-discovered at runtime when staged at `weights/preview_videos`, overridable via `E5PRIT_RUA_DEMO_VIDEO_ROOT` or disabled via `E5PRIT_RUA_DEMO_VIDEO_ROOT=none`).
- **CAD silhouettes**: Bundled at `e5prit_rua/core/ops/assets/wrist_finger_silhouettes.npz` (overridable via `E5PRIT_RUA_CAD_SILHOUETTES`).

## Data Processing

Eval-only submission. `process_data.sh` is intentionally omitted because `E5prit_RUA` operates as an inference-time universal agent over live RGB, proprioception, and verbatim task instructions.

## Training

Eval-only submission. `train.sh` is intentionally omitted; training release timeline will be announced in the submission PR.

## Evaluation

### 1. Debug closed loop (no simulator, no GPU services, no LLM API calls)

```bash
cd policy/E5prit_RUA
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls default arx_x5 joint 0 0 0 <policy_env> <eval_env>
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls default arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

Both runs verify server-decoded `HxWx3 uint8` RGB arrays, execute a one-time zero-network check of the 8 MCP tools / 80 SDK callables / bundled CAD archive, return validated joint-hold actions, and exit with `[MAIN] eval finished`.

### 2. Local single-machine 8×4090 evaluation (`EVAL_ENV_TYPE=sim`)

Start the three local HTTP services on dedicated GPUs (defaults: SAM3 on GPU 0 port 8035, MoGe-3 on GPU 1 port 8034, 4D-WAM on GPU 2 port 8036; GPUs 3–7 remain available for RoboDojo simulation):

```bash
SAM3_PYTHON=<sam3_python> \
MOGE3_PYTHON=<moge3_python> \
WAM4D_PYTHON=<wam4d_python> \
SAM3_CHECKPOINT=/path/to/sam3/sam3.1_multiplex.pt \
MOGE_CHECKPOINT=/path/to/moge3/model.pt \
MOGE_SRC=/path/to/moge3_src \
WAM4D_ROOT=/path/to/wam4d_bundle \
bash services/start_services.sh start

<policy_python> services/verify_services.py --strict-identity
```

Then launch evaluation:

```bash
# Stage provided auth.json (chmod 600) in E5PRIT_RUA_CODEX_HOME (or ~/.codex/auth.json),
# or configure a custom Responses API config.toml + OPENAI_API_KEY (see docs/reproduction.md).
E5PRIT_RUA_CODEX_HOME="${HOME}/.codex-e5prit" \
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls default arx_x5 joint 0 0 3 <policy_env> <eval_env>
```

Stop services when finished:

```bash
bash services/start_services.sh stop
```

## Configuration

Extra keys in `deploy.yml`:

| Key | Default | Meaning |
| --- | --- | --- |
| `ws_keepalive_s` | `15.0` | Seconds before `get_action()` emits `{"wait": True}` while the agent reasons. |
| `agent.*` | `model: gpt-6.3-astra`, `effort: xhigh`, `binary: codex`, `isolation.kind: host` | Agent model, CLI, reasoning effort, and host/docker isolation settings. |
| `critic.*` | `enabled: true`, `model: gpt-6.3-astra`, `effort: high` | Visual audit critic configuration. |
| `limits.*` | `wall_seconds: 10800.0`, `max_executions: 240` | Per-episode execution and decision caps. |
| `perception.sam3_url` | `http://127.0.0.1:8035` | Multipart HTTP SAM3 endpoint (`POST /v1/segment`). |
| `perception.depth_url` | `http://127.0.0.1:8034` | Multipart HTTP MoGe-3 endpoint (`POST /v1/pointcloud`). |
| `perception.demo_video_root` | `null` | Auto-discovers `weights/preview_videos` when present; set `E5PRIT_RUA_DEMO_VIDEO_ROOT` to override or `none` to disable. |
| `wam4d.enabled` | `true` | Enables local 4D-WAM inference (`wam_propose` / `wam_act`). |
| `wam4d.url` | `http://127.0.0.1:8036` | JSON HTTP 4D-WAM endpoint (`POST /infer`). |

Key environment variable overrides: `E5PRIT_RUA_ROOT`, `E5PRIT_RUA_MODEL`, `E5PRIT_RUA_EFFORT`, `E5PRIT_RUA_CRITIC_ENABLED`, `E5PRIT_RUA_CRITIC_MODEL`, `E5PRIT_RUA_CRITIC_EFFORT`, `E5PRIT_RUA_CODEX_BIN`, `E5PRIT_RUA_CODEX_HOME`, `E5PRIT_RUA_ISOLATION_JSON`, `E5PRIT_RUA_SAM3_URL`, `E5PRIT_RUA_DEPTH_URL`, `E5PRIT_RUA_DEPTH_MODE`, `E5PRIT_RUA_DEMO_VIDEO_ROOT`, `E5PRIT_RUA_WAM_ENABLED`, `E5PRIT_RUA_WAM_URL`, `E5PRIT_RUA_WAM_TIMEOUT_S`, `E5PRIT_RUA_WAM_BUDGET_S`, `E5PRIT_RUA_CAD_SILHOUETTES`, `E5PRIT_RUA_TRACE_DIR`, `E5PRIT_RUA_WS_KEEPALIVE_S`.

## Notes

- **Model API access & drift disclosure**: `EVAL_ENV_TYPE=sim` runs Codex CLI (`0.177.3` tested) with `agent.model: "gpt-6.3-astra"` (`xhigh`) and `critic.model: "gpt-6.3-astra"` (`high`) authenticated via a private Codex `auth.json` (under `E5PRIT_RUA_CODEX_HOME`, `CODEX_HOME`, or `~/.codex`) or an OpenAI-compatible Responses API `config.toml` (step-by-step setup in [docs/reproduction.md](docs/reproduction.md)). Because `gpt-6.3-astra` is a provider-side model alias without a dated snapshot, served behavior may vary across runs; each episode records returned model metadata in its trace log, and official evaluators may supply any compatible endpoint or request dedicated test credentials privately.
- **Static hardware constants (RoboDojo Issue #102 Q9)**: When `TASK_ENV.get_obs()` omits camera matrices (`intrinsic_matrix: false, extrinsic_matrix: false`), the runtime falls back strictly to public static ARX-X5 constants in `e5prit_rua/core/robot/arx_rig.json` paired with online `t=0` proprioceptive base calibration, table-plane geometry, and `wrist_finger_silhouettes.npz` (generated offline from public ARX-X5 URDF/STL/camera specs). Zero privileged simulator state is read.
- **Isolation boundaries (`host` vs optional `docker`)**: Default `deploy.yml` uses `isolation.kind: host` (ephemeral empty `ws-<uuid>` working directory, pure-UUID `ep-<uuid>` trace directory, fresh `CODEX_HOME` cleaned on exit, `codex --sandbox read-only`, and built-in `shell_tool` / `unified_exec` / `unified_exec_tty` / `view_image` / `shell_snapshot` disabled). Host mode relies on CLI sandboxing and OS user permissions rather than a kernel mount namespace; stricter `--internal` Docker container isolation with an allowlisted CONNECT proxy is also built in via `E5PRIT_RUA_ISOLATION_JSON`.
- **Image-decoding grep hits**: `model.py` and `deploy.py` never decode images or swap color channels, and `cv2.imencode` has zero hits. Standard adapter-check greps surface only: (1) `Image.open` in `policy/E5prit_RUA/services/{moge3,sam3}_service.py`, `e5prit_rua/core/vision/http_clients.py`, and `e5prit_rua/core/orchestrator/prompt_ctx.py` (loopback HTTP PNG payloads and local prompt crops); (2) `np.frombuffer` and post-`VideoCapture.read()` `COLOR_BGR2RGB` in `e5prit_rua/core/vision/reference_clip.py` (read-only official RGB `preview_video/*.mp4`); (3) `np.frombuffer` in `scripts/generate_wrist_silhouettes.py` (offline binary STL mesh parser). None of these touch XPolicyLab trajectory files.
- Only `eval_batch: false` and `action_type: joint` on `env_cfg_type: arx_x5` are supported.
- When running from a symlink inside `XPolicyLab/policy/E5prit_RUA`, `setup_eval_policy_server.sh` resolves the real target via `readlink -f`. To export a standalone self-contained directory for an XPolicyLab fork PR, run `bash scripts/export_xpolicylab_pr.sh <XPolicyLab>/policy/E5prit_RUA`.
- Step-by-step setup and service installation are in [docs/reproduction.md](docs/reproduction.md); development history and verification log are in [docs/development.md](docs/development.md); Agent Track submission boundaries (RPC/observation allowlist, context/tools, external services, and episode isolation) are in [docs/agent_submission.md](docs/agent_submission.md); the full 80-callable SDK reference is in [e5prit_rua/core/ops/guides/reference.md](e5prit_rua/core/ops/guides/reference.md).

## License & Third-Party Notices

The adapter is under the Apache License, Version 2.0 ([LICENSE](LICENSE)). Third-party attribution notices and bundled license texts are provided in [third_party/NOTICE.md](third_party/NOTICE.md).
