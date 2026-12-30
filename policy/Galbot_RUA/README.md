# Galbot_RUA

**Contributor:** Galbot | **Research Blog:** [Galbot-RUA](https://linhxkkkk.github.io/galbot-rua-blog/) | **Original code:** *(this directory)*

`Galbot_RUA` is a self-contained, general-purpose code-execution manipulation agent for the **RoboDojo Agent Track** (`bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`). A single unified pipeline serves all tasks without task-name routing, task-specific scripts, or prewritten task guides: an OpenAI-compatible Responses API model writes persistent Python cells executed inside a network-isolated `bubblewrap` (`bwrap`) sandbox over a calibrated kinematics and perception skill library.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard). For step-by-step setup, pre-evaluation verification checks, and runtime requirements, see [DEPLOYMENT.md](DEPLOYMENT.md). See also the [RoboDojo Agent Track protocol](https://robodojo-benchmark.com/leaderboard/protocol?lang=en).

## Installation

### Runtime requirements

Use the [RoboDojo client with post-policy terminal checks](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/src/eval_client/eval_env.py#L920-L934) and its [XPolicyLab action validation module](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/utils/action_chunks.py). The run directory must support private, user-owned subdirectories with mode `0700`.

Galbot-RUA runs model-generated Python cells inside an isolated `bubblewrap` (`bwrap`) sandbox with unprivileged user namespaces (`--unshare-user`). Ensure `bwrap` is installed and user namespaces are enabled on the policy host/container:

```bash
# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y bubblewrap
# Quick verification
bwrap --unshare-user --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 -- /usr/bin/true
```

#### Python Sandbox Dependencies & Mount Behavior

The repository does **not** bundle binary wheels for scientific Python libraries. Instead, the sandbox launcher (`galbot_rua/runtime/submission/cells.py`) mounts the policy host's Python runtime and scientific `site-packages` read-only into `/opt/worker-site` inside `bwrap`:

- **Required in the host policy Python environment** (installed automatically by `bash install.sh`): `numpy`, `scipy`, `Pillow` (`PIL`), and `opencv-python-headless` (`cv2`), plus Python standard library (`math`, `json`, `statistics`, `collections`, etc.). Model-written Python cells expect these packages to be importable inside the sandbox.
- **Custom / Conda / Venv Python paths**: By default, `cells.py` resolves `sys.executable` (`realpath`) and auto-detects the `site-packages` directory containing `numpy`. If your policy server runs inside a symlinked `venv`/`conda`/`uv` environment or uses a separate scientific `site-packages` path, explicitly set:
  ```bash
  export GALBOT_WORKER_PYTHON="$(realpath "$(which python)")"
  export GALBOT_WORKER_SITE_PACKAGES="$(python -c 'import numpy, pathlib; print(pathlib.Path(numpy.__file__).resolve().parent.parent)')"
  ```
- **Quick sandbox package verification** (run after `bash install.sh` to confirm the isolated `bwrap` worker can import all required libraries):
  ```bash
  bwrap --unshare-user --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --ro-bind "$(dirname "$(dirname "$(realpath "$(which python)")")")" "$(dirname "$(dirname "$(realpath "$(which python)")")")" \
    --ro-bind "$(python -c 'import numpy, pathlib; print(pathlib.Path(numpy.__file__).resolve().parent.parent)')" /opt/worker-site \
    --setenv PYTHONPATH /opt/worker-site -- "$(realpath "$(which python)")" \
    -c "import numpy, PIL, cv2, scipy; print('sandbox ok:', numpy.__version__, cv2.__version__, scipy.__version__)"
  ```

### Python Environment & Assets

Inside the policy conda environment (with a CUDA build of `torch` and matching `torchvision`):

```bash
cd XPolicyLab/policy/Galbot_RUA
bash install.sh                           # XPolicyLab server, Python deps, sam3, bwrap check
bash download_assets.sh                   # SAM 3.1 checkpoint (facebook/sam3.1, sam3.1_multiplex.pt)
```

Required official demonstrations:

```bash
# Required: download official RoboDojo demonstrations (RoboDojo-Benchmark/RoboDojo@7289160159f9) into ./official_demos/
bash download_assets.sh --with-demos

# Or fetch SAM 3.1 from ModelScope mirror:
bash download_assets.sh modelscope
```

## Data Processing

Unsupported: this is an evaluation-only agent adapter with no training dataset. `process_data.sh` is omitted.

## Training

Unsupported: no model weights are trained or fine-tuned by this adapter. `train.sh` is omitted.

## Evaluation

```bash
export OPENAI_BASE_URL=https://YOUR_API_HOST/v1
export OPENAI_API_KEY=...
export GALBOT_MODEL=gpt-6.3-astra
export GALBOT_STRICT_MODEL_MATCH=1
export GALBOT_RUN_DIR=/path/to/private/outputs
export TASK_NAME=YOUR_OFFICIAL_TASK_NAME

cd XPolicyLab/policy/Galbot_RUA
# Example (official single-seed Agent Track evaluation)
bash eval.sh RoboDojo "${TASK_NAME}" no-checkpoint arx_x5 joint 0 0 0 galbot_rua RoboDojo

# Offline wiring check (no simulator, no LLM call; plain & encoded camera buffers)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo "${TASK_NAME}" no-checkpoint arx_x5 joint 0 0 0 galbot_rua RoboDojo
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo "${TASK_NAME}" no-checkpoint arx_x5 joint 0 0 0 galbot_rua RoboDojo

# Official RoboDojo wrapper & summarization (from RoboDojo root)
cd ../../..
bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/Galbot_RUA \
  --task "${TASK_NAME}" \
  --ckpt no-checkpoint \
  --policy-env galbot_rua \
  --env-cfg arx_x5 \
  --action-type joint \
  --seed 0

bash scripts/robodojo.sh summarize
```

## Model & External Service Disclosures (Protocol Section 7)

- **Model Type**: Agent (LLM / VLM + general kinematics, perception & motion skill library).
- **Foundation model** — `gpt-6.3-astra` via the Responses API endpoint set by `OPENAI_BASE_URL`. The default settings are `reasoning.effort="max"`, `parallel_tool_calls=False` and `store=False`. The endpoint and credentials are supplied at deployment.
- **Segmentation Model**: Official `facebook/sam3.1` (`sam3.1_multiplex.pt`, SHA-256 `0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6`, Meta SAM license).
- **General Skill Library**: `move_to`, `move_both`, `set_gripper`, `home`, `preview_move`, `pick_and_lift`, `place_and_retract`, `settle_contact`, `guarded_push`, `locate`, `segment`, `back_project`/`probe`, `fit_box_pca`, `crop_view`, `project_point`, `ray_at_z`, `triangulate`, and `scene_diff`.
- **Official demonstrations** — `download_assets.sh --with-demos` downloads the [official data tree](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f9/data). The reader uses the ARX-X5 preview videos, task metadata and optional matching end-effector states. Point `GALBOT_OFFICIAL_DEMO_ROOT` at the parent of `data/`. Use the same asset selection across all tasks.

## Episode execution

1. After receiving the first observation, the policy reads the current `extra_info.detailed_instruction` and initial camera views. The same task-independent instructions and tools apply to every episode.
2. Official demonstrations are **required** before evaluation starts (`official_demo.required: true` in `configs/default.yaml`). The reader matches the instruction to official metadata; if the demonstration root is missing/invalid, no unambiguous task match or readable preview video is found, or Turn-0 demonstration synthesis fails/returns empty, the policy aborts immediately with `OfficialDemoRequiredError` before executing any robot action. Of up to five valid episodes, the initial head view selects the closest visual example when available. The reader derives keyframes for contact, grasp, transfer, release and final-state changes. Missing aligned state streams fall back to video.
3. A single planning request with no tools generates an episode-local summary, plan and tool sequence. Raw demonstration frames and timelines are excluded from the execution history after Turn-0 synthesis. All motion targets use current public observations.
4. The driver supplies a compact API reference and three tools. `python` runs in the episode workspace. `commit_stage` appends a text milestone and refreshes the current views and arm state while keeping the initial instruction, plan and Python workspace. It neither resets the environment nor repeats actions. Old tool images are evicted if needed. The first success request through `finish` asks the same model to verify the live scene. The official evaluator determines the outcome.
5. Each episode starts a separate history, worker, cache key and log directory. Generated plans, helpers and observations stay local to that episode.

## Evaluation records

The general motion primitives, context management and response validation are developed with independent engineering and synthetic tests. The demonstration reader uses official demonstration analysis. The evaluation harness never imports development logs or stored plans. The release revision and development records should identify the general changes and their sources.

- Before evaluation, freeze the source revision, assets, prompts, tool settings, endpoint and model selection for the full run. Record the provider name, model identifier, exact snapshot if available, inference settings, environment and single seed in the submission materials. Use unique run directories and keep credentials out of the published materials.
- With `GALBOT_STRICT_MODEL_MATCH=1`, a missing model ID, an ID outside the requested name or its version suffixes, or an ID change within the episode raises an error. A matching alias alone cannot establish the underlying snapshot. If pinning is unavailable, disclose that limitation, compare response IDs and reported versions across the run, and document provider changes or interruptions.
- Preserve `policy_logs/turns.jsonl`, `usage.jsonl`, `audit-manifest.json`, the official evaluation records and development logs. The manifest reports a missing provider model ID as `null`. Retain all outcomes and disclose the required records under [the official protocol](https://robodojo-benchmark.com/leaderboard/protocol?lang=en). Use fixed-system runs for evaluation and reproduction only.
- For verified publication, provide the research paper or technical report, or its concrete release plan and expected date. Make the required artifacts and logs available through XPolicyLab within three days of leaderboard listing.

## Configuration (`deploy.yml` & Environment Variables)

`deploy.yml` keeps the full standard XPolicyLab key set (`policy_name: Galbot_RUA`, `protocol: ws`, `host`, `port`, `bench_name`, `task_name`, `ckpt_name`, `env_cfg_type: arx_x5`, `seed`, `action_type: joint`, `gpu_id`, `eval_batch: false`). In addition, `model.py` accepts five optional `deploy.yml` override keys (all overridden by the corresponding environment variables when set):

| `deploy.yml` Key | Default | Purpose |
| --- | --- | --- |
| `model` | `gpt-6.3-astra` | Foundation model identifier (overridden by `GALBOT_MODEL`) |
| `sam_checkpoint` | `./checkpoints/sam3.1_multiplex.pt` | Path to SAM 3.1/SAM 3 checkpoint (overridden by `GALBOT_SAM_CHECKPOINT` / `SAM3_CHECKPOINT_PATH`) |
| `official_demo_root` | `./official_demos` | Parent directory containing official `data/` demonstrations (overridden by `GALBOT_OFFICIAL_DEMO_ROOT`) |
| `require_official_demo` | `true` | Fail fast before episode execution if official demonstrations are missing or invalid |
| `poll_s` | `20.0` | Maximum seconds `get_action()` blocks before returning the `WAIT` keepalive token |

### Environment Variables

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(required)* | API key for the Responses-compatible model endpoint |
| `OPENAI_BASE_URL` | *(required)* | Base URL of the Responses API endpoint |
| `GALBOT_MODEL` | `gpt-6.3-astra` | Foundation model identifier (overrides `configs/default.yaml`) |
| `GALBOT_REASONING_EFFORT` | `max` | Reasoning effort passed to Responses API |
| `GALBOT_STRICT_MODEL_MATCH` | `0` | Set `1` to require a matching, consistent response model ID |
| `GALBOT_SAM_CHECKPOINT` | `./checkpoints/sam3.1_multiplex.pt` | Path to SAM 3.1 (or SAM 3) checkpoint (`SAM3_CHECKPOINT_PATH` also supported) |
| `GALBOT_RUN_DIR` | `outputs/galbot_rua` | Persistent directory for per-episode sandbox workspaces and audit logs |
| `GALBOT_OFFICIAL_DEMO_ROOT` | `./official_demos` *(required)* | Local path to official `RoboDojo-Benchmark/RoboDojo` dataset (must contain `data/`; evaluation aborts if unavailable) |
| `GALBOT_BWRAP_BIN` | `which bwrap` | Path to `bubblewrap` binary |
| `GALBOT_WORKER_PYTHON` | `sys.executable` | Python binary mounted into the isolated cell worker |
| `GALBOT_WORKER_SITE_PACKAGES` | *(auto-detected)* | Scientific `site-packages` directory mounted read-only into worker |
| `GALBOT_CELL_TIMEOUT_S` | `180` | Per-cell execution timeout in seconds inside the sandbox |

## Notes

- **Upstream Provenance & Innovations**: Low-level ARX-X5 URDF kinematics and public embodiment/camera geometry (analytically derived from `env_cfg/camera/template.py`, `env_cfg/camera/camera_config.yml`, `env_cfg/robot/dual_x5.yml`, `env_cfg/scene/default.yml`, `Assets/Robots/x5/X5A.urdf`, `robot_config.yml`, and `link6/7/8.STL`) build on open-source Apache-2.0 foundations (PyRUA-Lean, arXiv:2610.01939; RPent, arXiv:2607.08448 — see `NOTICE` and `licenses/`). Galbot-RUA pairs these with two-view epipolar triangulation, a direct Responses API driver, stage-based context management, mandatory Turn-0 episode-local demonstration synthesis with full frame disposal, a pure-live end-state visual verification gate before `finish`, proprioceptive contact detection (`settle_contact`), and synchronized bimanual motion (`move_both`).
- **Observation boundary and `deploy.py` protocol** — Unlike `demo_policy/deploy.py`, `deploy.py` runs an asynchronous agent bridge: it whitelist-filters observations via `filtered_observation` before transmission, polls `get_action` across explicit `WAIT` keepalive replies while the agent reasons, treats an empty action list `[]` as clean early episode completion (after which the official client performs the terminal check), validates each full action chunk via `validate_action_chunk` before stepping, enforces single-environment execution (`eval_batch: false`), and always invokes `trial_end` in `finally`. Inference and validation errors propagate to the caller.
- **Image handling audit notes** — `model.py` never decodes XPolicyLab observations (the policy server forwards decoded RGB arrays). `Image.open` in `galbot_rua/driver.py` and `galbot_rua/runtime/_robot.py` only reads agent-internal saved artifacts and base64-encoded screenshots (never XPolicyLab observation or trajectory byte buffers). `cv2.cvtColor(..., cv2.COLOR_BGR2RGB)` in `galbot_rua/demo/official_reader.py` occurs immediately after `cv2.VideoCapture.read()` when sampling MP4 preview videos.
- **License**: Apache-2.0. See `LICENSE`, `NOTICE`, and `licenses/`.
