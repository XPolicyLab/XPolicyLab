# Uni-MapX

**Contributor:** Zhejiang University, UniX AI and Yale University | **Paper:** [Uni-MapX: Metric Point Clouds as Shared State for Robot-Use Agents](https://github.com/zhaolin-Sun-AI/Uni-MapX/blob/main/paper.pdf) | **arXiv:** [2612.22483](https://arxiv.org/abs/2612.22483) | **Original code:** [Uni-MapX](https://github.com/zhaolin-Sun-AI/Uni-MapX)

Uni-MapX builds a metric map from wrist-camera motion and shares it between the planner and controller. This evaluation-only adapter supports RoboDojo simulation on `arx_x5` with `joint` actions and one environment per server. It uses the [pinned upstream runtime](https://github.com/zhaolin-Sun-AI/Uni-MapX/tree/a5d34a1daf86a85975b7449585536c23645b7920) for the episode notebook, geometry, control and planner gateways.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use Linux with Git, [uv](https://docs.astral.sh/uv/), Conda and a RoboDojo workspace containing `XPolicyLab/`, `env_cfg/` and `Assets/Robots/x5/`. The simulator environment must already be installed. For live episodes the policy host needs Bubblewrap (`bwrap`), working user namespaces and writable `/dev/shm`.

Run from the adapter directory. Use the same exports in each terminal. The installer creates a Python 3.11 virtual environment and checks the upstream Git revision and manifest. To use a local checkout of that exact revision, export `UNI_MAPX_ROOT` before installation. The default is under `$XDG_CACHE_HOME/uni-mapx` or `~/.cache/uni-mapx`.

```bash
cd XPolicyLab/policy/uni_mapx
export POLICY_ENV="$HOME/.venvs/uni-mapx"
export SIM_ENV=RoboDojo
bash install.sh "$POLICY_ENV"
source runtime.sh
```

## Data Processing

No training data conversion is needed, so this adapter omits `process_data.sh`. To include test-time demonstration references, point `XINGHAN_DEMO_DATASET` to the official RoboDojo LeRobot v3.0 export containing `meta/episodes/`, `data/` and `videos/`. The runtime matches the instruction to demonstration captions, summarizes joint motions and extracts reference frames. Leave the dataset variable unset to omit these inputs.

```bash
export XINGHAN_DEMO_DATASET=/path/to/RoboDojo_lerobot_v30_video
export XINGHAN_FFMPEG_BIN="$(command -v ffmpeg)"
```

## Training

Evaluation only. Uni-MapX trains no policy weights. There is no `train.sh` or pending training release. The planner uses a hosted model and the vision service uses external pretrained models.

## Evaluation

The debug client sends synthetic observations and receives joint holds. It checks the WebSocket interface without using a model subscription, GPU service or simulator.

```bash
for encoded in 0 1; do
    EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED="$encoded" bash eval.sh \
        RoboDojo stack_bowls panel arx_x5 joint 0 0 0 "$POLICY_ENV" "$SIM_ENV"
done
```

For simulation, start perception and one planner gateway as described below. Run the following in the evaluation terminal, with any planner overrides set there. The checkpoint name is a run label.

```bash
# Template
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo "$TASK" "$LABEL" arx_x5 joint \
    "$SEED" "$POLICY_GPU" "$SIM_GPU" "$POLICY_ENV" "$SIM_ENV"

# Example with one perception service on the default port
export XINGHAN_PERCEPTION_SHARDS=1
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls panel arx_x5 joint \
    0 0 0 "$POLICY_ENV" "$SIM_ENV"
```

## Model Assets

### Perception

Use a separate GPU environment with [SAM 3](https://github.com/facebookresearch/sam3), [FoundationStereo](https://github.com/NVlabs/FoundationStereo), FastAPI, Uvicorn, Pillow and OpenCV. Put the FoundationStereo source at `$XINGHAN_WEIGHTS_ROOT/FoundationStereo`. Obtain [SAM 3 access](https://huggingface.co/facebook/sam3) and authenticate `hf`. The asset script uses `hf` and `gdown` for missing files and verifies all three hashes in [vision.SHA256SUMS](vision.SHA256SUMS). Existing files can be provisioned offline.

```bash
source runtime.sh
export XINGHAN_WEIGHTS_ROOT=/path/to/weights
export XINGHAN_PERCEPTION_PYTHON=/path/to/vision/bin/python
export XINGHAN_PERCEPTION_LOG_DIR="$HOME/.local/state/uni-mapx/perception"
export PERCEPTION_GPUS="0"
bash download_assets.sh
bash "$UNI_MAPX_ROOT/services/start_perception_shards.sh"
curl --noproxy '*' -fsS http://127.0.0.1:19100/health
```

Keep the service on the policy host. It reads camera files and writes depth maps in the episode workspace. For multiple GPUs, list the GPU IDs separated by spaces in `PERCEPTION_GPUS` and export the matching `XINGHAN_PERCEPTION_SHARDS` count in the evaluation terminal. A health response checks availability. Verify actual fusion using `auto_fuse`, `background_fuse` and the scene summaries in the planner inputs.

### Planner

Use a dedicated authenticated CLI profile on the policy host. Keep credentials and gateway logs outside the checkout. The gateway and policy server must run as the same user to access the per-episode Unix socket.

```bash
source runtime.sh
export POLICY_ENV="$HOME/.venvs/uni-mapx"
# Default planner, using the codex CLI
"$POLICY_ENV/bin/python" "$UNI_MAPX_ROOT/services/astra_gateway.py" \
    --log-dir "$HOME/.local/state/uni-mapx/astra"
```

For Neon, use the `agy` CLI with ACP support and run the following gateway instead. Set `NEON_EXPECTED_ACCOUNT` in its terminal to check the signed-in account if desired.

```bash
"$POLICY_ENV/bin/python" "$UNI_MAPX_ROOT/services/neon_gateway.py" \
    --log-dir "$HOME/.local/state/uni-mapx/neon"
```

Set both overrides in the evaluation terminal when using Neon.

```bash
export XINGHAN_PLANNER_MODEL=gemini-4-neon-high
export XINGHAN_PLANNER_GATEWAY_URL=http://127.0.0.1:18948
```

## Configuration

| `deploy.yml` keys | Defaults and overrides |
| --- | --- |
| `planner_model`, `planner_gateway_url` | `gpt-6.3-astra` at `http://127.0.0.1:18933`. The planner variables above take precedence. |
| `max_repl_turns`, `poll_interval_s` | 45 decisions and an 8-second poll interval. Override with `XINGHAN_MAX_TURNS` and `XINGHAN_POLL_SECONDS`. |
| `request_timeout_s`, `ws_ping_interval_s`, `ws_ping_timeout_s` | Request timeout 120 s, ping interval 20 s and ping timeout 90 s. |
| `perception_host`, `perception_base_port`, `perception_num_shards` | Loopback, port 19100, four shards. The shard index is `(policy_gpu_id // 2) % shard_count`. `XINGHAN_PERCEPTION_URL` overrides routing. |
| `enable_demo_distill`, `enable_demo_keyframes` | Both default to enabled when data is available. |
| `demo_dataset_dir`, `ffmpeg_bin` | Optional paths. The exports under Data Processing override these values. |

## Notes

- The server supplies decoded RGB arrays. The adapter forwards observations without converting colors. The runtime uses the detailed instruction, three RGB views, public robot state and X5 robot description. Internal images and demonstration videos use their own media formats.
- The client calls `poll_action` while the planner is busy. Waiting sends no action. Each ready reply must contain one valid action. The client calls `trial_end` on exit without passing scores.
- The planner, notebook and map are per-episode. The policy can continue when stereo requests fail, so monitor the perception service during long runs.
- [Local evaluation data](https://github.com/zhaolin-Sun-AI/Uni-MapX/tree/main/evaluation) are available upstream. No evaluation records are loaded by the policy.
