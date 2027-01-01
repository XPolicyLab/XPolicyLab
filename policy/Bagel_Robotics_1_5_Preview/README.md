# Bagel-Robotics-1.5-Preview

**Contributor:** Bagel Labs Robotics Team | **Paper:** Not provided | **arXiv:** Not provided | **Original code:** [Inference runtime](runtime/README.md)

This evaluation-only XPolicyLab adapter runs the Bagel-Robotics-1.5-Preview world-action model at checkpoint update 2,500 on RoboDojo. It supports one `arx_x5` environment per WebSocket server and dual-arm EE16 commands.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use Python 3.10 or later and a compatible CUDA GPU. Place XPolicyLab inside the RoboDojo workspace. Both debug and simulator runs require `env_cfg/arx_x5.yml` and `env_cfg/robot/_robot_info.json` in the parent workspace. Run the remaining commands from the policy directory.

```bash
cd XPolicyLab/policy/Bagel_Robotics_1_5_Preview
bash install.sh
```

The installer uses PyTorch 2.11 and CUDA 13.0 wheels by default. To choose an interpreter for installation only, use `PYTHON_BIN=python3.12 bash install.sh`. Exporting `PYTHON_BIN` also overrides the downloader's virtual environment. Set `TORCH_INDEX_URL` to select a compatible wheel index. Keep the RoboDojo simulator in its own environment.

## Model Assets

The [manifest](artifact_manifest.json) pins the private Hugging Face repository, revision, checkpoint folder and file hashes. Use an account with read access. A local Hugging Face login or an existing `HF_TOKEN` can supply credentials. Keep credentials outside the checkout.

The downloader verifies the sizes and hashes of `action.pt`, `video.pt`, `compact_architecture.json`, `dataset_stats.json` and `COMPLETE.json` in `checkpoints/default/` (about 29 GB). It also verifies the frozen Wan VAE, OpenCLIP and UMT5 assets in `checkpoints/Wan2.1-I2V-14B-480P/`. Use a fresh bundle directory if a different export is already present.

```bash
bash download_checkpoint.sh
bash download_checkpoint.sh --verify-only
```

For an offline installation, set `BAGEL_BUNDLE` and `BAGEL_WAN_ROOT` to the absolute paths of the two directories and verify them before starting the server.

```bash
bash download_checkpoint.sh --verify-only --bundle "$BAGEL_BUNDLE" --wan-root "$BAGEL_WAN_ROOT"
```

The `--metadata-only` option skips the weight tensors and encoders. Verification of the complete bundle requires `--verify-only` or a full download. Changing the download source leaves the manifest hashes in force.

## Data Processing

The server receives RGB observations, a task instruction and the current robot state from the client. It reads normalization statistics from the verified checkpoint. No dataset preparation is required.

## Training

This adapter supports evaluation only.

## Evaluation

Use one fresh WebSocket policy server and one sequential client per task. The launcher supplies the same seed to both processes. See [XPolicyLab](../../README.md) for the launcher arguments and split-machine setup.

```text
bash eval.sh RoboDojo <task> default arx_x5 ee <seed> <policy_gpu> <client_gpu> <policy_env> <client_env>
```

The following examples use seed 0, policy GPU 0 and client GPU 0.

```bash
# Check raw RGB and encoded observations with the debug client.
for encoded in 0 1; do
  EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED="$encoded" DEBUG_EVAL_EPISODES=1 \
    bash eval.sh RoboDojo stack_bowls default arx_x5 ee 0 0 0 "$PWD/.venv" "$PWD/.venv"
done

# Run one simulator task with the RoboDojo environment.
JEFF_SUPERVISE=0 EVAL_ENV_TYPE=sim \
  bash eval.sh RoboDojo stack_bowls default arx_x5 ee 0 0 0 "$PWD/.venv" RoboDojo
```

### Local RoboDojo scores (original deployment)

| Native points | Seed 0 | Seed 1 | Seed 2 | Mean ± Std |
| --- | ---: | ---: | ---: | ---: |
| Generalization | 39.71 | 40.80 | 40.99 | 40.50 ± 0.69 |
| Precision | 47.16 | 44.40 | 44.41 | 45.33 ± 1.59 |
| Long-Horizon | 61.14 | 57.75 | 59.78 | 59.55 ± 1.70 |
| Memory | 70.15 | 67.32 | 68.25 | 68.57 ± 1.44 |
| Open | 3.40 | 5.09 | 3.04 | 3.84 ± 1.09 |
| **Overall** | **44.31** | **43.07** | **43.29** | **43.56 ± 0.66** |

### Local checks

```bash
.venv/bin/python -m unittest discover -s runtime/tests -v
```

The CPU tests cover checkpoint integrity, deployment settings, observation handling and action delivery. They run without downloading model weights.

## Configuration

[deploy.yml](deploy.yml) sets the defaults for one environment per server.

| Setting | Purpose |
| --- | --- |
| `bundle_path`, `wan_model_dir` | Local checkpoint and encoder directories. |
| `artifact_manifest` | File sizes and hashes for verification. |
| `deployment_adapter` | Dual-arm EE16 commands. |
| `device`, `mixed_precision` | CUDA device and inference precision. |
| `action_horizon`, `replan_steps` | Actions predicted and executed per replan. |
| `num_inference_steps`, `sigma_shift` | Denoising steps and schedule shift. |
| `clip_condition_mode`, `clip_current_weight` | Initial and current image conditioning. |
| `normalize_chunk0_quat`, `sharp_gripper` | First-chunk rotation normalization and gripper blending. |
| `default_instruction` | Fallback for missing instructions. |
| `temporal_ensemble` | Blending weights for overlapping commands. |
