# MotuBrain2.0

**Contributor:** Motubrain Team | **Paper:** [MotuBrain 2.0 Technical Report](https://www.motubrain.com/assets/motubrain-2-tech-report.pdf) | **Original code:** [Motubrain-2.0](https://github.com/shengshu-ai/Motubrain-2.0)

Fine-tune the public world-action model with [`motubrain2-sft`](sft/), or
evaluate native and legacy checkpoints for `RoboDojo / arx_x5 / joint` and
`RoboTwin / aloha_agilex / ee`. The existing legacy inference runtime
remains vendored under [`source/`](source/).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

In an active, dedicated Linux policy environment with CUDA-enabled PyTorch
2.9+ and Python 3.10+:

```bash
cd XPolicyLab/policy/MotuBrain2_0
bash install.sh native
```

The SFT package is independently installable with `python -m pip install ./sft`.
The fallback frozen encoders are Wan2.2-TI2V-5B-Diffusers (`vae` subfolder),
`google/t5gemma-9b-9b-prefixlm-it` (requires approved Hub access), and
`depth-anything/DA3-LARGE-1.1`. Training presets specify their own assets.
Use local copies via the CLI's `--wan`,
`--text-encoder` and `--da3` flags, or the deployment's `native_encoders`.
Train and evaluate with the same encoder snapshots. Only the XPolicyLab
HDF5 reader requires the XPolicyLab checkout/codec.

<details>
<summary>Legacy inference environment (unchanged)</summary>

For the legacy YAML bundles, set `MOTUBRAIN_SOURCE_ROOT` to its absolute path;
this package includes that source under `source/`.

```bash
cd XPolicyLab/policy/MotuBrain2_0
source_root="${MOTUBRAIN_SOURCE_ROOT:-$PWD/source}"
(cd "$source_root" && conda env create -f environment-policy.yml)
conda activate motubrain-robodojo
bash install.sh legacy
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git "$source_root/third_party/Depth-Anything-3"
git -C "$source_root/third_party/Depth-Anything-3" checkout --detach 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
export PYTHONPATH="$source_root/third_party/Depth-Anything-3/src${PYTHONPATH:+:$PYTHONPATH}"
```

Follow the [frozen encoder download instructions](source/README.md#download-weights) for the VAE, T5Gemma and DA3 weights. Export
`SOMA_VAE_PATH`, `SOMA_TEXT_ENCODER_PATH`, `DA3_CONFIG_PATH` and
`DA3_CHECKPOINT_PATH` as shown there. Use a separate environment for the
selected benchmark's simulator. The policy environment uses Python 3.11.

</details>

## Data Processing

`process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [extra_args...]`
indexes causal windows inside caption segments without transcoding RGB.
Pass `--stats-file` to use frozen training q01/q99 (native affine or legacy
quantile JSON); otherwise preparation fits the training split and deduplicates
native episode rows for global slots. Point `--data` at the training split, not a
train/eval aggregate:

```bash
bash process_data.sh RoboDojo arx-sft arx_x5 joint --data /data/robodojo/train
```

Pass `--format` to select another reader:

| Format | Supported data |
| --- | --- |
| `xpolicylab-hdf5` (default) | Standard XPolicyLab trajectory groups. Targets default to recorded `state` (including real EEF labels where present); pass `--label-source action` to use commands instead. Missing EEF stays masked. |
| `robotwin-hdf5` | Native RoboTwin 2.0 `endpose`, `joint_action`, RGB and OpenGL camera poses. Uses per-episode `instructions/` JSON, an HDF5 instruction, or an explicit `--instruction`. |
| `lerobot` | LeRobot **v2.1 and v3.0** from XPolicyLab's [official converters](../../README.md#official-lerobot-conversion), `scripts/transform_lerobot_v21_format.py` and `scripts/transform_lerobot_v30_format.py`. Reads the unchanged `observation.state`, `action` and `observation.images.*` keys. These joint-only RoboDojo exports give 14 supervised slots, not 32. The standard joint-only RoboTwin export cannot supply camera-relative EEF targets; use HDF5 for that preset. |
| `mbdf` | [Public Astribot S1](https://huggingface.co/datasets/GensPI/Motubrain-Astribot-S1): synchronized MP4s, `state.pt` Canonical55/mask, per-frame `camera.pt`, and timed captions in `meta.json` or the release's `instructions.json`. |

The Astribot LeRobot v3 release also works with `--format lerobot`: its 25D
action columns are **joints, grippers and chassis**, not the 25D EEF
controller wire. For full 52-/29-slot supervision use MBDF, or supply
`--mbdf-root /data/astribot/MBDF` when the LeRobot episodes have matching
public MBDF identities. Unpaired v3 never creates missing pose labels from
fixed camera mounts. For the 29-slot preset, unpaired joint-only data
supervises only the two grippers, so use pose-bearing data to train an EEF
policy. For four-task SFT specify membership and task names with
`--episodes-json`; it balances the four tasks and uses their fixed Chinese
instructions. RoboDojo accepts task names and critical events in the same
manifest or through `--events-json`. Missing events leave the within-segment
draw uniform. See [episode metadata examples](sft/README.md#episode-metadata).

## Training

```bash
# <bench> <run_name> <robot> <action_type> <seed> <visible_gpu_ids> [extra_args...]
MOTUBRAIN_NPROC_PER_NODE=4 bash train.sh RoboDojo arx-sft arx_x5 joint 0 0,1,2,3 \
    --init GensPI/Motubrain2.0-Base
```

The default multi-GPU mode is torchrun + FSDP2 (BF16 forward, FP32 master
weights, reductions and losses). Use `--distributed ddp` for replicas or
`--distributed none` with one process. Set `--lora-rank` to train only LoRA
factors; the native export folds them into the original BF16 weight keys.
DCP snapshots under `checkpoints/<run>.train/step-XXXXXXXX/` contain the
optimizer (including sharded weight EMA when enabled), scheduler, step/cursor
and rank-local RNG. Pass `--resume` the
snapshot directory with the same training settings and world size. Final
output is `checkpoints/<bench>-<ckpt>-<robot>-<action>-<seed>/`, containing
`config.json`, `sampling.json`, `model.safetensors`, `profile.json`, and
`action_normalization.json`. Export uses Euler 30, video shift 6/action
shift 1 and records the initialization fingerprints, public encoder IDs (plus
safe Hub `wan_file`/`wan_subfolder`), training counters, weights source, and
profile/stats hashes. Local paths and recipes are not exported; use
`native_encoders` for local asset overrides.
With EMA enabled, export defaults to EMA; use
`--export-weights live` for the live model. `--export-step 10000` selects the
RoboTwin EMA checkpoint without changing its 100k training/LR budget. The
export is an SFT teacher, not the four-step consistency/DMD student.

The [preset YAMLs](sft/configs/) follow the recovered Canonical55 teacher recipes:
RoboDojo defaults to the 100k, stride-16 recipe (use
`MOTUBRAIN_RECIPE=robodojo_arx_x5_stride25` in both scripts for the original
stride-25 variant). RoboTwin EEF uses the 100k flat-LR recipe with pixel
conditioning noise disabled. The Astribot four-task 29-slot recipe is 10k
without RTC; the separate 29-slot Demo RTC recipe is 100k with uniform prefix
length 0–13. The 52-slot Astribot preset is a public-data fine-tuning recipe,
not a recovered historical SFT schedule. Public Base/Nano-Base are supported
initializers, not substitutes for the exact reference EMA checkpoint when
reproducing a specific run.

Native RGB windows are never sliced from an episode latent; Wan encodes each
causal history and current/future clip separately.

### Standalone Astribot or custom data

```bash
motubrain-sft prepare --recipe astribot_s1_base --format mbdf \
    --data /data/astribot/MBDF --dataset-id astribot-release-v1 --output /work/s1-data
torchrun --standalone --nproc-per-node=4 -m motubrain_sft.cli train \
    --recipe astribot_s1_base --manifest /work/s1-data/dataset.json \
    --init GensPI/Motubrain2.0-Nano-Base --output /work/s1-native
```

Accepts [Base](https://huggingface.co/GensPI/Motubrain2.0-Base),
[Nano-Base](https://huggingface.co/GensPI/Motubrain2.0-Nano-Base), or a
local native bundle. For custom datasets in a supported layout, pass a
recipe YAML with a native JSON `profile`; LeRobot also accepts explicit
`--joint-slots` and `--camera-key NAME=FEATURE`. To cache frozen features,
use the same recipe and encoder arguments with `motubrain-sft preencode
--recipe ... --manifest ... --init ... --cache ... --cache-variants N`
and pass matching `--cache` and `--cache-variants` to training. Cached variants
freeze the RGB draws. Prefer `--text-cache DIR` in both commands to cache only
text and leave Wan, DA3 and RGB augmentation online. Loss averages samples
equally, including with RTC or heterogeneous action masks. Batch defaults
come from the recipe; use `--batch-size 1 --grad-accum 1` for a local smoke
test, or to allow different view grids across samples. Within a microbatch,
view grids must match. Use a new dataset ID after changing data in place. See [package instructions](sft/README.md) for tests.

**Validation scope:** GPU training, real-weight export/reload, and native
debug or simulator evaluation are not covered by the local fixture checks.

## Evaluation

### Native SFT and RoboDojo

```bash
bash eval.sh RoboDojo <task_name> <checkpoint_bundle> \
  arx_x5 joint <seed> <policy_gpu_id> <env_gpu_id> <policy_env> <simulator_env>

# Example, after downloading the bundle below and installing the simulator
bash eval.sh RoboDojo stack_bowls /path/to/checkpoints/motubrain \
  arx_x5 joint 0 0 1 <policy_env> <robodojo-simulator-env>
```

For a trained bundle, use the original run name (for example, `arx-sft` with
seed `0`) or pass its path as `ckpt_name`. A directory containing
`config.json` and `model.safetensors` loads via the public `RawPolicy`;
legacy `config.yaml` bundles still use the existing loader. Native
RoboTwin evaluation uses `RoboTwin / aloha_agilex / ee` and the same
`eval.sh` arguments. Astribot and custom profiles use the public native
inference interface, not the XPolicyLab simulator adapter. The native CLI
expects the final encoder text; XPolicyLab accepts the raw instruction
and applies the bundle's template once.

Pass the checkpoint **bundle directory** as `ckpt_name`; the shared resolver
also supports conventional `checkpoints/<bench>-<ckpt>-<robot>-<action>-<seed>/`
directories. Keep `EVAL_ENV_TYPE=sim` or unset for simulator evaluation.
`EVAL_ENV_TYPE=debug` also loads the configured policy and requires its weights.

`deploy.py` reuses the demo episode loop, which already captures every native
observation during the action chunk; our wrapper only adds `observation_step`.
For RoboDojo, the runtime keeps the episode's first frame and eight earlier
observations sampled at the bundle's history stride (16 native steps for the
default RoboDojo bundle, 25 for `robodojo_arx_x5_stride25`).
`model.py` receives RGB arrays directly from the server; it never decodes or swaps
channels. Robot dimensions, state packing and action unpacking use shared helpers.
Run one environment per model process with `eval_batch=false`.

### Legacy RoboTwin 2.0

The [RoboTwin model card](https://huggingface.co/GensPI/Motubrain2.0-robotwin2.0) documents the EEF student. Its [DMD-1000 bundle](https://huggingface.co/GensPI/Motubrain2.0-robotwin2.0/tree/main/weights/dmd-step1000) contains three files:

- [Policy weights](https://huggingface.co/GensPI/Motubrain2.0-robotwin2.0/resolve/main/weights/dmd-step1000/ckpts/step-1000.safetensors)
- [Model configuration](https://huggingface.co/GensPI/Motubrain2.0-robotwin2.0/blob/main/weights/dmd-step1000/config.yaml)
- [Action normalization statistics](https://huggingface.co/GensPI/Motubrain2.0-robotwin2.0/blob/main/weights/dmd-step1000/rw_n2_q1.json)

Download all three files and pass the directory containing `config.yaml` and `rw_n2_q1.json` to the evaluator:

```bash
hf download GensPI/Motubrain2.0-robotwin2.0 \
    weights/dmd-step1000/ckpts/step-1000.safetensors weights/dmd-step1000/config.yaml \
    weights/dmd-step1000/rw_n2_q1.json \
    --local-dir /path/to/checkpoints/robotwin
bash eval.sh RoboTwin adjust_bottle /path/to/checkpoints/robotwin/weights/dmd-step1000 \
    aloha_agilex ee 0 0 1 motubrain-robodojo <robotwin-simulator-env>
```

The RoboTwin launcher selects [deploy_robotwin.yml](deploy_robotwin.yml). Each query encodes the latest RGB frame from each camera with the FP32 video VAE, passes the task instruction directly to the text encoder, and produces 24 actions. The policy receives absolute
end-effector poses and the head camera's OpenCV extrinsics. It converts tool
axes and quaternion order on input and output. The selected statistics and
current poses define the camera-relative action conversion. Diffusion noise is
unseeded by default.

### Switching compatible checkpoints

Pass the new bundle directory as `ckpt_name`. For legacy checkpoints with different filenames, update
`checkpoint_file`, `model_config_file` and `action_stats_file` in
[deploy.yml](deploy.yml) for RoboDojo or [deploy_robotwin.yml](deploy_robotwin.yml)
for RoboTwin. Relative legacy asset paths start at `ckpt_name`.
For native bundles, `native_encoders` in either deploy file can override
the VAE, tokenizer/text encoder, DA3 paths, and VAE precision; null uses the
package or bundle defaults. Set `query_seed_base` for deterministic query
seeds; null chooses a fresh seed for each episode.

Leave `policy_config: null` for the published checkpoints. This selects the
built-in inference settings for the chosen benchmark. The downloaded
`config.yaml` goes in `model_config_file`.

To supply custom inference settings, set `policy_config` to a Python file
defining `policy` and `inference`. Use an absolute path or a path relative to
`policy/MotuBrain2_0/`. A custom file replaces the benchmark defaults. For
RoboTwin it must provide the camera-relative EEF action profile, normalization
settings and single-frame video encoding. The loader still reads the selected
checkpoint's model YAML and action statistics.

## RoboDojo Model Assets

The published checkpoint uses normal BF16 weights with four CM denoising steps. The download script pins
public Hugging Face revision `26c53046384721b21ef2b6d39b47b339cbc4bba8`.

The repository contains only three inference assets at its root:

- `step-5000.safetensors` (39.05 GB).
- `config.yaml` (inference architecture and stride-16 sampling metadata).
- `action_stats.json` (matching action normalization statistics).

```bash
bash download_checkpoint.sh /path/to/checkpoints/motubrain
```

Pass that directory as the checkpoint bundle to `eval.sh`.

[Checkpoint](https://huggingface.co/Motubrain/MotuBrain2.0-Robodojo/resolve/26c53046384721b21ef2b6d39b47b339cbc4bba8/step-5000.safetensors), [configuration](https://huggingface.co/Motubrain/MotuBrain2.0-Robodojo/resolve/26c53046384721b21ef2b6d39b47b339cbc4bba8/config.yaml), [action statistics](https://huggingface.co/Motubrain/MotuBrain2.0-Robodojo/resolve/26c53046384721b21ef2b6d39b47b339cbc4bba8/action_stats.json).

Downloads use the HF CLI directly. Frozen encoders remain separate upstream
assets. The embodied Chinese prompt, action mask, 32-action horizon and four-step
CM solver are preserved; the selected checkpoint uses history stride 16.
