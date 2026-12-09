# Era0 training

The workflow is: download official HDF5 demonstrations, convert them into the Era0 LeRobot v3 layout, download the pretrained model, then fine-tune. Supported benchmark/robot/action: `RoboDojo / arx_x5 / ee`.

## 1. Environment

Run from `XPolicyLab/policy/Era0` in a RoboDojo workspace. Linux, Python 3.11, a CUDA 12.x toolkit and a C++ compiler are required. Training does not require Isaac Sim.

```bash
bash install.sh
source .venv/bin/activate
python -m pip install -r training/requirements.txt
python -m pip install -U huggingface_hub
```

Install FFmpeg with the `libx264` encoder using your system package manager, then check:

```bash
ffmpeg -hide_banner -encoders 2>&1 | grep libx264
ffprobe -version
```

With an existing compatible Python environment, set `POLICY_ENV` to its Python executable or environment directory instead of using `.venv`.

## 2. Download official HDF5 data

Source: [RoboDojo-Benchmark/RoboDojo, data/RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/main/data/RoboDojo).

```bash
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --include 'data/RoboDojo/*/arx_x5/data/*.hdf5' \
  --local-dir ./data/raw
```

The expected source layout is:

```text
data/raw/data/RoboDojo/
└── TASK/arx_x5/data/episode_*.hdf5
```

Set `ERA0_HDF5_ROOT` if the downloaded task directories are stored elsewhere. Use a fixed `--revision COMMIT` in `hf download` to pin a dataset version. Keep the selected revision with your experiment records.

## 3. Convert HDF5 to LeRobot v3

Preview the inventory first; add `--run` to perform conversion:

```bash
bash process_data.sh RoboDojo sft arx_x5 ee
bash process_data.sh RoboDojo sft arx_x5 ee --run --workers 4 --encoder-threads 2
```

Default input is `./data/raw/data/RoboDojo`; output is `./data/RoboDojo-sft-arx_x5-ee`. Override with `ERA0_HDF5_ROOT` and `ERA0_DATASET_ROOT`. Input and output must be separate. Existing published output is never overwritten. After interruption, resume the unfinished `.building` directory with:

```bash
bash process_data.sh RoboDojo sft arx_x5 ee --resume --run --workers 4
```

The converter requires the official alignment marker `fix_obs_shift_rgb=shift_drop_first_drop_last+rgb_jpeg` and RGB JPEG marker `XPL-RGB1`. It uses XPolicyLab's shared image decoder, does not shift frames again, and does not swap RGB channels. Unmarked older data is rejected.

Outputs include per-episode numeric Parquet, three H.264 MP4s, episode/task metadata and dataset statistics. State and action are read from their respective HDF5 groups. EE10 uses xyz, the first two rotation-matrix columns interleaved by row, and the recorded gripper aperture. No coordinate transform, target adjustment or normalization is applied during conversion.

Required training columns:

- `observation.ee_state_left`, `observation.ee_state_right`
- `action_ee10_left`, `action_ee10_right`
- `observation.images.cam_high`, `observation.images.cam_left_wrist`, `observation.images.cam_right_wrist`

The numeric EE fields extend the usual joint-only LeRobot export. A prepared export without them cannot be used by this trainer. The complete supported corpus contains 3,500 episodes and 1,856,102 frames; subset conversion is available through `--tasks` or `--limit-episodes` for conversion debugging, but the training entrypoint requires the full corpus.

## 4. Download the pretrained model

Initialization: [zlm898/Era0-5B-Pt-HistView](https://huggingface.co/zlm898/Era0-5B-Pt-HistView).

```bash
bash download_checkpoint.sh --pretrained
```

This downloads to `./checkpoints/era0-pretrained`. For a restricted repository, authenticate with an authorized Hugging Face account first. To pin the model version:

```bash
bash download_checkpoint.sh zlm898/Era0-5B-Pt-HistView \
  ./checkpoints/era0-pretrained MODEL_COMMIT
```

Keep `model.safetensors`, `config.json`, `era0_adapter.json`, tokenizer/processor files and `norm_stats.pkl` together. The pretrained model must carry the completed 1-radian history RoPE and matching action/image contracts. Normalization is supplied by the pretrained model; the trainer does not substitute the converter's dataset statistics.

`ERA0_TRAIN_CHECKPOINT` overrides the local initializer directory. The regular download command without `--pretrained` fetches the evaluation model instead.

## 5. Preview and train

```bash
# Read configuration and decode one real sample; no weight loading or GPU allocation.
bash train.sh RoboDojo sft arx_x5 ee 42 0,1,2,3,4,5,6,7 --dry-run --check-data
# Start the reference eight-GPU run.
bash train.sh RoboDojo sft arx_x5 ee 42 0,1,2,3,4,5,6,7
```

| Setting | Default |
| --- | --- |
| Trainable scope | VLM, bridges and action expert; no LoRA |
| Optimizer | Fresh AdamW, betas 0.9/0.95, eps `1e-8`, weight decay 0.05 |
| Updates / batch | 100,000 updates; 8 samples/GPU × 8 GPUs; global batch 64 |
| Precision | BF16, ZeRO-2, language/vision gradient checkpointing |
| LR | 500-update warmup to `1e-5`, then cosine to `5e-6` at update 100,000 |
| Gradient clipping | 0.75, applied by DeepSpeed |
| Save / log interval | 5,000 / 50 optimizer updates |
| Flow timestep | Beta(1.2, 1.0), shifted to `[0.001, 1]` |
| Image history | Head/left/right: 9/1/1, interval 40; completed time RoPE retained |
| History dropout | 5% all past images; 5% random partial removal; current images retained |
| Actions | 25 slots × 32 channels, first 20 supervised; RT-relative row6D, absolute grippers, z-score |
| Timing | Slot 0 anchors state[t]; action[t] starts at executable slot 1 |
| Target adjustments | Interior gripper minima/plateaus −0.05, floor 0; command pose targets clipped to ±20 z; state unchanged |
| Images | Brightness, color and noise augmentation; no random crop |
| Sampling | Uniform over official frames; no task/source/event reweighting |

The shipped configuration is `training/config.yaml`. Dotlist overrides are accepted:

```bash
# Two GPUs while retaining global batch 64.
bash train.sh RoboDojo sft arx_x5 ee 42 0,1 training.gradient_accumulation_steps=4
# Short qualification; retain the original LR horizon.
bash train.sh RoboDojo smoke arx_x5 ee 42 0 --stop-after 20 training.num_workers=0
```

For a prepared dataset at another location, set `ERA0_DATASET_ROOT`. Multi-node launch additionally uses `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` and a shared `ERA0_OUTPUT_DIR` on all nodes. GPU IDs select local devices; batch size is per GPU.

## 6. Outputs, validation and resume

Default output is `checkpoints/RoboDojo-NAME-arx_x5-ee-SEED_<runtime timestamp>/`. `ERA0_OUTPUT_DIR` selects an explicit new directory. Saved checkpoints are `04999`, `09999`, …, `99999`:

```text
CHECKPOINT/
├── model/                  # weights, config, adapter and processor/tokenizer
├── norm_stats.pkl
├── state/                  # model, optimizer, scheduler and RNG
├── training_config.yaml
└── SAVE_COMPLETE.json
```

Training scalars are written to `metrics.jsonl`. Validation is optional:

```bash
bash train.sh RoboDojo sft arx_x5 ee 42 0,1,2,3,4,5,6,7 \
  --validation-dataset ./data/validation \
  --validation-indices ./validation_indices.npy
```

Without explicit indices, up to 512 rows are selected with the run seed. Validation records flow loss and normalized action L1 without augmentation/history dropout. If its data overlaps training data, treat it as a training diagnostic.

Resume a completed checkpoint from this trainer with the same topology and configuration:

```bash
export ERA0_OUTPUT_DIR="$(pwd)/checkpoints/resume_$(date +%F_%H%M%S)"
bash train.sh RoboDojo sft arx_x5 ee 42 0,1,2,3,4,5,6,7 \
  --resume ./checkpoints/PREVIOUS_RUN/04999
```

Use a fresh output directory. Optimizer states from other trainers are unsupported. Worker prefetch/cursor positions are not restored, so resume is not bitwise identical to an uninterrupted run.

## 7. Evaluate

Set `ERA0_CHECKPOINT_PATH` to a saved checkpoint directory and follow the [policy evaluation guide](../README.md#evaluation):

```bash
export ERA0_CHECKPOINT_PATH="$(pwd)/checkpoints/RUN/99999"
bash eval_three_seeds.sh --checkpoint "$ERA0_CHECKPOINT_PATH" \
  --sim-env RoboDojo --execution-profile official --gpu-ids 0,1,2,3,4,5,6,7 \
  --output "$(pwd)/eval_outputs/eval_$(date +%F_%H%M%S)" --run
```

The simulator environment is separate from the training environment.
