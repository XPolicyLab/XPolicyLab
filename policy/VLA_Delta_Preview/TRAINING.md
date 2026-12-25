# Three-stage pretraining and downstream fine-tuning

The four-stage recipe adapts VLA-∆ supervision to the XR1 runtime.
Training defaults to [Xiaomi-Robotics-1-5B](https://huggingface.co/XiaomiRobotics/Xiaomi-Robotics-1-5B). Stages 1–3 cover pretraining.
Stage 4 fine-tunes the full policy using only the action loss.
The implementation uses the sibling Rex-M1-preview runtime from this XPolicyLab
checkout. It leaves evaluation and unified action postprocessing unchanged.

## Inputs

Use the environment from `install.sh`, PyAV with AV1 decoding (tested with
`av==17.1.0`), and a CUDA device supporting BF16 and FlashAttention 2. The
processor and architecture configuration for Qwen3-VL-4B-Instruct must be
available. Use local storage for source video and training output.

- Run `bash download_base.sh` to fetch the official Xiaomi checkpoint into
  `checkpoints/Xiaomi-Robotics-1-5B/model_states.pt`. The loader strips the
  runner prefix and strictly checks the resulting keys and shapes. Training from
  `model_states.pt` uses [training/default_inference.json](training/default_inference.json),
  a SHA-256-verified copy of the `inference.json` pinned in `download_checkpoint.sh`.
  Both the full pipeline and Stage 4 alone use its `mean`, `std`, `q01` and `q99`
  without downloading the published model weights.
- Override with `--base /path/to/model_states.pt` or a directory containing
  an exported `model.pt` and `inference.json` with `ptp_length=0`. An exported
  directory uses its own settings. Explicit `--normalization` takes precedence
  for either base format.
- For Stages 1–3, BUNDLE is an existing audited training bundle. It includes
  `source/data/` trajectory JSON, `source/videos/` at 25 fps, `audited/` JSONL
  records, `derived/annotation_index.sqlite` with the pairs table, and
  `derived/discrete_codec.json` with the uniform 30-by-14 codec. Optional
  `source/thumbs/` files use stride 5. Otherwise history is decoded from video.
- Preparation selects eligible training anchors with valid text, a complete
  30-frame action window and at least one active Slot field. It writes one
  JSON object per anchor with a relative trajectory file, frame_index, text,
  420 codes (0–255), and per-field Slot values and masks.

## Run

From the policy directory, set BUNDLE to the pretraining directory above.
For Stage 4, set `RAW` to the absolute path of the input directory
containing `<task>/arx_x5/data/episode_*.hdf5`. Set DOWNSTREAM to a
new absolute output directory. Convert once with the sibling Rex-M1 adapter
using the history resolution and thumbnail stride of your base checkpoint.

```bash
RAW_DATA_ROOT="$RAW" OUTPUT_DIR="$DOWNSTREAM" \
    bash ../Rex_M1_preview/process_data.sh RoboDojo all arx_x5 ee
```

Stage 4 reads the converted trajectories from `--downstream`. The
[loader](training/downstream.py) accepts a variable number of trajectories.
It checks for a nonempty dataset, unique episode IDs, distinct file paths
and positive trajectory lengths. Each frame is an
action anchor, with shorter windows masked at episode ends. Stage 4 needs
no Slot labels, discrete action codes or pretraining annotation index.

The smoke run below uses eight GPUs with four accumulation steps per update
and one optimizer update per stage. It uses
a separate manifest, `anchors_smoke.jsonl`, limited to 512 anchors. Use a
new manifest filename and output directory for each run to avoid overwriting files.

```bash
python -m pip install av==17.1.0
python training/test_stages.py
torchrun --standalone --nproc-per-node=8 training/test_schedule.py
bash process_data.sh "$BUNDLE" anchors_smoke.jsonl --limit 512
NPROC_PER_NODE=8 bash train.sh --data "$BUNDLE/source/data" --annotations anchors_smoke.jsonl \
    --downstream "$DOWNSTREAM" --output runs/smoke --steps 1 1 1 1
```

For Stage 4 alone, omit the pretraining bundle and annotation manifest.

```bash
bash train.sh --action-only --downstream "$DOWNSTREAM" --output runs/action
```

For offline training, point `VLA_DELTA_PROCESSOR_PATH` at the local Qwen3-VL-4B-Instruct
configuration and processor directory before launching.

For the full pipeline, prepare `anchors.jsonl` once without a sample limit.
If you already prepared the full manifest, skip the first command. Use
`--steps` to customize the step budgets for your dataset.

```bash
bash process_data.sh "$BUNDLE" anchors.jsonl
bash train.sh --data "$BUNDLE/source/data" --annotations anchors.jsonl \
    --downstream "$DOWNSTREAM" --output runs/full
```

| Stage | GPUs | Per GPU | Accumulation | Global examples/update | Peak LR |
|---|---:|---:|---:|---:|---:|
| AR | 32 | 16 | 1 | 512 | 1e-5 |
| Slots | 32 | 16 | 1 | 512 | 2e-5 |
| Joint | 32 | 16 | 1 | 512 | 1e-5 |
| Action | 32 | 16 | 1 | 512 | 2e-5 |

Stages 1–3 default to 16 epochs each. Stage 4 defaults to 8 epochs.
Each epoch uses complete global batches, dropping the shuffled remainder.
A manifest must contain at least one global batch. The default seed is 42.
Use four values for `--lr` and `--accumulation`. Stage 4 uses the fourth value.
Set `--steps` with four counts for all stages or one count with `--action-only`.
The resolved stage budgets are saved in `recipe.json`.

The default run uses 32 GPUs with 16 examples per GPU in every stage.
Each optimizer update consumes 512 examples. The single-node launcher
defaults to 32 processes. For four nodes with eight GPUs each, prepare the
manifest once, then run the following on every node. Set `NODE_RANK` to
0, 1, 2 or 3 and `MASTER_ADDR` to the address of node 0. Use identical data
and argument paths on all nodes. Only rank zero writes the output.

```bash
NNODES=4 NPROC_PER_NODE=8 NODE_RANK="$NODE_RANK" MASTER_ADDR="$MASTER_ADDR" \
    bash train.sh --data "$BUNDLE/source/data" --annotations anchors.jsonl \
    --downstream "$DOWNSTREAM" --output runs/full
```

For fewer GPUs, set `NPROC_PER_NODE` to the local GPU count. With eight GPUs
on one node, each stage accumulates four batches of 16 per GPU. With automatic
accumulation, the local batch times GPU count must divide the global target.
Explicit `--accumulation` counts override both automatic sizing and targets.
Set `--pack-size 4` to reduce activation memory without changing the global batch. Each
pack's loss is weighted by its example count. Training stops if the XR1
collator drops examples. Token and Slot losses are normalized within packs,
so changing pack size can change their relative weighting.

AdamW uses betas (0.9, 0.95), epsilon 1e-6 and weight decay 0.01. Each stage
resets optimizer state and uses 8% linear warm-up followed by cosine decay
to 10% of peak LR. Gradients are averaged across GPUs before clipping.
Each rank holds a complete policy. Optimizer state is sharded by parameter.
The default `--cpu-offload` keeps FP32 master weights and AdamW moments in
host memory. Budget roughly 12 bytes per trainable parameter across ranks
plus staging and dataset overhead. `--no-cpu-offload` moves this state to GPU.
Only rank zero exports the policy and records the resolved schedule in
`recipe.json`. Optional `--save-stages` saves intermediate model states only.

The XR1 architecture, 30-step horizon, data, auxiliary heads and objective
weights below are specific to this adaptation.

## Training stages

| Stage | Phase | Trainable components | Objective |
|---|---|---|---|
| 1. Autoregressive training | Pretraining | Last eight language layers, final norm and two auxiliary decoders | Text CE + 1.25 × discrete action CE |
| 2. Slot warm-up | Pretraining | Slot projections and prediction heads only | Masked Slot loss |
| 3. Joint training | Pretraining | Entire XR1 policy and all auxiliary heads | XR1 action loss + 0.05 × text CE + 0.025 × discrete CE + 0.10 × Slot loss |
| 4. Action-only fine-tuning | Downstream fine-tuning | Entire XR1 policy, auxiliary heads disabled | XR1 action loss only |

For each packed example, the readout uses only the observation prefix before
the action turn. Its mean initializes two independent teacher-forced GRU
decoders. Text uses the VLM vocabulary and discrete actions use a separate
codebook. Neither decoder feeds answers into XR1. Slot heads consume the global
mean plus 24 ordered regions from adaptive average pooling. These represent
two arms, six targets, twelve arm–target relations and four obstacles. The
default masked objectives cover progress, phase, target and gripper boxes,
contact location, gripper and contact transitions, and obstacle boxes.
Metric deltas and obstacle risk are disabled by default.

Stages 3 and 4 update the full policy, including the vision encoder,
language model, token embeddings and action expert. Stage 3 also trains the
auxiliary heads. Stage 4 uses only the action objective and backpropagates
through the VLM. No additional learned tokens are inserted. Only parameters
connected to the active losses receive gradients. Export writes the native
policy directly to `model.pt` alongside `inference.json` and `recipe.json`.
The export excludes auxiliary heads.

## Run records

Rank zero writes hashes for the initialization, normalization arrays and
trajectory JSONs in `recipe.json` and `episodes.jsonl`. For pretraining it also
records the anchor manifest and available index and codec digests. Hashing
reads the inputs once, so stage them on local storage. To supply statistics
fitted on a training split, pass `--normalization /path/to/inference.json`
with `mean`, `std`, `q01` and `q99` under `normalization_and_history`.

## Checkpoint provenance

Training started from
Xiaomi-Robotics-1-5B and proceeded through autoregressive pretraining,
Slot warm-up and joint training. Stage 4 fine-tuned the full policy
using only the action loss.

The training script saves the policy directly to `model.pt` and writes its
settings to `inference.json`. It records both file digests in `SHA256SUMS`
alongside the digests of `recipe.json` and `episodes.jsonl`.
