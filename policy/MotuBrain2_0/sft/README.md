# MotuBrain 2.0 SFT

This standalone trainer depends on the public Motubrain 2.0 implementation.
The SFT code is licensed under [CC BY-NC-SA 4.0](LICENSE); see [NOTICE](NOTICE) for VPP2 attribution and
terms for the upstream runtime and separately downloaded weights.

```bash
python -m pip install '.[test]'
motubrain-sft prepare --recipe astribot_s1_base --format mbdf \
  --data /data/astribot/MBDF --dataset-id s1-release-v1 --output /work/s1-data
torchrun --standalone --nproc-per-node=4 -m motubrain_sft.cli train \
  --recipe astribot_s1_base --manifest /work/s1-data/dataset.json \
  --init GensPI/Motubrain2.0-Nano-Base --output /work/s1-native
```

Use a CUDA-capable PyTorch 2.9+ environment. For a single device use
`motubrain-sft train` with the same flags, optionally `--distributed none`.
`--init` also accepts Base or a directory with native `config.json` and
`model.safetensors`. Set `--revision` for a pinned Hub model snapshot, and
stage the frozen Wan VAE, T5Gemma and DA3 encoders locally if needed.
Use `--wan-config` or `--da3-config` for the respective raw weight files
when they need an external config. No XPolicyLab import is needed except
for the optional XPolicyLab trajectory HDF5 reader.

## Recipes and assets

| Preset | Reference configuration |
| --- | --- |
| `robodojo_arx_x5` | Absolute 32/55; base 20B initialization, history stride 16; 100k steps, global batch 128, LR 2e-5, warmup 5000, cosine to 1/6, grad guard 20. |
| `robodojo_arx_x5_stride25` | Original teacher variant, history stride 25; same optimizer and sampling. |
| `robotwin_aloha_ee` | Camera-relative 20/55; 100k budget, global batch 128, LR 2e-5 flat, grad guard 40, pixel condition noise off. The DMD teacher was selected at step 10k, not trained with a 10k LR schedule. Use `--export-step 10000` to stop and export that step without changing the LR budget. |
| `astribot_s1_4tasks` | 26-layer Nano-Base-compatible, 29/55, 313 selected episodes (51/56/156/50), equal task probabilities, coarse segmentation and fixed Chinese prompts, no RTC. 10k steps, global batch 128, LR 2e-5, warmup 100, save every 500. |
| `astribot_s1_demo_rtc` | Separate success-only Demo selection, fine-caption segmentation, episode sampling, 29/55, uniform RTC delays 0–13. 100k steps, global batch 512, flat LR 3e-5. Provide the selected Demo episodes and frozen stats. |
| `astribot_s1_base` | 52/55 base action representation with a public-dataset fine-tuning schedule; not a recovered SFT run. |

The configurations capture the recovered training settings, not proof that
a particular published bundle used them. Use the matching native EMA
checkpoint via `--init` for exact initialization; Base/Nano-Base remain
portable starting points. Pass original statistics via `prepare --stats-file`
(e.g. RoboDojo q99 stats, RoboTwin `rw_n2_q1.json`, Astribot reference or Demo stats).
Both native affine JSON and embodiment-keyed legacy q01/q99 JSON work.
Preparation records the input SHA-256. Without frozen arrays, global quantiles
deduplicate episode rows; relative stepwise statistics count each window at
its own horizon position. `--stats-max-windows` subsamples the fitting windows.

The teacher presets select [original Wan2.2 VAE weights](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/tree/main)
(BF16 except RoboTwin FP32) and [DA3-LARGE-1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/main).
Use the encoder overrides for the exact local assets if
available. The public VAE loader converts the original checkpoint to the
public runtime layout; that path is not a claim of bitwise parity with a
different VAE implementation. DA3 receives the augmented float observation
before resize and normalization. Both history and current/future are encoded
as separate causal clips. A local smoke run can override
`--batch-size 1 --grad-accum 1 --steps 2`.

## Episode metadata

All episode formats use state-derived targets by default. XPolicyLab HDF5 and
LeRobot allow `prepare --label-source action` for recorded commands. Native
RoboTwin reads grippers from vector columns 6 and 13 when available. For rows
already on the action grid, set `video_downsample_rate` and
`video_action_freq` to 2 and `action_index_mode: dense`. The Astribot 25D
LeRobot v3 joint layout is not a Cartesian EEF wire. Its missing poses
remain masked; use MBDF for full supervision.

Windows stay inside their selected caption segment. A short segment with
at least two downsampled positions contributes all legal stride phases. At
each phase, the last stepped RGB row repeats to fill the clip; actions
are interpolated between sampled RGB rows, so the same row repeats on
the action tail. Longer segments contribute only full windows. Re-run
`prepare` to upgrade manifests made with the older tail-clamping policy.
MBDF uses timed captions; LeRobot uses runs of valid caption indices.
Pass `--caption-level` to set supported annotation names in precedence order.

Optional `--episodes-json` defines the selected membership. Keys are paths
relative to `--data` (for LeRobot append `#<episode_index>` to the dataset
directory; use `.#0` for episode 0 at the input root). This example shows the
schema, not the historical four-task membership:

```json
{
  "pour/episode_001": {"task": "pour"},
  "phone/episode_005": {
    "task": "phone",
    "segments": [{"start": 0, "end": 85, "instruction": "把手机放到手机支架上"}]
  }
}
```

Caption bounds are inclusive. Optional per-episode `critical_events` are
half-open native frame intervals, e.g. `[[25, 40]]`. To supply just those
intervals, use `--events-json` with the same episode keys, e.g.
`{"task_01/episode_001.hdf5": [[25, 40]]}`. You can also put episode
metadata in `<episode>.sft.json` for HDF5 or `sft_episode.json` inside
an MBDF episode directory. The RoboDojo recipe first samples tasks by weight,
then reweights legal windows within the selected caption segment according
to event exposure, a density cap and protected prefix. A segment without
events keeps its uniform draw.

## Caching, resume and export

For RoboDojo-style text-only caching, use the same recipe, manifest and
encoder settings on `preencode` and `train`:

```bash
motubrain-sft preencode --recipe robodojo_arx_x5 --manifest /work/dojo/dataset.json \
  --init GensPI/Motubrain2.0-Base --text-cache /work/dojo-text
```

Pass `--text-cache /work/dojo-text` to training. This does not load T5Gemma
in the trainer and leaves RGB augmentation, Wan and DA3 online. It builds
a public text cache; it does not assert equality with a historical training
cache. For fully offline encoders instead use matching `--cache DIR
--cache-variants N` on both commands. Full entries store complete causal
windows and freeze RGB augmentation draws, not latent noise or RTC.

Checkpoints save live weights, sharded FP32 Adam/EMA state, LR clock and
rank-local RNG. Resume with `--resume /work/OUTPUT.train/step-00005000`
using the same LR budget and world size. Native BF16 export merges LoRA
when used and defaults to `--export-weights ema` for EMA recipes. Use
`--export-weights live` for raw weights. The bundle records the stats,
profile hashes, training counters, public encoder identifiers (including safe
Hub `wan_file`/`wan_subfolder`) and initialization fingerprints. Local asset
paths and the recipe are not exported. For a custom local encoder, supply the
matching assets through the deploy configuration.

## Tests

```bash
python -m unittest discover -s tests -p test_data.py
python -m pytest -q
torchrun --standalone --nproc-per-node=2 -m pytest -q \
  tests/test_training.py -k dcp_resume_and_native_lora_export
```

The last command exercises the tiny real WAM on two CUDA ranks; it does
not download pretrained weights or run a benchmark.
