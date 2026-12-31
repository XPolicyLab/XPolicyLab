# Recompute the frozen global normalization statistics

The historical source run supplied statistics but not its generation script.
This implementation scans the LeRobot parquet training frames selected by
`episode_ids.json` and cross-checks the frozen split: 2,419 training,
50 validation and 31 excluded episodes. It computes pooled-frame min/max
and q01/q99 for EEF16 actions and states without changing source data.

```bash
source configs/local.env
PYTHONPATH="$PWD:$PWD/vendor" python tools/generate_pooled_global_stats.py \
  --recipe configs/pooled_global_stats.yaml
```

The legacy per-episode template records `num_transition=528695`, whereas
the raw parquet scan observes 528998 training frames. The recipe records both
identities and verifies the reference **training** file at
`artifacts/normalization/training_q01_q99.json` (SHA256
`0c4ec4083a698e4d8abfe73558c0451fc1904b29626ec8796e0f4cef870bab36`).
The separate historical **inference** file at
`artifacts/normalization/inference_q01_q99.json` has SHA256
`b5824594a8f8b82b208463a77295f82e51849ef2daac7c63df643cbab4be4452`.
Do not use the inference file as the training reference. The script refuses
to overwrite an existing output; use `--output <new-path>` for a new run.
A template-free exploratory run produces a new statistics identity and must
use a separate training YAML, not silently replace the frozen recipe.
