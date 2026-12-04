# Installation

Use Python 3.12 and a CUDA-compatible PyTorch build matching
`requirements.txt`. Install in an existing isolated environment:

```bash
python -m pip install -r requirements.txt
```

For XPolicyLab, place this policy at `XPolicyLab/policy/Noe-0-Preview/`
and run `bash install.sh`. Standalone training does not require XPolicyLab.
The evaluation scripts require a RoboTwin/XPolicyLab checkout and its
benchmark metadata.

## Shared assets and dataset

The default recipe is `configs/spaceaug_global.yaml`. Copy
`configs/env.example` to the ignored `configs/local.env`, replace the
placeholders with absolute shared paths, then source that private file.
The pretrained checkpoint, Wan2.1 components, dataset, and output directory
must be accessible at the same paths on every training node.

```bash
cp configs/env.example configs/local.env
# Edit configs/local.env with your own host list and asset paths.
source configs/local.env
python tools/validate_runtime.py --check-assets
python tools/preflight.py --mode train
bash tests/run.sh
```

Only the 100 frozen task-root prefixes are relocated to the configured
dataset mount; the 2,419 training episodes, 50 held-out episodes, ordering,
and window counts are checked against the original split. The archived
absolute-root manifest SHA256 and the new task-relative version are recorded
in `docs/CODE_PROVENANCE.md`.

Inference accepts a `native/mp_rank_00_model_states.pt` checkpoint file or
its containing step directory without optimizer shards or `READY`. A
published `model.pt` requires the declared `READY` contract. Exact
training resume instead requires the complete optimizer and scheduler state.
The default recipe uses separate source-training and historical-inference
normalization statistics; never exchange the two.

## Model assets

After sourcing `configs/local.env`, follow [Model Assets](README.md#model-assets). Run `bash download.sh eval` for the posttrained checkpoint or `bash download.sh posttrain` for the pretrained checkpoint and its `READY` file. The [installation instructions](README.md#installation) include the separate Wan2.1 download. Run `bash download.sh --check` to validate the pinned manifest offline.
