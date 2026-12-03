# WorldScape Policy 2.5 Preview

**Contributor:** WorldScape team | **Paper:** pending | **arXiv:** pending | **Code:** [WorldScape-Policy, `worldscape_policy_2_5-preview` branch](https://github.com/manifoldai-research/WorldScape-Policy/tree/worldscape_policy_2_5-preview).

Supports RoboDojo, `arx_x5`, absolute `joint` actions.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Prepare the RoboDojo workspace with `XPolicyLab/` and `env_cfg/` as siblings. Use a separate Python 3.11 environment for the policy and keep the simulator in its RoboDojo environment.

```bash
# Run inside the activated policy environment.
cd RoboDojo/XPolicyLab/policy/WorldScape_Policy_2_5_Preview
bash install.sh
```

## Data Processing

The default `TShapeVLMFeatureEncoder` places the RGB head view above the left and right wrist views on a 448 × 512 canvas (width × height). Qwen receives the current mosaic and up to 20 past mosaics sampled at 1 Hz. T5 encodes the raw task instruction. The policy combines both sources through `joint_t5_vlm`. The Wan video input uses its own `mosaic_T` layout.

## Training

The [three-view RoboDojo guide](https://github.com/manifoldai-research/WorldScape-Policy/blob/worldscape_policy_2_5-preview/docs/robodojo_three_view.md) covers feature caching, 5B posttraining and export. Run the [training recipe](https://github.com/manifoldai-research/WorldScape-Policy/blob/worldscape_policy_2_5-preview/recipes/posttrain/posttrain_robodojo_joint_t5_vlm.sh) from that checkout.

## Model Assets

Run `bash download_checkpoint.sh` to download the [RoboDojo checkpoint](https://huggingface.co/manifoldai-research/WorldScape-Policy-2-5/tree/main/wsp_2_5_preview_posttrain_robodojo) into `checkpoints/wsp_2_5_preview_posttrain_robodojo/`. If that directory already contains an earlier download, use `--output /path/to/new-checkpoint` and set `WORLDSCAPE_CHECKPOINT` to that path on the server.

The [checkpoint exporter](https://github.com/manifoldai-research/WorldScape-Policy/blob/worldscape_policy_2_5-preview/tools/checkpoint/export_robodojo_joint_t5_vlm.py) bundles Wan, T5, Qwen, the trained projector and their processors. The server checks the encoder in `model_config.yaml` against `deploy.yml`.

## Evaluation

Run one task and seed from this policy directory:

```bash
bash eval.sh RoboDojo stack_bowls \
  wsp_2_5_preview_posttrain_robodojo arx_x5 joint 0 \
  0 0 /path/to/policy-env RoboDojo
```

The final four arguments select the policy GPU, simulator GPU, policy environment and simulator environment. Replace `/path/to/policy-env` and `RoboDojo` with your environment paths or names. By default, the benchmark root is the parent of `XPolicyLab/`, matching the standard RoboDojo layout. Set `BENCH_ROOT=/path/to/RoboDojo` only for a separate benchmark workspace; the shared robot metadata must remain beside this XPolicyLab checkout. Simulation uses the standard XPolicyLab client launcher and the simulator's default runtime/cache settings.
