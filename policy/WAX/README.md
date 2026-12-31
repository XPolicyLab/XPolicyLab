# WAX for RoboDojo

**Contributor:** Horizon Robotics | **Paper:** [WAX: Grounding World-Action Representation for Cross-Embodiment Robot Learning](https://arxiv.org/abs/2612.06185) | **arXiv:** [2612.06185](https://arxiv.org/abs/2612.06185) | **Original code:** This adapter includes a standalone runtime under `runtime/`.

WAX is a memory-conditioned world action model built from Wan2.2 TI2V-5B and a joint video-action backbone. It shares a 20D end-effector and gripper representation across embodiments and uses a private control head for the target embodiment. A clean current-state token conditions the action stream. The video branch packs three-view observations at multiple scales. The action stream attends to this visual context and to predicted video features.

This adapter supports RoboDojo simulation, `arx_x5`, and `joint` control. It executes 14D absolute targets from the ARX X5 joint decoder. One fixed checkpoint and inference configuration are used across tasks and layout seeds.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Install the [RoboDojo simulator environment](https://robodojo-benchmark.com/doc/usage/install-and-download/) and place this XPolicyLab checkout under the simulator's `XPolicyLab/` directory.

Use a CUDA 12.8 policy environment with Python 3.10 and CUDA-enabled PyTorch 2.8.0. Run `bash install.sh` in the activated policy environment. The standard XPolicyLab server and debug client use WebSockets ≥14. The debug client uses the 300-second request timeout set by `request_timeout_s` in `deploy.yml`. A separately installed XPolicyLab WebSocket package can be placed on `PYTHONPATH` when an Isaac Sim distribution pins an older version. The two-GPU backend test used two RTX 5090s. The backend takes a comma-separated device list and can be run separately from the simulator.

The official benchmark revision used for the score was `d419d611ff7c5541be986c43e63420fa70e792c8`, with XPolicyLab `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e` and HF benchmark assets `7289160159f99f9a65d3dc56921b053e14676326`. Use the official assets for all three layout seeds.

## Data Processing

This evaluation-only adapter consumes the official simulator observations directly. XPolicyLab decodes the RGB images. The checkpoint provides the action normalization statistics and ARX kinematics.

## Training

This XPolicyLab submission contains the WAX evaluation adapter only. We will open-source the WAX training code in a separate repository within three days of the official RoboDojo leaderboard listing.

## Model Assets

Use the same [RoboDojo checkpoint](https://huggingface.co/HorizonRobotics/WAX/tree/2117ca4cee879976a5956f16ae0dc1d304ec0366/RoboDojo) for all tasks and seeds. From this policy directory, download and verify the checkpoint in the activated policy environment.

```bash
export WAX_CHECKPOINT="$PWD/checkpoints/RoboDojo"
python download_checkpoint.py "$(dirname "$WAX_CHECKPOINT")" \
  --repo-id HorizonRobotics/WAX \
  --revision 2117ca4cee879976a5956f16ae0dc1d304ec0366
```

If the checkpoint is already on disk, set `WAX_CHECKPOINT` to the directory containing `artifact_manifest.json` and run `python download_checkpoint.py "$WAX_CHECKPOINT"`. Keep the inference configuration, model assets, normalization files and kinematics together in this directory.

The SHA-256 of `model.safetensors` is `a79eaf5b6655a96bbc295670ab521b0f436a5e3dfbf96fcb402159a97816f078`.

## Evaluation

From this policy directory, the standard `eval.sh` accepts all ten XPolicyLab arguments. Supply conda environments for the policy and simulator, or use `-` to use the active interpreters in their respective processes. With a local GPU backend, pass two policy GPU IDs and one simulator GPU ID.

```bash
EVAL_ENV_TYPE=sim EVAL_NUM=1 bash eval.sh \
  RoboDojo press_by_number WAX arx_x5 joint 0 0,1 2 wax robodojo
```

For a persistent two-GPU backend on the same machine, export `WAX_BACKEND_PORT` and run `bash setup_backend.sh wax 0,1 WAX` once. Each simulator worker uses its own XPolicyLab server for observation state. They can share the inference backend, which batches at most 16 examples with a 20 ms wait window. The optional environment variables `WAX_BACKEND_HOST`, `WAX_BACKEND_PORT`, and `WAX_DEVICE` set the backend address, port, and device placement. Keep any remote backend endpoint on the evaluation network.

Use RoboDojo's native suite counts for all 54 configurations. From the RoboDojo root:

```bash
for seed in 0 1 2; do
  bash scripts/robodojo.sh benchmark --policy-dir XPolicyLab/policy/WAX \
    --ckpt WAX --policy-env wax --eval-env robodojo \
    --policy-gpu 0,1 --env-gpu 2 --env-cfg arx_x5 --action-type joint \
    --seed "$seed" --eval-num native
done
bash scripts/robodojo.sh summarize
```

Each worker runs up to 10 simulator environments in parallel, subject to the task limit. WAX uses 20 denoising steps to predict each chunk of 32 actions and executes the full chunk. For visual context, it samples all three views every 30 control steps and keeps up to 20 past observations. The adapter uses RGB and camera calibration plus the simulator grid origin to express the state in the same local camera reference as training. The grid translation is independent of the task and objects. The native success, reward, task layout and video writers remain in the benchmark.

## Local results

| Evaluation seed | Episodes | Success rate | Score |
| --- | ---: | ---: | ---: |
| 0 | 2,100 | 28.20% | 33.73 |
| 1 | 2,100 | 26.45% | 32.05 |
| 2 | 2,100 | 28.60% | 33.82 |
| Mean ± population SD | 6,300 total | **27.75% ± 0.93 pp** | **33.20 ± 0.82** |

The three full runs used the same evaluated weights with the original deployment. The 25 standard `store_laptop_and_headphones` episodes for seed 2 were completed separately on the same configuration. Scores are local results pending official evaluation. The XPolicyLab entry point was tested separately.
