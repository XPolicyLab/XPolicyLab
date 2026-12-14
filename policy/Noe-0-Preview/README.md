# Noe-0-Preview

**Contributor:** Noematrix Team | **Paper:** Not released | **arXiv:** Not released | **Original code:** Not released

Noe-0-Preview is a world action model (WAM) built on the Wan 14B backbone. This adapter supports RoboTwin 2.0 on Aloha-AgileX with end-effector actions (`ee`). The model implementation is included in `vendor/noe_wam/`.

[![Model on Hugging Face](https://huggingface.co/datasets/huggingface/badges/raw/main/model-on-hf-sm.svg)](https://huggingface.co/NoematrixTeam/Noe-0-Preview-RoboTwin2.0)
[![Dataset on Hugging Face](https://huggingface.co/datasets/huggingface/badges/raw/main/dataset-on-hf-sm.svg)](https://huggingface.co/datasets/NoematrixTeam/Noe-0-Preview-RoboTwin2.0)

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](https://github.com/XPolicyLab/XPolicyLab/blob/main/README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Method and results

**Pretraining.** We use a vision-language model to segment each demonstration, annotate the episode goal and the action performed in each segment, and score how well each action was executed. We condition the WAM on these quality scores, then use it to filter out samples with high action prediction error and retrain on the remaining data.

**RoboTwin posttraining.** We trained the 110K-step checkpoint for another 20 epochs on our RoboTwin 2.0 demonstrations, using image-space augmentation to improve visual and spatial generalization. We used NVIDIA H100 GPUs for posttraining. The original evaluation used a RoboTwin checkout based on commit `6e75b8b`. The adapter's XPolicyLab reference commit is `e17e8b0` (`main`). Our full technical report will provide a more detailed analysis of the data and model.

We evaluated the posttrained checkpoint on 50 tasks with 100 trials per task in each condition.

| Model | Clean → Clean | Clean → Random | Mean success |
| --- | ---: | ---: | ---: |
| Noe-0-Preview | 94.30% | 87.44% | **90.87%** |

## Installation

Place this policy under `XPolicyLab/policy/Noe-0-Preview/` in your RoboTwin checkout. Activate a Python 3.12 policy environment with CUDA support and run the following from the RoboTwin root.

```bash
cd XPolicyLab/policy/Noe-0-Preview
bash install.sh
cp -n configs/env.example configs/local.env
```

In `configs/local.env`, set `NOE_WAN21_ASSETS` to an absolute directory, for example `/shared/models/wan21_i2v_14b`. For posttraining, also set `NOE_PARENT_CHECKPOINT` and `NOE_ROBOTWIN_DATASET_ROOT`. From the policy directory, download the Wan2.1 components used for training and evaluation.

```bash
source configs/local.env
hf download Wan-AI/Wan2.1-I2V-14B-480P-Diffusers \
  --revision b184e23a8a16b20f108f727c902e769e873ffc73 \
  --include 'vae/*' 'text_encoder/*' 'tokenizer/*' 'image_encoder/*' 'image_processor/*' \
  --local-dir "$NOE_WAN21_ASSETS"
```

The command places the VAE in `$NOE_WAN21_ASSETS/vae/` and the UMT5 text encoder in `$NOE_WAN21_ASSETS/text_encoder/`. It also downloads the tokenizer, CLIP image encoder and image processor into sibling directories.

### Simulator motion planner

The reported scores use cuRobo v0.7.8 ([upstream commit](https://github.com/NVlabs/curobo/commit/d64c4b005459db10c5dd867d8b30a87d5bda9bdb)) with the [planner reproducibility patch](tools/curobo/robotwin.patch). It resets planner state after warmup and fixes state-dependent costs and CUDA kernel synchronization. After setting up RoboTwin, activate the simulator environment, then run this command from the policy directory:

```bash
bash tools/curobo/install.sh
```

The installer builds for your CUDA environment and checks that the simulator Python loads the patched extensions. It requires Git, the cuRobo v0.7.8 build dependencies, and a CUDA toolkit compatible with the installed PyTorch. For a build without a visible GPU, set `TORCH_CUDA_ARCH_LIST` for the target GPU. The reported evaluation ran on H100 with simulator Python 3.10 and PyTorch 2.7.1+cu128.

## Model Assets

From the policy directory, sign in to Hugging Face with an account that has access. Run the command for your workflow after the Wan2.1 download above.

| Workflow | Command | Installed checkpoint |
| --- | --- | --- |
| Evaluation | `bash download.sh eval` | `checkpoints/posttrained/native/mp_rank_00_model_states.pt` |
| Posttraining | `bash download.sh posttrain` | `$NOE_PARENT_CHECKPOINT/model.pt` and `READY` |

Both commands use a pinned revision and verify the checkpoint size and SHA-256.

## Data Processing

We generated 2,500 demonstrations across 50 tasks, excluded 31 during preparation and annotation, and used 2,419 for training and 50 for validation.

The released LeRobot v2.1 export uses the standard XPolicyLab feature keys. `observation.state` and `action` store 16-dimensional end-effector states and actions. The three RGB streams use `cam_high`, `cam_left_wrist`, and `cam_right_wrist` under `observation.images`.

Extract the training archives first, then the validation archive to install one held-out trajectory per task and the combined metadata with the original episode IDs. Run `process_data.sh` to verify the splits and files. The archives are ready for training as extracted.

```bash
HF_ENDPOINT=https://huggingface.co hf download NoematrixTeam/Noe-0-Preview-RoboTwin2.0 --repo-type dataset \
  --revision cac92132015fbd4fef08ad7613a4b3312d0adf38 --local-dir ./robotwin-release
mkdir -p "$NOE_ROBOTWIN_DATASET_ROOT"
for archive in ./robotwin-release/train/*.tar; do
  tar -xf "$archive" -C "$NOE_ROBOTWIN_DATASET_ROOT"
done
tar -xf ./robotwin-release/validation/held-out.tar -C "$NOE_ROBOTWIN_DATASET_ROOT"
bash process_data.sh RoboTwin posttrain agilex ee
```

## Training

To posttrain on one eight-GPU node, run the command below. It loads `NOE_PARENT_CHECKPOINT` and writes checkpoints under `outputs/noe-robotwin/` by default.

```bash
bash train.sh RoboTwin posttrain agilex ee 42 0,1,2,3,4,5,6,7 8
```

For multi-node training, set `NOE_TRAIN_HOSTS` and the shared asset, output and log paths in `configs/local.env`. Use eight GPUs per host and passwordless SSH. Run `bash launch_distributed_posttrain.sh start robotwin` to launch and `bash launch_distributed_posttrain.sh status robotwin` to check progress.

## Evaluation

To evaluate the released model, complete Installation and Model Assets, then run the command below. On RoboTwin `6e75b8b`, the launcher uses the native `script/eval_policy.py` loop with the XPolicyLab policy server. For speed we distribute candidate seeds across GPUs and count the first 100 valid episodes per task in seed order. Unstable scenes detected during setup are skipped before policy execution. The C2R run used XPolicyLab `30a057c`, began with the native serial loop and continued with per-seed workers.

Replace `policy_env` and `eval_env` with the names of your policy and RoboTwin simulator environments. The loop runs all 50 tasks in both conditions and saves each run under `RoboTwin/eval_result/noe-robotwin/`. To evaluate a single task, add `--task adjust_bottle --policy-gpu 0 --env-gpu 0` to the launcher arguments.

```bash
for setting in clean random; do
  bash launch_robotwin_eval.sh --setting "$setting" --seed 0 --gpu-ids 0,1 \
    --checkpoint "$PWD/checkpoints/posttrained/native/mp_rank_00_model_states.pt" \
    --policy-env policy_env --eval-env eval_env
done
```

## License

The PolyForm Noncommercial License 1.0.0 covers Noematrix’s own code in this repository. Third-party components retain their original licenses. For commercial licensing, contact Noematrix.
