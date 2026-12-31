# EffectWAM Large (s020000)

**Contributor** — iFLYTEK and LindenBot · **Paper** — [EffectWAM](https://arxiv.org/abs/2611.32053) · **Model** — [pinned Hugging Face release](https://huggingface.co/haocui/xx-wam-mem-0.5-preview/tree/6791123ac4ba235b2340b3918ff0aed35a69cec7/weights/robodojo_release_20K_44nodes_261123_s020000)

EffectWAM is a 26.7B world-action model with a vision-language encoder. RynnBrain-8B encodes the first head-camera observation and instruction online on CPU. The action policy uses the current three RGB views, EE16 state and episode history to generate actions. The XPolicyLab name is `XX_WAM_MEM`. The submission package includes the model and training source under `upstream/`.

See the [XPolicyLab README](https://github.com/XPolicyLab/XPolicyLab#-common-workflow) for shared conventions. Official evaluation results appear on the [RoboDojo leaderboard](https://robodojo-benchmark.com/leaderboard).

## Installation

Run these commands from `XPolicyLab/policy/XX_WAM_MEM/`, with the benchmark's `env_cfg/` beside `XPolicyLab/`. The policy uses Python 3.10, PyTorch 2.11.0+cu128 and BF16. The simulator uses the separate RoboDojo/Isaac Sim environment.

```bash
conda create -n effectwam python=3.10 pip -y
conda activate effectwam
bash install.sh
export EFFECTWAM_ASSETS="$PWD/checkpoints/s020000"
bash download_checkpoint.sh "$EFFECTWAM_ASSETS"
```

The downloader retrieves the policy, normalization statistics, Wan inference assets and RynnBrain weights (about 56 GiB). It verifies each file against the fixed Hub revision, including previously downloaded files. Keep `EFFECTWAM_ASSETS` set in policy-server shells. Installation isolates the online RynnBrain Transformers 4.57.6 dependencies from the base training environment. Use the same absolute `XX_WAM_MEM_RYNNBRAIN_DEPS` in install and deployment to relocate that directory.

## Data Processing

The training converter consumes the shift-corrected RoboDojo EE16 LeRobot v3.0 export (25 Hz). Its action/state schema contains two absolute end-effector poses in XYZ + WXYZ order, each followed by gripper width. It reads MP4/Parquet and composes the three views in the model's training layout.

```bash
export XX_WAM_MEM_WAN_ROOT=/models/full-Wan2.1-I2V-14B-480P
export XX_WAM_MEM_PREPARED=/datasets/prepared/robodojo_rynnbrain
bash process_data.sh RoboDojo s020000 arx_x5 ee --device cuda:0
```

See [process_data.sh](../process_data.sh) for input paths. Include the conversion metadata at those paths. The official v3 input can be converted with `python -m xx_wam_mem.cli convert --source SOURCE --output MEDIA --tasks configs/robodojo/source_tasks.csv` in the upstream source root. The training preprocessing pipeline uses the full Wan text encoder and tokenizer and then prepares per-episode RynnBrain embeddings. The inference download supplies deployment assets. Training requires initialization weights.

To produce the `robodojo_pretrain` checkpoints ([Hugging Face](https://huggingface.co/haocui/xx-wam-mem-0.5-preview/tree/main/weights)), we pretrained the model on a combination of the official RoboDojo dataset and `data_xx`, a collection drawn from the datasets described in our [technical report](https://arxiv.org/abs/2611.32053).

**[data_xx (~25,000 hours)](https://huggingface.co/datasets/haocui/data_xx) — Coming Soon.**

## Training

```bash
export XX_WAM_MEM_SOURCE=/datasets/original_ee16
export XX_WAM_MEM_MEDIA_ROOT=/datasets/media
export XX_WAM_MEM_ACTION_GROUNDING_INIT=/models/training-init/action_grounding.pt
export XX_WAM_MEM_ACTION_EXPERT_INIT=/models/training-init/action_expert.pt
# Keep XX_WAM_MEM_WAN_ROOT and XX_WAM_MEM_PREPARED from the preceding step.
NNODES=1 bash train.sh RoboDojo s020000 arx_x5 ee 100008 0,1,2,3,4,5,6,7
```

The launcher supports `NNODES`, `NODE_RANK`, `MASTER_ADDR`, `MASTER_PORT` and trailing configuration overrides. Use the verified original dataset manifest for `XX_WAM_MEM_SOURCE`. Evaluation uses the released checkpoint directly.

## Evaluation

```bash
export EVAL_ENV_TYPE=debug
bash eval.sh RoboDojo stack_bowls s020000 arx_x5 ee 0 0 1 effectwam effectwam
export EVAL_ENV_TYPE=sim
bash eval.sh RoboDojo stack_bowls s020000 arx_x5 ee 0 0 1 effectwam robolab
```

For separate machines, start one policy-server process per independent evaluation and connect a simulator client:

```bash
bash setup_eval_policy_server.sh RoboDojo stack_bowls s020000 arx_x5 ee 0 0 effectwam 8000 0.0.0.0
# Simulator host, with the same adapter in the benchmark checkout
EVAL_ENV_TYPE=sim bash setup_eval_env_client.sh RoboDojo stack_bowls s020000 arx_x5 ee 0 0 robolab \
    ckpt_name=s020000,action_type=ee 8000 "$POLICY_HOST"
```

The three simulator seeds are 0, 1 and 2. In `deploy.yml`, `seed=1` sets the action sampler seed, `num_inference_steps=10` and `sigma_shift=1` control denoising, and `replan_steps=16` selects the first 16 actions of each 32-step `action_horizon`. The history stride is 25 observations. The submitted configuration uses online per-episode conditioning and single-environment rollouts.

The server launcher resolves `checkpoint_path` (action expert), `action_grounding_checkpoint_path`, `dataset_stats_path`, `wan_model_dir` and `rynnbrain_vl_model_dir` inside `EFFECTWAM_ASSETS`. Keep the release settings `deployment_adapter=robodojo_ee16`, `action_dim=16`, `device=cuda` and `mixed_precision=bf16`. The simulator supplies the instruction, with `default_instruction` as a fallback.

| Official RoboDojo Sim Evaluation | Tasks | Episodes | Overall SR (%) | Overall Score |
|---|---:|---:|---:|---:|
| Three-seed mean ± population SD | 42 | 6,300 | 41.97 ± 0.22 | 47.45 ± 0.14 |

The five capability dimensions receive equal weight. Official results are published under **EffectWAM-Preview** on the [RoboDojo leaderboard](https://robodojo-benchmark.com/leaderboard#robodojo). The attached archive contains the local evaluation summary, episode-level JSON and head/left-wrist/right-wrist videos.
