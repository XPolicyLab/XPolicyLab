# RoboActualizer

**Contributor:** RoboActualizer Team (UC Berkeley) | **Paper:** One from Infinity: Actualizing Futures from Pretrained World Models into Robot Actions | **arXiv:** https://arxiv.org/abs/2609.36413 | **Original code:** https://github.com/7mare/RoboActualizer | **Checkpoints:** https://huggingface.co/Roboactualizer/RoboActualizer

`RoboActualizer` keeps a pretrained video world model frozen (V-JEPA 2.1 ViT-L/16, 384) and learns only a small actualizer: a DiT-S Mixture-of-Transformers (future-latent and action experts) trained with joint flow matching over future latents and action chunks. This adapter serves the RoboTwin 2.0 checkpoint trained under the official protocol (train on 50 clean demos × 50 tasks, test on Easy / Hard). Integration scripts live at this directory level; an inference-only copy of the upstream code (model, RoboTwin adapter, configs of this checkpoint; training code omitted) lives in `RoboActualizer/`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md).

## Installation

```bash
cd XPolicyLab/policy/RoboActualizer
bash install.sh                 # conda env "roboactualizer" (python 3.10, torch 2.7.1 cu128)
conda activate roboactualizer
bash download_checkpoints.sh    # policy weights + V-JEPA 2.1 encoder + umT5-XXL text encoder (~17 GB)
```

`download_checkpoints.sh` fetches:

| What | Source | Destination |
| --- | --- | --- |
| Policy weights, `dataset_stats.json`, training `config.yaml` (sha256-checked) | Hugging Face [`Roboactualizer/RoboActualizer`](https://huggingface.co/Roboactualizer/RoboActualizer) | `checkpoints/robotwin_clean50_ep15_ashift1/` |
| V-JEPA 2.1 ViT-L/16 384 encoder (frozen) | [V-JEPA 2](https://github.com/facebookresearch/vjepa2) (`dl.fbaipublicfiles.com/vjepa2`) | `RoboActualizer/checkpoints/vjepa2/` |
| V-JEPA 2 model code | `torch.hub` `facebookresearch/vjepa2` | torch hub cache |
| umT5-XXL text encoder + tokenizer | ModelScope (Wan) | `RoboActualizer/checkpoints/{DiffSynth-Studio,Wan-AI}/` |

A uv/venv environment works too: pass its directory (containing `bin/python`) as `<policy_env_or_uv_path>` to `eval.sh`.

## Data Processing / Training

**Eval-only adapter.** There is no `process_data.sh` / `train.sh` here. Data download, text/latent caching and training are in the upstream repository, [7mare/RoboActualizer](https://github.com/7mare/RoboActualizer) (sections *Data Preparation* and *Training*; data: [flex-pi/robotwin_3d](https://huggingface.co/datasets/flex-pi/robotwin_3d)). Training recipe of this checkpoint: official RoboTwin 2.0 clean split (50 tasks × 50 clean demos, aloha-agilex, three cameras), 15 epochs, lr 2e-4, AdamW weight decay 0.1 (none on 1-D params), fp32, video sigma shift 5 / action sigma shift 1.0, 4-frame z0 clip at interval 4, 4 future latents at stride 8, 32-step action chunks of absolute joint targets.

## Evaluation

```bash
cd XPolicyLab/policy/RoboActualizer
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env_or_venv_path> <eval_env_conda_env>

# Example
bash eval.sh RoboTwin adjust_bottle robotwin_clean50_ep15_ashift1 aloha_agilex joint 0 0 0 roboactualizer <robotwin_eval_env>
```

- `action_type` must be `joint` (the model predicts absolute joint targets: 6 arm + 1 gripper per arm).
- `ckpt_name` resolves through `XPolicyLab.utils.checkpoint_resolver`: the short name `robotwin_clean50_ep15_ashift1` (as downloaded), a run directory, or a path to a `step_*.pt`. `dataset_stats.json` must sit next to the weights unless `dataset_stats_path` is set.
- One policy server per evaluation run.

Our own runs (upstream harness, 100 episodes per task, official seeds from 100000 with expert check): **Easy 85.5 / Hard 21.4 / mean 53.45**.

## Configuration

Model-specific `deploy.yml` keys (the standard key set is kept as in `demo_policy`):

| Key | Default | Meaning |
| --- | --- | --- |
| `checkpoint_path` | `null` | Explicit weights file / directory; overrides `ckpt_name` resolution |
| `dataset_stats_path` | `null` | Action/state normalization stats; default: `dataset_stats.json` next to the weights |
| `sim_cfg_name` / `sim_task` | `eval_robotwin_dits_clean_ashift1.yaml` / `robotwin_dits_clean_ep15_ashift1` | Upstream config + task entry under `RoboActualizer/configs/` describing the architecture |
| `device` / `mixed_precision` | `cuda` / `"no"` | Inference runs in fp32 |
| `replan_steps` | `24` | Actions executed per 32-step predicted chunk |
| `num_inference_steps` | `10` | Euler steps of the flow sampler |
| `text_cfg_scale` | `1.0` | Text classifier-free guidance (1.0 = off) |
| `policy_seed` | `42` | Seed of the sampler noise (the env seed belongs to the simulator) |
| `default_instruction` | `follow the instruction` | Used only if an observation carries no instruction |
| `allow_dummy_policy` | `false` | `true` skips loading weights and returns zero actions (debug flow only; also via `ROBOACTUALIZER_ALLOW_DUMMY_POLICY=true`) |

## Notes

- The policy conditions on the current frame plus frames 4, 8 and 12 steps earlier, so it needs an observation at **every** control step. The standard `deploy.py` loop (`update_obs` before each `get_action`) provides that; a client that skips observations within a chunk will feed the model the wrong history.
- Images are consumed as the RGB arrays the server provides (`cam_head`, `cam_left_wrist`, `cam_right_wrist`); the adapter does no decoding and no channel conversion.
- Batch evaluation (`eval_batch: true`) keeps a separate frame history per `env_idx` and runs inference per environment.

## License

The adapter and the vendored code in `RoboActualizer/` are released under the MIT License ([`RoboActualizer/LICENSE`](RoboActualizer/LICENSE), copyright The RoboActualizer Authors). Code adapted from [Fast-WAM](https://github.com/yuantianyuan01/FastWAM) keeps its MIT license and copyright notice ([`RoboActualizer/LICENSES/FastWAM-LICENSE`](RoboActualizer/LICENSES/FastWAM-LICENSE)); see [`RoboActualizer/NOTICE`](RoboActualizer/NOTICE) for the adapted files and other third-party attributions. External components keep their own licenses: V-JEPA 2 weights and code (Meta) and the Wan umT5-XXL text encoder.

## Acknowledgements

The text-encoder wrapper, data processor and RoboTwin evaluation adapter are adapted from [Fast-WAM](https://github.com/yuantianyuan01/FastWAM). The world model is [V-JEPA 2](https://github.com/facebookresearch/vjepa2); RoboTwin 2.0 data comes from [flex-pi/robotwin_3d](https://huggingface.co/datasets/flex-pi/robotwin_3d).

## BibTeX

```bibtex
@article{du2026roboactualizer,
  title={One from Infinity: Actualizing Futures from Pretrained World Models into Robot Actions},
  author={Bang Du and Yichen Xie and Shuqi Zhao and Yuxin Chen and Menglin Wu and Masayoshi Tomizuka},
  journal={arXiv preprint arXiv:2609.36413},
  year={2026}
}
```
