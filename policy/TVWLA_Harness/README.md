# TVWLA_Harness

**Contributor:** TVWLA Team (WanRenAI) | **Paper:** TVWLA-Harness Technical Report (planned) | **arXiv:** TBD | **Original code:** `TVWLA_Agent` (vendored under `vendor/` + Apache-2.0 `wan_wam_runtime/` for standalone XPolicyLab reproduction) | **License:** Apache-2.0 (`LICENSE`, `NOTICE.md`)

Dual-loop multimodal `Agent + WAM` embodied manipulation harness combining:
1. **Slow-Loop Multimodal Inner Agent (`qwen3.8-max-0902`)**: Episode-local `EpisodeMemory`, Section 2 test-time official demonstration grounding, closed-loop `VerifyEffect` physical progress verification, `RSI` stall detection & multi-modal trajectory branch switching (`wam_memory` vs `wam_flash`), and `return_home` completion guard.
2. **Mid-Loop Multi-Task World-Action Skills (`wam_memory` & `wam_flash`)**: Powered by the Apache-2.0 pretrained 5B DynamicMoT World-Action backbone (`open-gigaai/GigaBrain-0.8-WAM-RoboDojo-Sim`, `wan_wam_runtime/`) with gap-free 25 Hz causal `HistoryWindow` maintenance across agentic/geometric phases, Best-of-4 flow trajectory scoring, and gripper `ContactLatch`.
3. **Fast-Loop 25 Hz Zero-Pixel Tactile & Geometric Safety Kernel**: Frozen `463,634`-parameter `Mini-TWM + Residual PPO` contact/slip predictor (trained solely on independent Dual ARX X5A MuJoCo domain randomization), canonical 16D `ContactObserver`, cross-arm CBF chunk scoring, range-limited `PolicyIK`, and multi-view stereo geometric skills.

Supports `bench_name=RoboDojo`, `env_cfg_type=arx_x5` (stock RGB-only, no depth), `action_type=joint`, `eval_batch=false`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

```bash
cd XPolicyLab/policy/TVWLA_Harness
bash install.sh
bash download_checkpoint.sh
```

Set foundation-model credentials in the host environment (never committed):

```bash
export DASHSCOPE_API_KEY=<your_dashscope_key>
export DASHSCOPE_BASE_URL=https://llm-rjwzwzgyuh2m7sfv.cn-beijing.maas.aliyuncs.com/api/v1
export TVWLA_VLM_MODEL=qwen3.8-max-0902
```

## Data Processing

Not applicable for the tactile reflex kernel (`463,634` params trained solely on our independent Dual ARX X5A MuJoCo domain-randomization simulator `RoboDojo/sim/`). Optional Causal WAM training on official `data/RoboDojo_lerobot_v21_video` is provided via `RoboDojo/scripts/prepare_wam_mmap_cache.py`.

## Training

Train and freeze the `463,634`-parameter `Mini-TWM + Residual PPO` tactile reflex checkpoint on the independent Dual ARX X5A MuJoCo environment (zero RoboDojo layouts used):

```bash
bash train.sh
# Produces: $TVWLA_ROOT/RoboDojo/checkpoints/tvwla_arx_x5a_v7_frozen.pt
```

## Model Assets

```bash
bash download_checkpoint.sh
# Downloads & SHA-256 verifies:
#   1. checkpoints/tvwla_arx_x5a_v7_frozen/tvwla_arx_x5a_v7_frozen.pt (463,634-param Mini-TWM + Residual PPO)
#   2. checkpoints/GigaBrain-0.8-WAM-RoboDojo-Sim/ (Apache-2.0 5B DynamicMoT WAM backbone, ~25 GB)
#   3. checkpoints/tvwla_arx_x5a_v9_frozen/ (unified v9.0 bundle)
```

## Evaluation

```bash
# 1. XPolicyLab debug closed loop (no Isaac Sim or API key required)
cd XPolicyLab/policy/TVWLA_Harness
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=0 bash eval.sh RoboDojo stack_bowls debug arx_x5 joint 0 0 0 <policy_env> <client_env>
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo stack_bowls debug arx_x5 joint 0 0 0 <policy_env> <client_env>

# 2. Single-task Isaac Sim evaluation
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls tvwla_arx_x5a_v9_frozen arx_x5 joint 0 0 0 <policy_env> RoboDojo

# 3. Full RoboDojo Agent Track sweep (from RoboDojo repo root)
bash scripts/robodojo.sh benchmark \
  --policy-dir XPolicyLab/policy/TVWLA_Harness \
  --ckpt tvwla_arx_x5a_v9_frozen \
  --policy-env <policy_env> \
  --seed 0 --eval-num native \
  --dimension generalization,precision,long-horizon,memory
```

### Pre-Submission Official Isaac Sim 5.1.0 Verification (`v9.2`, 46/46 Agent Track Configs, `seed=0`, `eval_num=2`)

| Dimension | Evaluated Tasks | Mean Success Rate (%) | Mean Task Score (0–100) |
| --- | ---: | ---: | ---: |
| **Generalization** | `12 / 12` (`24` configs) | `39.58%` | **`46.56`** |
| **Precision** | `8 / 8` | `37.50%` | **`48.12`** |
| **Long-Horizon** | `8 / 8` | `50.00%` | **`63.12`** |
| **Memory** | `6 / 6` | `41.67%` | **`41.67`** |
| **Overall (4-Dim Unweighted Mean)** | **`34 / 34`** (`92` eps, `276/276` 3-cam MP4 OK) | **`42.19%`** | **`49.87`** |

*Note:* Pre-submission simulator verification across all 34 canonical Agent Track tasks (46 runnable configs, `eval_num=2`, `sweep_rc=0`, `robodojo.sh doctor pass=19 warn=1 fail=0`); 8 simulator-succeeded rubric-eligible episodes await VLM Rubric judge pass during official leaderboard evaluation after the test DashScope key hit its quota block.

## Compliance & Open-Source Attribution Notes (2026-11-14 Agent Track Rules)

- **Single frozen `Agent + WAM` system**: Identical code, system prompt (`prompts/system_prompt.md`), general skill library, ARX X5A URDF, frozen `463,634`-param tactile checkpoint, and frozen 5B DynamicMoT WAM checkpoint (`MANIFEST.json` SHA-256 `524ed200e2b22ededb555eca887096572b7f9763944e81d2c9475e24ecbf7dcc`) across all tasks; zero `task_name` routing.
- **Task-conditioned input**: Consumes only `obs["extra_info"]["detailed_instruction"]` and `obs["instruction"]`.
- **Observation & termination boundaries**: Consumes only public RGB views (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) and proprioceptive states; depth is ignored. Execution remains active until `TASK_ENV.is_episode_end()` returns `True` naturally without reading `reward_manager` or `env.success`.
- **Episode isolation**: Fresh `EpisodeMemory`, fresh VLM context, fresh `HistoryWindow`, fresh `ContactLatch`, and fresh tactile observer on every `reset()`.
- **Attribution (`NOTICE.md`)**: Credits `qwen3.8-max-0902` (Alibaba DashScope, `temperature=0.0`, `enable_thinking=false`), `Wan2.2` (Apache-2.0, Alibaba Wan Team), `open-gigaai/GigaBrain-0.8-WAM-RoboDojo-Sim` (Apache-2.0, GigaAI), and RoboDojo ARX X5A assets (MIT).
