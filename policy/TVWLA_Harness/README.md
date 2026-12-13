# TVWLA_Harness

**Contributor:** TVWLA Team (WanRenAI) | **Paper:** TVWLA-Harness v7.0 Technical Report (planned) | **arXiv:** TBD | **Original code:** `TVWLA_Agent` (vendored under `vendor/` for standalone XPolicyLab reproduction)

Dual-loop multimodal embodied manipulation agent combining a frozen slow-loop StateGraph (`qwen3.8-max-0902`, episode-local memory, multi-view 3D ray triangulation, parameterized general skills, visual/tactile `VerifyEffect`, and episode-local RSI) with a zero-pixel 25 Hz fast reflex loop (exact ARX X5A dual-arm CBF Diff-IK QP + canonical 16D `ContactObserver` + frozen 463,634-parameter `Mini-TWM + Residual PPO` with confidence/risk/phase gating). Supports `bench_name=RoboDojo`, `env_cfg_type=arx_x5` (stock RGB-only, no depth), `action_type=joint`, `eval_batch=false`.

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

Not applicable. The 463,634-parameter `Mini-TWM + Residual PPO` tactile reflex kernel is trained solely on our independent Dual ARX X5A MuJoCo domain-randomization simulator (`RoboDojo/sim/`), completely separate from RoboDojo layouts. No RoboDojo dataset conversion is required.

## Training

Train and freeze the 463,634-parameter `Mini-TWM + Residual PPO` checkpoint on the independent Dual ARX X5A MuJoCo environment (zero RoboDojo layouts used):

```bash
bash train.sh
# Produces: $TVWLA_ROOT/RoboDojo/checkpoints/tvwla_arx_x5a_v7_frozen.pt
```

## Evaluation

```bash
# 1. XPolicyLab debug closed loop (no Isaac Sim or API key required)
cd XPolicyLab/policy/TVWLA_Harness
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=0 bash eval.sh RoboDojo stack_bowls debug arx_x5 joint 0 0 0 <policy_env> <client_env>
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo stack_bowls debug arx_x5 joint 0 0 0 <policy_env> <client_env>

# 2. Single-task Isaac Sim evaluation
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls tvwla_arx_x5a_v7_frozen arx_x5 joint 0 0 0 <policy_env> RoboDojo

# 3. Full RoboDojo Agent Track sweep (from RoboDojo repo root)
bash scripts/robodojo.sh benchmark \
  --policy-dir XPolicyLab/policy/TVWLA_Harness \
  --ckpt tvwla_arx_x5a_v7_frozen \
  --policy-env <policy_env> \
  --seed 0 --eval-num native \
  --dimension generalization,precision,long-horizon,memory
```

## Compliance Notes (2026-11-14 Agent Track Rules)

- **Single frozen system**: Identical code, system prompt (`prompts/system_prompt.md`), general skill library, ARX X5A URDF, and frozen 463,634-param checkpoint (`MANIFEST.json` SHA-256 pinned) across all tasks; zero `task_name` routing.
- **Task-conditioned input**: Consumes only `obs["extra_info"]["detailed_instruction"]` and `obs["instruction"]`.
- **Observation & termination boundaries**: Consumes only public RGB views (`cam_head`, `cam_left_wrist`, `cam_right_wrist`) and proprioceptive joint states; depth is stripped. Upon finishing, `deploy.py` sends stationary hold actions until `TASK_ENV.is_episode_end()` returns `True` naturally without reading `reward_manager` or `env.success`.
- **Episode isolation**: Fresh `EpisodeMemory`, fresh VLM context, and fresh tactile observer on every `reset()`.
- **Third-party foundation model disclosure**: `qwen3.8-max-0902` via Alibaba DashScope (`temperature=0.0`, `enable_thinking=false`, `max_tokens=1400`, `max_image_side=640`).
