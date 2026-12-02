# pbvr_policy

**Contributor:** local walkthrough | **Paper:** Pi0.5 technical report | **arXiv:** Not applicable | **Original code:** `policy/Pi_05` and https://github.com/Physical-Intelligence/openpi

`pbvr_policy` is a preparation adapter for Physical Intelligence's π0.5 policy, based on `policy/Pi_05`. `model.py` loads the checkpoint, reads camera images and joint state, and returns a joint-action chunk. At runtime, place the OpenPI checkout in `openpi/` and the π0.5 weights in `checkpoints/`. Weights are not committed.

Supported evaluation setting: `env_cfg_type=arx_x5`, `action_type=joint`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

```bash
cd XPolicyLab/policy/pbvr_policy
bash install.sh
source openpi/.venv/bin/activate  # OpenPI is uv-managed; there is no policy conda env
```

If `openpi/.venv` already imports `openpi` and `XPolicyLab`, `install.sh` stops there. Otherwise it runs `uv sync` in `openpi/`. The simulator still uses the `RoboDojo` conda environment.

`eval.sh` arg 9 is not a conda env: pass `uv` (uses `deploy.yml` `policy_uv_env_path`) or an explicit OpenPI project path.

## Data Processing

Converts RoboDojo demonstrations into the LeRobot repo consumed by training. The dataset uses the official keys — `observation.state`, `action`, `observation.images.cam_high` / `cam_left_wrist` / `cam_right_wrist` ([official LeRobot conversion](../../README.md#official-lerobot-conversion)); conversion runs inside OpenPI's pinned LeRobot environment, which sets the dataset version. The optional `expert_data_num` caps episodes for data conversion only. The optional `raw_task_dirs` is a source task directory or comma-separated task list under `data/<bench_name>/` (defaults to `ckpt_name`). `raw_task_dirs` may also be passed as the 5th argument.

```bash
cd XPolicyLab/policy/pbvr_policy
bash process_data.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> [expert_data_num] [raw_task_dirs]

# Example: convert stack_bowls demos for arx_x5 joint control
bash process_data.sh RoboDojo stack_bowls arx_x5 joint
```

## Training

```bash
cd XPolicyLab/policy/pbvr_policy
bash train.sh <bench_name> <ckpt_name> <env_cfg_type> <action_type> <seed> <gpu_id>

# Example: train on GPU 0
bash train.sh RoboDojo sim arx_x5 joint 0 0
```

Checkpoints land in `checkpoints/<bench_name>-<ckpt_name>-<env_cfg_type>-<action_type>-<seed>/`. The weights already linked here are:

```text
checkpoints/RoboDojo-sim-arx_x5-joint-0/59999
checkpoints/RoboDojo-sim-arx_x5-joint-1/59999
checkpoints/RoboDojo-sim-arx_x5-joint-2/59999
```

The directory suffix is the training seed. The eval `--seed` is a separate layout seed. By default training reads the LeRobot repo produced by `process_data.sh`; override it with `OPENPI_LEROBOT_REPO_ID`.

## Evaluation

```bash
cd XPolicyLab/policy/pbvr_policy
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_uv_env> <eval_env_conda_env>

# Example: one simulated episode from the repository root
bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/pbvr_policy \
  --task stack_bowls \
  --ckpt RoboDojo-sim-arx_x5-joint-0 \
  --policy-env uv \
  --eval-env RoboDojo \
  --action-type joint \
  --seed 0 \
  --eval-num 1
```

`deploy.yml` loads step `59999` with `train_config_name: pi05_base_aloha_full_sim_arx-x5_seed_0` and `repo_id: arx_x5_sim`.

## Configuration

`deploy.yml` keys to check before evaluation: `checkpoint_num`, `result_dir`, `obs_transform_pipeline`, `policy_uv_env_path`, `train_config_name` (must match the config used by `train.sh`), `repo_id`.

| Variable | Notes |
|---|---|
| `OPENPI_LEROBOT_REPO_ID` | Overrides the LeRobot repo id used by `train.sh`. |
| `OPENPI_FSDP_DEVICES` | Overrides the FSDP device count passed to OpenPI training. |
| `OPENPI_TRAIN_CONFIG_NAME` | Overrides the training config; defaults to `pi05_base_aloha_full_sim_arx-x5_seed_0`. |
| `OPENPI_DATA_MODE` | Data-processing mode passed to `openpi/scripts/process_data.py`; defaults to `image`. |
| `OPENPI_LOCAL_CACHE_ROOT` | Per-host cache root for the HF datasets and JAX compilation caches. |

## Notes

- `get_action()` calls the Pi 0.5 policy and returns a joint-action chunk.
- This folder does not replace `policy/Pi_05`. The smoke eval used checkpoint `RoboDojo-sim-arx_x5-joint-0` at step `59999`.
- `checkpoints/` is gitignored. `openpi/` is the local OpenPI checkout and is not vendored again in the review diff.
