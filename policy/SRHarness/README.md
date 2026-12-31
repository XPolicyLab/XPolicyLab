# SRHarness

**SRHarness** (evolved from **RUA** · Robot User Agent) is a pure-vision closed-loop Agent & skill-harness policy for **RoboDojo** manipulation benchmarks.

- **Submission Type**: `Agent` (Eval-only, pure RGB vision + closed-loop primitive execution, no privileged simulator state)
- **Supported Benchmarks**: `RoboDojo`
- **Supported Robots (`env_cfg_type`)**: `arx_x5`, `aloha` (dual-arm `ee` / `joint`)
- **Training Support**: Eval-only (no `process_data.sh` / `train.sh`)

## Integrated Tasks (`sr_harness/tasks/`)

| Task | Category | Verified Sim Success | Entry Scripts |
| :--- | :--- | :--- | :--- |
| `insert_tubes` | Precision | 50 / 50 (100.0%) | `sr_harness/tasks/insert_tubes/` |
| `pour_balls_into_vase` | Precision | 46 / 50 (92.0%) | `sr_harness/tasks/pour_balls_into_vase/` |
| `fasten_screws` | Precision | 48 / 50 (96.0%) | `sr_harness/tasks/fasten_screws/` |
| `play_xylophone` | Precision | 48 / 50 (96.0%) | `sr_harness/tasks/play_xylophone/` |

## Installation

```bash
bash policy/SRHarness/install.sh
```

## Evaluation

Debug closed-loop test (no simulator required):

```bash
cd policy/SRHarness
export EVAL_ENV_TYPE=debug
bash eval.sh RoboDojo insert_tubes default arx_x5 ee 0 0 0 base base
```

Simulator evaluation example:

```bash
cd policy/SRHarness
bash eval.sh RoboDojo insert_tubes default arx_x5 ee 0 0 0 <policy_conda_env> <eval_env_conda_env>
```
