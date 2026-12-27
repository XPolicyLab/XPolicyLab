# COAP

**Contributor:** Kairui Hu | **Paper:** COAP, to be released around January 4, 2027 | **arXiv:** to be provided | **Original code:** released within three days of listing

COAP is a code-as-policy system for RoboDojo ARX X5: coding agents develop a skill library in a simulation playground with the official demonstrations and, for each task, write a program that calls it. The policy runs on a remote policy server; this folder is the client side. Supported: `RoboDojo` (the 34 tasks of the Agent Track average), `arx_x5`, `joint`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

```bash
cd XPolicyLab/policy/COAP
conda activate <policy_conda_env>   # any Python >= 3.10 environment other than RoboDojo's; pass the same one to eval.sh
bash install.sh
```

## Data Processing

Not supported (eval-only).

## Training

Not supported (eval-only).

## Evaluation

```bash
cd XPolicyLab/policy/COAP
export POLICY_ENDPOINT_URL='<address sent to the organisers>'
bash eval.sh RoboDojo <task_name> <ckpt_name> arx_x5 joint <seed> <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>

# Example
bash eval.sh RoboDojo stack_bowls code arx_x5 joint 0 0 0 <policy_conda_env> <eval_env_conda_env>
```

`<ckpt_name>` is only a label. One address serves all 34 tasks, several evaluations at once and several environments per evaluation. The address can also be set as `endpoint_url` in `deploy.yml`.
