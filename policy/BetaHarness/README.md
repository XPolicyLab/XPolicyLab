# BetaHarness

**Contributor:** Xibei Chen (BetaHarness Team, xibeichen@u.nus.edu) | **Paper:** Planned (December 28, 2026) | **arXiv:** Planned (December 28, 2026) | **Original code:** This directory (self-contained; derived in part from PyRUA-Lean and RPent, see NOTICE)

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

BetaHarness executes Python robot policies with a fresh model context for each episode. The public policy name and installation directory are both `BetaHarness`. The bundled Python runtime, wheel and CLI use the name `betaharness`.

## Installation

Copy this entire directory to `XPolicyLab/policy/BetaHarness/` in a RoboDojo workspace. Use Linux x86_64 and CPython 3.11 for the policy and the upstream environment for the evaluator. The qualified XPolicyLab revision is `6c6fb8ec5d6ab7851f06bf73cd159dc3f85f23e1`. The installer verifies the host source profile and the bundled wheel, installs the pinned dependencies and runs `pip check`.

```sh
cd /path/to/RoboDojo/XPolicyLab/policy/BetaHarness
python3.11 -m venv "$HOME/.venvs/betaharness"
. "$HOME/.venvs/betaharness/bin/activate"
bash install.sh
python download_codex.py "$VIRTUAL_ENV/bin/codex"
export BETAHARNESS_CODEX_BIN="$VIRTUAL_ENV/bin/codex"
export POLICY_PYTHON="$VIRTUAL_ENV/bin/python"
```

The default transport uses the evaluator's authorized Codex login and the checksum-verified public CLI. The model is `gpt-6.2-astra` with medium reasoning and ordinary service tier. For an OpenAI-compatible service, set `runtime: openai` in `deploy.yml`, configure `BETAHARNESS_BASE_URL`, and set `BETAHARNESS_API_KEY_ENV` to the name of the environment variable holding the key. Credentials belong in the host environment. The base launcher requires no local model weights. An optional external SAM3 service can provide segmentation.

## Data Processing

Not applicable. This eval-only agent consumes the current episode's public RGB images, joint state and task instruction. No dataset conversion is required.

## Training

Not applicable. The agent uses a fixed external foundation model and a bundled operating guide. There is no local training step or policy checkpoint.

## Evaluation

Run these commands from this directory with Conda on `PATH`. Set `CLIENT_ENV` to the installed XPolicyLab client Conda environment name or prefix. The final two arguments select the policy Python and evaluator environment. The checkpoint argument is a run label.

```sh
export CLIENT_ENV=robodojo
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=0 bash eval.sh RoboDojo stack_bowls debug arx_x5 joint 0 0 0 "$POLICY_PYTHON" "$CLIENT_ENV"
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo stack_bowls debug arx_x5 joint 0 0 0 "$POLICY_PYTHON" "$CLIENT_ENV"
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls betaharness arx_x5 joint 0 0 0 "$POLICY_PYTHON" "$CLIENT_ENV"
```

Official Debug runs ten synthetic episodes per mode and prints `[MAIN] eval finished` on completion. Simulation requires the official RoboDojo simulator and task assets. The qualified launcher runs both processes on one host with one environment per policy binding. After an accepted early finish, the worker retires and the adapter holds the observed arm positions and last commanded gripper openings until native termination. Only RoboDojo supplies scores. The allocator reconciles both pre-episode and mid-episode unstable exclusions against host receipts.

## Notes

- [Development and evaluation log (Section 5)](docs/development_log.md) records component versions, development data and verification.
- [Agent Track review notes (Section 7)](docs/agent_submission.md) describe model access, episode isolation and tool boundaries.
- [Local seed-0 results](docs/local_seed0_summarize.md) cover the historical frozen `57dbfb4b` snapshot and its sequential backfill.
- [NOTICE](NOTICE) credits PyRUA-Lean and RPent. The [Apache-2.0 license](LICENSE) accompanies this directory.
