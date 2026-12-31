# DisproofRUA

- **Contributor** — Disproof AI Lab, The University of Sydney
- **Paper** — Alignment Drives Reuse: Learning Generalizable Robot-Use Agents from Heterogeneous Experience
- **arXiv** — [2611.26376](https://arxiv.org/abs/2611.26376)
- **Original code** — [DisproofRUA](https://github.com/DisproofAILab/DisproofRUA-Preview), snapshot `b0c1a93043195c7d1887cd7a479b01732077ca73`. The files needed to run the policy are included in [runtime/](runtime/). You do not need access to the original repository.

DisproofRUA runs GPT-6.2 Astra as a robot-use agent. This evaluation-only
adapter supports RoboDojo Sim, ARX X5, joint control and one environment per
policy server. XPolicyLab supplies the
[observation and action conventions](../../README.md#-standard-data-formats).
RoboDojo supplies the instruction, calibrated RGB, robot state and native
step limit and scores each episode.

[Evaluation results and episode records](#evaluation-results).

## Installation

Use a Linux NVIDIA host. The reference stack used Isaac Sim **5.1.0**, a 580
driver, and Python **3.11.18**. Start with the
[RoboDojo installation guide](https://robodojo-benchmark.com/doc/usage/install-and-download/)
to install the simulator and its submodules. Use RoboDojo
`c3af1ac6ad7302c0c09d17f4b050fd3a5c68c921` and official assets revision
`1127bda94f172d757386945af3eb3a6754d1a4e6` to reproduce the reference run.
Use its cuRobo submodule `d17b54ce32cba095c0b000c4c58777075d11de0e`.
Place this XPolicyLab PR checkout at `RoboDojo/XPolicyLab` instead of the
default XPolicyLab submodule revision. Initialize the assets with
`HF_REVISION=1127bda94f172d757386945af3eb3a6754d1a4e6 bash scripts/init_assets.sh`.
No training dataset is needed.

From the RoboDojo root, create the policy and the Agent's SDK environments
separately from the simulator. Set `SIM_ENV` to the absolute directory of
your RoboDojo simulator environment.

```bash
export POLICY_DIR="$PWD/XPolicyLab/policy/DisproofRUA"
export WORK="$HOME/disproof-rua-eval"
mkdir -m 700 -p "$WORK"
python3.11 -m venv "$WORK/policy"
PATH="$WORK/policy/bin:$PATH" bash "$POLICY_DIR/install.sh"
bash "$POLICY_DIR/runtime/tools/setup_agent_python.sh" "$WORK/agent"
```

cuRobo may reuse the simulator Python. If it needs different Python packages,
provide a wrapper that selects the cuRobo Python and library paths. For
example, the reference simulator kept its original WebSocket dependency and
exposed `websockets==15.0.1` to the cuRobo subprocess via a separate
`PYTHONPATH` directory. Do not change the simulator environment to install
the policy package.

Install [Codex CLI 0.171.0-alpha.13.2 for Linux x86-64](https://registry.npmjs.org/@openai/codex/-/codex-0.171.0-alpha.13.2-linux-x64.tgz).
Extract the archive and add its `codex` executable to `PATH`. Use an evaluator-authorized
Codex login with access to **`gpt-6.2-astra`**. The policy sets reasoning
effort to **high**. The Codex binary and login live on the policy host.
Provision the login separately, set `CODEX_AUTH_FILE` to its owner-only
`auth.json` path and do not copy it into the checkout. There is no local
checkpoint for GPT-6.2 Astra and no exposed provider weight snapshot to
pin. Model access must be arranged privately for official evaluation.

Install and start the auxiliary models. The install script pins their source
revisions. The weight script uses the published checkpoints and verifies
their SHA-256 digests. The CUDA extension compiler must target the host GPU
(`8.9` for L40S or RTX 4090).

```bash
python3.11 -m venv "$WORK/vision"
python3.11 -m venv "$WORK/da3"
TORCH_CUDA_ARCH_LIST=8.9 bash "$POLICY_DIR/install_vision.sh" \
  "$WORK/vision/bin/python" "$WORK/da3/bin/python" "$WORK/model-sources"
bash "$POLICY_DIR/fetch_weights.sh" "$WORK/weights"
# Keep this command running in a separate terminal while evaluating.
bash "$POLICY_DIR/start_services.sh" "$WORK/vision/bin/python" \
  "$WORK/da3/bin/python" "$WORK/weights" "$WORK/service-logs"
```

The services bind to loopback on ports 8097 (SAM 2.1 Hiera Tiny), 8098
(GraspGenX) and 8099 (DA3-BASE). DA3 is used on demand for RGB reconstruction.
It does not require enabling simulator depth.

Generate the host config after the services are ready. The command checks
the service endpoints, generates the gripper geometry from the public X5
assets, and writes host-specific paths and settings under `$WORK`.
`--enable-camera-calibration` enables the two public camera-calibration
fields in the local evaluator config. Omit it when they are already enabled.

```bash
DISPROOF_RUA_DEPLOY="$(
  PYTHONPATH="$POLICY_DIR/runtime" "$WORK/policy/bin/python" "$POLICY_DIR/configure.py" \
    --work "$WORK/run" --codex "$(command -v codex)" --auth-file "$CODEX_AUTH_FILE" \
    --agent-python "$WORK/agent/bin/python" --curobo-python "$SIM_ENV/bin/python" \
    --enable-camera-calibration
)" && export DISPROOF_RUA_DEPLOY
```

For separate Linux users on a dedicated host, prepare an unprivileged Actor
account and pass `--agent-user NAME` to the policy setup from the root
supervisor. The prepared SDK interpreter and Codex executable must be
readable and executable by that account. Put the SDK environment outside the
private `$WORK` directory (for example `/opt/disproof-rua-agent`) and pass its
interpreter to `--agent-python`. Keep the private host configuration
and credentials inaccessible to it. The policy server can also run without
`--agent-user` under a dedicated evaluator account in an isolated VM.

## Data Processing

No dataset conversion is required. The policy consumes the current episode's
RoboDojo observations. The stored evaluation records are separate from the
runtime.

## Training

Evaluation only. This submission does not train or fine-tune a model.
No training release is planned as part of this integration.

## Evaluation

Run one episode first. Use RoboDojo's native launcher and its native action
budget. Add `--dry-run` if you only want to inspect the resolved launch.

```bash
PATH="$WORK/policy/bin:$PATH" bash scripts/robodojo.sh eval --policy-dir "$POLICY_DIR" \
  --policy-env "$WORK/policy" --eval-env "$SIM_ENV" --task stack_bowls \
  --ckpt no-checkpoint --env-cfg arx_x5 --action-type joint --seed 0 \
  --policy-gpu 0 --env-gpu 0 --eval-num 1
```

For a protocol check without credentials, model services or the simulator,
use the XPolicyLab debug mode. It runs the same server, observation and
action transport with a deterministic device fixture. The debug loop checks
RGB channels, native detailed instruction, step counters and action shapes.
It is not a policy performance measurement.

```bash
for encoded in 0 1; do
  EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED="$encoded" bash "$POLICY_DIR/eval.sh" \
    RoboDojo stack_bowls no-checkpoint arx_x5 joint 0 0 0 "$WORK/policy" "$WORK/policy"
done
```

The standard RoboDojo result files are written under `eval_result/`. Policy
sessions are written to `$WORK/run/sessions/`.

## Evaluation Results

Our local RoboDojo Sim Agent Track evaluation covered **1,700 episodes** across
**34 tasks**, with 50 episodes per task at seed 0. Generalization tasks used
25 standard and 25 randomized episodes. RoboDojo's `summarize` reported
**82.29% average success rate** and an **85.49/100 average score**.

- [Full RoboDojo summary on Hugging Face](https://huggingface.co/datasets/DisproofAILab/disproofrua-robodojo-pilot/blob/832f108742c8ca6be1cb021b64fd82e4911d36b7/_summary.md)
- [Per-task episode records on Hugging Face](https://huggingface.co/datasets/DisproofAILab/disproofrua-robodojo-pilot/tree/832f108742c8ca6be1cb021b64fd82e4911d36b7/tasks)

The summary's progress column uses the script's default denominator of 42 tasks
across three seeds. All 34 tasks are complete for the seed-0 evaluation reported
here.
