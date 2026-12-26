# InnerLoop installation

InnerLoop runs three kinds of process. Only the first needs a GPU; only the second needs the network.

| Process | Runs in | Needs |
| --- | --- | --- |
| Policy server: observation checks, the episode loop, the cuRobo motion layer | the policy environment, on a GPU | Python 3.11, PyTorch with CUDA, cuRobo, XPolicyLab's dependencies |
| Planner: the model's rounds and its four tools, one process per episode, started by the policy server | `runtime/planner-env` | Python 3.10 or newer, the codex program, HTTPS access to the model endpoint, the API key |
| Python workspace: where the model's own code runs, one per episode, started by the planner | `runtime/planner-env`, CPU only | no network, no key |

Commands are for Bash on Linux x86_64. RoboDojo, its assets and its evaluator environment are the evaluator's own; nothing here changes them.

## Workspace layout

The adapter lives in the XPolicyLab checkout of a RoboDojo workspace and uses that workspace's `env_cfg/`:

```text
<RoboDojo workspace>/
├── env_cfg/arx_x5.yml, env_cfg/robot/_robot_info.json
├── XPolicyLab/
│   ├── setup_policy_server.py, utils/
│   └── policy/InnerLoop/        # this directory, complete
└── ...
```

## 1. Policy environment

The policy server needs PyTorch with CUDA, cuRobo's motion planner, SciPy, transforms3d, Pillow, PyYAML and XPolicyLab's own dependencies (`websockets >= 14`, msgpack, msgpack-numpy). It imports nothing of Isaac Sim.

The recorded runs used the RoboDojo workspace's own packages with a newer `websockets` on top: Python 3.11.13, PyTorch 2.7.0+cu128, the workspace's cuRobo submodule (`third_party/curobo`), NumPy 1.26.0, SciPy 1.15.3, transforms3d 0.4.2, Pillow 11.3.0, PyYAML 6.0.2, websockets 14.2, msgpack 1.2.3, msgpack-numpy 0.4.8. One way to build exactly that, without touching the workspace's environment:

```bash
python3.11 -m venv <policy_env>
<policy_env>/bin/python -m pip install 'websockets>=14,<15'
echo "import site; site.addsitedir('<RoboDojo workspace>/.venv/lib/python3.11/site-packages')" \
  > <policy_env>/lib/python3.11/site-packages/zz_robodojo.pth
```

Check the environment (imports, `websockets >= 14`, CUDA):

```bash
bash install.sh --skip-planner-env --skip-codex --policy-env <policy_env>
```

## 2. Planner environment and codex program

```bash
cd XPolicyLab/policy/InnerLoop
bash install.sh [--planner-python /path/to/python3.11]
```

This creates, under `runtime/` (which `deploy.yml` names by relative paths):

- `runtime/planner-env`: a virtual environment with [requirements-planner.txt](requirements-planner.txt): the codex SDK `openai-codex==0.155.1`, NumPy, SciPy, Pillow, OpenCV. These are the versions of the recorded runs.
- `runtime/codex-0.170.0`: the codex program, taken from the PyPI wheel `openai_codex_cli_bin-0.170.0-py3-none-musllinux_1_1_x86_64.whl` (a static Linux x86_64 build; about 190 MB to download, 490 MB unpacked). `install.sh` checks the wheel (sha256 `39ef5c0544b43bfc4faf5cc8673cc6dc8ba90c199fdaf46c27cbb3019dbf0ce0`) and the program `bin/codex` (sha256 `880819aab735adcf16f36cd628940b9f1e652a36c01d10a5d32f83cc84902971`), which is the program of every recorded run with this model.

The SDK brings a codex 0.155.1 program of its own; it is not used. To use environments or a program prepared elsewhere, set `INNERLOOP_AGENT_PYTHON` and `INNERLOOP_CODEX_BIN` for the policy server, or edit `agent_python` and `codex_bin` in `deploy.yml`.

## 3. Model API key

The endpoint and the model's name are in `deploy.yml` (`api_base_url`, `api_model`; README, "Model API access"). The key is given to the policy server when it is started, in one of two ways:

```bash
export INNERLOOP_API_KEY=<key>                      # in the shell that runs eval.sh or setup_eval_policy_server.sh
# or
install -m 600 /dev/null "$HOME/.config/innerloop/api-key" && $EDITOR "$HOME/.config/innerloop/api-key"
export INNERLOOP_API_KEY_FILE="$HOME/.config/innerloop/api-key"
```

Keep a key file outside the checkout. InnerLoop does not copy the key anywhere: the policy server passes the variable on to the planner process, the planner hands it to the codex process, and the Python workspace is started without it. No account login is used or read; for each episode the codex process gets an empty home directory, which is removed when the episode ends.

The planner process needs HTTPS access to the endpoint. `HTTP_PROXY`, `HTTPS_PROXY` and `ALL_PROXY` of the policy server's environment are passed on to it.

## 4. Verification

Run these in order; each one is independent of the next.

```bash
cd XPolicyLab/policy/InnerLoop

# a. both environments and the codex program
bash install.sh --policy-env <policy_env>

# b. the model API: one small request with the planner's own settings (endpoint, model name, request settings)
runtime/planner-env/bin/python check_api.py

# c. the XPolicyLab wiring, without simulator and without model call; must end with "[MAIN] eval finished"
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo <task_name> no-checkpoint arx_x5 joint 0 0 0 <policy_env> <eval_env>
DEBUG_OBS_ENCODED=1 EVAL_ENV_TYPE=debug bash eval.sh RoboDojo <task_name> no-checkpoint arx_x5 joint 0 0 0 <policy_env> <eval_env>

# d. one simulator episode
bash eval.sh RoboDojo <task_name> no-checkpoint arx_x5 joint 0 <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>
```

After (d), `runs/<uuid>/` holds the episode's record: `planner/codex_policy.json` states how the model was reached (`model_access`, the endpoint, the model's name, where the key came from, never the key), `rounds/001/context.md` is the full text the model was given in its first round, and `episode.json` has the token counts and the end reason.

## Running an evaluation

- **One server, one evaluation.** A policy server serves one evaluation and one episode at a time (`eval_batch: false`). Parallel evaluations are separate `eval.sh` runs, each with its own port.
- **Throughput to plan for.** In the 54-episode local verification of version 1.5 (24 at a time) an episode took 10.2 minutes on average, 473 control steps and 1.7 million planner input tokens, of which about 97 % were cache reads (in the 420-episode run of version 1.2: 13 minutes, 541 control steps and 1.7 million input tokens, 97 % cached). At the default concurrency of 3 x 8 x 1 that is about 3 to 4 million input tokens a minute for the endpoint, and about 16 to 20 hours for the 2,100 episodes of one seed.
- **Disk.** An episode's record is about 31 MB in about 900 files. Point `INNERLOOP_RUN_ROOT` (or `run_root`) at a disk with room and inodes for the whole evaluation.
- **Budgets.** An episode ends for the planner at 60 planning rounds, 5,400 seconds or 25 million input tokens, whichever comes first; the control-step limit is the evaluator's. When a budget is spent the policy holds position until the evaluator closes the episode.
- **A busy endpoint.** A request refused with HTTP 429 or 5xx is asked again after 15, 30, 60 and 120 seconds, for up to 600 seconds within a round; the number of such waits is in each round's `round.json`.

## The Python workspace

The model's code runs in a persistent Python process of its own, started by the planner: an environment built from nothing (no proxy variables, no key), a private work directory, limits on memory, file size and open files, and an audit hook that refuses files outside the work directory and the interpreter, subprocesses and sockets. When the kernel lets an unprivileged process create user and network namespaces (`unshare --user --map-root-user --net true` succeeds) the process also has no network device; `sandbox/python_environment.json` in the episode's record says which of the two applied (`"network": "none (user+net namespace)"` or `"host"`).

## Troubleshooting

| Symptom | Where to look |
| --- | --- |
| `the model API key was not found` in `runs/<uuid>/planner.log` | `INNERLOOP_API_KEY` is not set in the policy server's shell, or `api_key_file` does not exist |
| `check_api.py` prints a model-not-found error | `api_model` is not a name the endpoint serves for this key |
| `the codex program ... does not exist` | run `bash install.sh`, or set `INNERLOOP_CODEX_BIN` |
| `policy interpreter ... lacks [...]` | `<policy_env>` is not the policy environment of step 1 |
| `Python workspace preflight failed` | `runtime/planner-env` lacks NumPy, SciPy or Pillow: run `bash install.sh` again |
| The client reports a request timeout | the policy server died: its output and `runs/<uuid>/planner.log` hold the reason |
