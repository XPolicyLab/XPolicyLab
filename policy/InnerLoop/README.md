# InnerLoop

**Contributor:** SCALABOT.InnerLoop | **Paper:** — | **arXiv:** — | **Original code:** [InnerLoop](https://github.com/XPolicyLab/XPolicyLab/tree/main/policy/InnerLoop)

InnerLoop is an API-driven Agent adapter for RoboDojo (`arx_x5`, joint control, RGB observations). A language model plans in rounds: it reads the evaluator's instruction and official task description, the three camera images and the robot state, measures the scene with its own Python code in a local workspace, and moves the arms from that code or by submitting action groups. A fixed layer of code keeps one state of the robot, of the things the model has registered and of what the hands hold, checks every motion against it before execution and reports what the grippers felt afterwards. The same prompt, tools and code serve every task.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

InnerLoop needs three things: a policy environment with a GPU (PyTorch, cuRobo and XPolicyLab's own dependencies), a planner environment with the codex program, and a model API key. No model weights are downloaded for the policy.

```bash
cd XPolicyLab/policy/InnerLoop
bash install.sh --policy-env <policy_env>      # creates runtime/planner-env and runtime/codex-0.170.0, checks <policy_env>
export INNERLOOP_API_KEY=<key>                 # see "Model API access"; the key is never written to a file by InnerLoop
```

[INSTALLATION.md](INSTALLATION.md) has the complete sequence: the two Python environments, the codex program and its hashes, the key, and the checks to run before an evaluation (`check_api.py` sends one small request with the planner's own settings).

## Data Processing

Not applicable. This eval-only adapter consumes the evaluator's observations directly; it has no demonstration dataset and no conversion stage (`process_data.sh` is absent).

## Training

Not applicable. InnerLoop has no learned policy checkpoint and no training stage (`train.sh` is absent). The planning model is a hosted API model; the motion layer is cuRobo.

## Evaluation

Supported: `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`, one environment per policy server (`eval_batch: false`). The official default observation of `arx_x5` is enough (three RGB cameras, joint states, end-effector poses); nothing has to be switched on in the evaluator. When an observation carries no camera matrices, the policy computes them from the robot's own state and the published camera configuration (`innerloop/base/calibration.py`).

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>

# Example: seed 0, policy server on GPU 0, simulator on GPU 1 (<task_name> is any RoboDojo task)
bash eval.sh RoboDojo <task_name> no-checkpoint arx_x5 joint 0 0 1 <policy_env> <eval_env>

# Offline wiring check: no simulator, no model call
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo <task_name> no-checkpoint arx_x5 joint 0 0 0 <policy_env> <eval_env>
```

`ckpt_name` only labels the results. `<policy_env>` is an environment directory (with `bin/python`) or a Python binary; `<eval_env>` is the evaluator's environment (a directory, a Python binary or a Conda name). For split-machine deployment use `setup_eval_policy_server.sh` and `setup_eval_env_client.sh` as described in the shared [Deployment Flow](../../README.md#-deployment-flow); the API key is needed on the policy side only.

One policy server serves one evaluation and one episode at a time; parallel evaluations use separate servers. Every episode starts its own planner process, its own Python workspace and its own codex process, and ends them with the episode.

## Model Assets

No learned checkpoint is required.

### Model API access

The planner reaches its model through an endpoint that speaks the OpenAI Responses API. The endpoint and the model are settings of [deploy.yml](deploy.yml); the key is supplied at run time and is not part of this repository.

| Parameter | Value |
| --- | --- |
| Provider | Astorie AI API gateway (`www.astorieai.com`), an endpoint that speaks the OpenAI Responses API |
| Base URL (`api_base_url`) | `https://www.astorieai.com/v1` |
| Request | `POST https://www.astorieai.com/v1/responses`, streaming (SSE), `Authorization: Bearer <key>` |
| Model identifier sent (`api_model`) | `gpt-6.2-astra` |
| Model whose request settings apply (`model`) | `gpt-6.2-astra` |
| Version | `gpt-6.2-astra` as the endpoint serves it; the endpoint reports this identifier and no dated snapshot (checked 2026-12-02) |
| Reasoning effort | `high` for planning rounds; `low` for a checkpoint review by the API model |
| Other request settings | `text.verbosity: low`, `tool_choice: auto`, `parallel_tool_calls: false`, `store: false`, `include: ["reasoning.encrypted_content"]`, `reasoning.context: all_turns`, a `prompt_cache_key` per conversation; no temperature, top-p or output-token limit is set |
| Images | three RGB camera images per planning round (640 x 480 JPEG), plus images the model asks to view |
| Key | environment variable `INNERLOOP_API_KEY` of the policy server (`api_key_env`), or a file named by `api_key_file` |

The key for the official evaluation is not published: the contributor hands it to the evaluation committee directly. Questions about it can be raised on the pull request.

Minimal connectivity check (replace the key):

```bash
curl --fail-with-body -sS -N --max-time 180 https://www.astorieai.com/v1/responses \
  -H "Authorization: Bearer $INNERLOOP_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "gpt-6.2-astra", "input": [{"role": "user", "content": [{"type": "input_text", "text": "Reply with exactly OK."}]}], "stream": true, "store": false}'
```

The requests are built by the codex program (below), which is the same for every task. The request settings above are those codex 0.170.0 uses for `gpt-6.2-astra`; when the endpoint knows the model by another name (`api_model`), the planner gives codex a copy of that model's settings under the endpoint's name, so the settings do not change with the name. The key is read from the variable or the file when an episode starts and is handed to the codex process only. It is not written to any setting, record or log, and the Python workspace in which the model's code runs is started with an environment that does not contain it.

### The codex program

The planner drives its model through the open-source codex program (Apache-2.0), used only as the client that sends requests and carries the model's tool calls to the planner's own four tools. All of codex's own tools are switched off (shell, file editing, web search, apps, plugins, memories and the rest; the list is `DISABLED_FEATURES` in `innerloop/planner/codex.py`), the working directory is read-only, and every approval is denied.

| Part | Version | Where it comes from |
| --- | --- | --- |
| codex program | 0.170.0, `bin/codex` sha256 `880819aab735adcf16f36cd628940b9f1e652a36c01d10a5d32f83cc84902971` | PyPI `openai-codex-cli-bin==0.170.0` (`musllinux_1_1_x86_64` wheel, sha256 `39ef5c0544b43bfc4faf5cc8673cc6dc8ba90c199fdaf46c27cbb3019dbf0ce0`); `install.sh` fetches and checks it |
| codex SDK | `openai-codex==0.155.1` | PyPI, in `runtime/planner-env` |

With an API key no account login is read: for each episode the planner gives codex an empty home directory of its own and removes it when the episode ends.

### Checkpoint reviewer

When the model submits two action groups with a visual checkpoint between them, a reviewer looks at the three images taken after the first group and answers whether the outcome the model wrote down is visible. It only approves or rejects the pending group, and it reads the three current images and the sentence the model wrote in this episode, nothing else.

With the default `checkpoint_reviewer: judge`, the reviewer is a local vision model served at `judge_url` when one answers there; when none answers, the API model is asked instead, once at low effort without tools. The service is not part of this adapter (our own runs used Qwen3-VL-8B-Instruct), so an evaluation that starts none has every review done by the API model. `checkpoint_reviewer: codex` asks the API model always.

## Configuration

`policy_name: InnerLoop` matches the directory. Settings are read from [deploy.yml](deploy.yml), then from `INNERLOOP_*` environment variables of the policy server.

| Setting | Default | Purpose |
| --- | --- | --- |
| `model`, `reasoning_effort` | `gpt-6.2-astra`, `high` | The planning model and its reasoning effort |
| `model_access` | `api` | `api`: endpoint and key. `account`: a codex login in `codex_home` (how earlier versions were run) |
| `api_base_url`, `api_model`, `api_key_env`, `api_key_file` | see "Model API access" | The endpoint, its name for the model, and where the key is read from |
| `codex_bin`, `agent_python` | `runtime/codex-0.170.0/bin/codex`, `runtime/planner-env/bin/python` | What `install.sh` prepares; relative paths are relative to this directory |
| `max_plans` | 60 | Planning rounds per episode |
| `wall_seconds` | 5400 | Wall-clock budget of an episode |
| `turn_seconds` | 900 | Time for one planning round |
| `max_input_tokens` | 8,000,000 | Planner input tokens per episode, cached tokens included |
| `conversation_rounds`, `conversation_context_share` | 12, 0.6 | When the planner's conversation is restarted from its own memory and round summaries |
| `code_motion` | `true` | The model's code may execute an action group and read the result within a round |
| `checkpoint_reviewer`, `judge_url`, `checkpoint_effort`, `checkpoint_seconds` | `judge`, `http://127.0.0.1:8116`, `low`, 60 | See "Checkpoint reviewer" |
| `run_root` | `runs` | Episode records: `runs/<uuid>/` under this directory, or exactly `INNERLOOP_EPISODE_DIR` |

The control-step limit of an episode is the evaluator's; the policy never extends it.

## Notes

**Task text.** About the task, the model reads two texts and nothing else: the instruction and the official task description, both taken word for word from the evaluator's observation (`obs["instruction"]`, `obs["extra_info"]["detailed_instruction"]`; `innerloop/base/task_text.py`). No text about any task is stored in this adapter and nothing is selected by task name, seed, layout or object. [docs/agent_submission.md](docs/agent_submission.md) goes through the Agent Track Rules one by one, lists the tools and the workspace functions, describes how a round's context is assembled, and states what has to be disclosed about the development history.

**`deploy.py` differs from `demo_policy` in three ways.** While the planner is still thinking, `get_action` answers `{"innerloop": "wait"}` and `deploy.py` asks again without stepping the simulator, so the client's request timeout holds; actions consume steps as usual. Every observation carries the episode's control-step limit under `additional_info["innerloop"]`, read from the environment object; nothing else is read from that object. `trial_end` is sent without any result; the policy never reads a score or a success flag.

**Processes of one episode.** The policy server (`setup_policy_server.py` with `model.py`) validates observations and runs the episode loop and the cuRobo motion layer. The planner (`python -m innerloop.planner.agent`, in `runtime/planner-env`) runs the model's rounds and serves its tools. The Python workspace is a subprocess of the planner without network (a user and network namespace when the kernel allows it), with resource limits and an audit hook that keeps file access inside its work directory.

**Licenses.** The adapter is under the Apache License 2.0 (`LICENSE`). Third-party code, its licenses and the origin of every file are listed in [third_party/NOTICE.md](third_party/NOTICE.md).

**Records.** Each episode leaves a folder with the observations the model was given, each round's full context (`rounds/NNN/context.md`), the model's code and its output, every executed control step, token usage and the planner's settings (`planner/codex_policy.json`). The official result is written by the evaluator only.

```text
InnerLoop/
├── README.md, INSTALLATION.md, LICENSE, requirements-planner.txt
├── model.py, deploy.py, deploy.yml, __init__.py, install.sh, eval.sh, setup_eval_*.sh, check_api.py
├── innerloop/base/          # episode loop, action protocol, observation whitelist, motion layer, records
│   ├── assets/              # the prompt and the documents the model reads (the same for every task)
│   ├── controller/          # cuRobo planning, collision checks, execution, robot calibration
│   └── workspace/           # the Python modules and reference documents of the model's workspace
├── innerloop/planner/       # rounds, the four tools, conversation and memory, the Python workspace, codex
├── docs/                    # notes for the Agent Track review, development log
└── third_party/             # licenses and the file-by-file notice
```
