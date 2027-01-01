# Gigabrain-Harness: Robot Agentic Any Skill Code

**Contributor:** GigaAI | **Paper:** Not applicable | **arXiv:** Not applicable | **Original code:** RAASC

Evaluation-only language-model agent for RoboDojo's two-arm ARX X5 tasks. A hosted reasoning model (default `gpt-6.3-astra`) writes Python cells against a `robot` object inside the policy server; every motion it asks for becomes `joint` actions that the environment client executes. Objects are segmented by SAM3, which the policy server starts and stops itself. Supported: `bench_name=RoboDojo`, `env_cfg_type=arx_x5`, `action_type=joint`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Place the XPolicyLab checkout at `RoboDojo/XPolicyLab`. The [deployment configuration](deploy.yml) sets `policy_name` to `GigaBrain-Harness`, which tells XPolicyLab to load [model.py](model.py).

Follow RoboDojo's instructions to install RoboDojo, Isaac Sim 5.1, and the benchmark assets, including `Eval_Layout`. The reference setup uses RoboDojo commit `a2bf7a7e` and the December 1, 2026 asset release.

You can specify a Conda environment by name or path. The installer also accepts the path to a Python virtual environment.

```text
bash install.sh <policy_env> [--sam3 [checkpoint_path]] [--weights modelscope|huggingface|none]
```

From the RoboDojo root directory, create a Python 3.11 environment and install the adapter.

```bash
conda create -n raasc python=3.11 -y
cd XPolicyLab/policy/GigaBrain-Harness
bash install.sh raasc --sam3 --weights modelscope
```

[install.sh](install.sh) installs XPolicyLab in editable mode, then installs the packages listed in [requirements.txt](requirements.txt).

With `--sam3`, the script installs SAM 3 from `RLinf/sam3` at commit `c1f6b1e`. It also installs `timm` 1.0.30, `einops`, `pycocotools`, and `psutil`.

The installer pins NumPy to 1.26.4 and uses the CUDA 12.8 builds of PyTorch 2.7.0 and `torchvision` 0.22.0. The reference setup requires NVIDIA driver version 570 or later.

`TORCH_INDEX_URL` selects a PyTorch package index. `SAM3_SOURCE` accepts a pip-compatible source URL or a local checkout of the same commit.

## Data Processing

Unsupported. This is an eval-only adapter: `process_data.sh` is omitted, and no dataset is converted or read.

## Training

Unsupported. `train.sh` is omitted. There is no trained checkpoint and no training release to schedule: actions are produced at evaluation time by the model API. `ckpt_name` is accepted and ignored (e.g. `no-checkpoint`).

## Model Assets

SAM3 weights (3.4 GB) go to `checkpoints/sam3.pt`; `install.sh --sam3` downloads them:

- `--weights huggingface` (default): the gated repository `facebook/sam3`; accept its terms, then set `HF_TOKEN` or run `hf auth login`.
- `--weights modelscope`: `facebook/sam3` on ModelScope, no token.
- `--weights none`: place the file yourself (or set `sam3_checkpoint`).

## Configuration

Copy [gigabrain_raasc.env.example](gigabrain_raasc.env.example) to `gigabrain_raasc.env` next to `model.py`. Set `OPENAI_API_KEY` in that file and restrict its permissions with `chmod 600 gigabrain_raasc.env`. Git ignores this local file. You can point `GIGABRAIN_RAASC_ENV_FILE` at a different file.

The existing `GIGABRAIN_RAASC_*` settings and client message fields are unchanged. Values from the process environment take precedence over the file. The policy keeps the API key read from the file in memory.

| `deploy.yml` key | Default | Meaning |
| --- | --- | --- |
| `api` | `responses` | `responses`, `openai` (Chat Completions) or `anthropic` |
| `model` / `reasoning_effort` | `gpt-6.3-astra` / `xhigh` | model and reasoning effort |
| `api_key_env` / `api_key_file` | `OPENAI_API_KEY` / empty | where the key comes from |
| `loop_profile` | `unbounded` | no reply limit; a request carries the start pictures and the newest ones, at most 50, cut to half when full (`recall_pictures` brings a left-out one back) |
| `budget_s` | 5400 | wall-clock budget of one episode |
| `sam3_url` | `""` | `""` = the policy server starts its own SAM3 on the policy GPU; a URL = a running service; `none` = no perception |
| `require_perception` | `true` | an episode without perception ends with an error |
| `result_dir` | `results` | per-episode records (`GIGABRAIN_RAASC_RESULT_DIR` overrides) |

Every key can be overridden per run by an environment variable `GIGABRAIN_RAASC_<NAME>`.

## Evaluation

Run the evaluation commands from the adapter directory. If you are in the RoboDojo root directory, run the following command first.

```bash
cd XPolicyLab/policy/GigaBrain-Harness
```

[eval.sh](eval.sh) takes ten positional arguments in the standard XPolicyLab order.

```text
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env_conda_env>
```

This example runs SAM 3 on GPU 0 in the `raasc` environment and the simulator on GPU 1 in a Conda environment named `robodojo`. If your simulator uses a different Conda environment, replace the last argument with its name.

```bash
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls no-checkpoint arx_x5 joint 0 0 1 raasc robodojo
```

```bash
# Offline check with the XPolicyLab debug client
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls no-checkpoint arx_x5 joint 0 0 0 raasc raasc
```

In simulation the policy GPU runs SAM3 and the model runs behind the API. Debug mode returns stationary actions without invoking either service. For split-machine deployment use `setup_eval_policy_server.sh` / `setup_eval_env_client.sh` as in the [Deployment Flow](../../README.md#-deployment-flow).

## Compliance with the Agent Track Rules

Checked section by section against the [RoboDojo Agent Track Rules](https://robodojo-benchmark.com/leaderboard/agent-rule) as published on 2026-12-08. Every constant, with its source and why it is allowed, is in [THRESHOLDS.md](THRESHOLDS.md).

1. **Official Task Specification.** The only task-conditioned text the model receives is the official Detail Description (`extra_info.detailed_instruction`, `RAASC/core/observation.py`); the task name is removed from the observation before anything reaches the model, and the seed and layout never reach the model or its cells (all three only name the records folder). The system prompts (`prompts/robodojo/basics.md`, `interface.md`) are identical for every task and name no task, object set, scene or score. No checker code, evaluator internal, reward formula or checker threshold is given to the model or used to write the prompts.
2. **Permitted Information.** At run time the policy uses the Detail Description, the current episode's RGB images, the arms' joint and gripper state, all from the official interface, and the number of actions it has executed, which `deploy.py` counts itself; the evaluator's step counter and step limit are never read. Robot, camera and table geometry come from RoboDojo's published robot and scene configuration, which is the same for every task (camera parameters are permitted runtime information). General components: a hosted language model through its API and SAM3 for segmentation. No demonstration data, simulator ground truth, simulator depth or segmentation, or hidden scene state is used.
3. **No Iterative Optimization from Layout Rollout Feedback.** One frozen system (the same prompts, code, model and `deploy.yml`) serves every task, seed and layout; nothing in it is switched per task. No constant was tuned on rollout scores, failures or logs (THRESHOLDS.md gives the derivation of each). Every episode starts from the same state with a new conversation, a new cell namespace and a new records folder; records are written but never read by the policy, so no episode influences another.
4. **General Skill Library, Harness, VLA, and VLM Use.** The tools in `RAASC/calls` (perception, measurement, motion, grasping, collision checks) are task-agnostic. No code path, prompt, tool, setting or checkpoint is selected by task name, task ID, seed, layout or object identity: these values are used only to name the records folder. There is no pre-written workflow, waypoint set, trajectory or per-task script; the model writes its plan and cells during the episode.
5. **Open Development and Evaluation Logs.** Each episode writes its full record under `result_dir`: the prompts, every model reply, each cell with its output, the actions sent and the events. These records hold no simulator ground truth or evaluator state, and no episode reads them.
6. **Observation and Execution Boundaries.** Actions are joint targets sent through the official `take_action`, each consuming one step of the official budget. While the model is thinking the policy answers `wait` and no action is taken. The policy never resets the environment, extends the budget or changes the scene, evaluator or checker. When the agent finishes early, `deploy.py` simply returns and RoboDojo's own closing check judges the final scene; the policy never reads or writes the evaluator's success flags. The model's cells run in a sandbox (`RAASC/cells/guard.py`) without `os`, `sys`, `subprocess`, sockets or file access outside the episode's workspace, so they cannot reach simulator or checker internals.
7. **Submission and Disclosure Requirements.** Model API: an OpenAI-compatible Responses endpoint, model `gpt-6.3-astra`, `reasoning_effort` `xhigh`, streaming (`deploy.yml`); the provider does not offer a pinned model version, so the model identifier and every request are recorded per episode. Perception: SAM3 (RLinf/sam3 at c1f6b1e, weights `facebook/sam3`). Source code, configuration, dependencies (`requirements.txt`, `install.sh`) and run instructions are in this directory.
8. **Leaderboard Display and Official Endorsement / 9. Protocol Updates.** Decisions of the RoboDojo Committee; this section will be revised if the rules change.

## Notes

- `deploy.py` keeps its own episode loop: `get_action` may answer `wait` while the model is thinking (the simulation stands still), an empty answer ends the episode, and the verdict (steps only: no success flag or score) is sent back with `trial_end`. Batched evaluation is not supported (`eval_batch: false`).
- `setup_eval_policy_server.sh` also accepts a virtualenv directory as `<policy_env>`.

## Citation

If you use GigaBrain-Harness in your research, please cite the software.

```bibtex
@misc{gigaai2027gigabrainharness,
  author       = {{GigaBrain Team}},
  title        = {{Gigabrain-Harness: Robot Agentic Any Skill Code}},
  year         = {2027},
  note         = {{RAASC} policy for {RoboDojo} in {XPolicyLab} (\texttt{policy/GigaBrain-Harness})},
  url          = {https://github.com/XPolicyLab/XPolicyLab/tree/main/policy/GigaBrain-Harness}
}
```

## Acknowledgements

[XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) · [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo) · [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim) · [RPent](https://github.com/RLinf/RPent) · [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) · [HexaShell](https://github.com/HexaFuture/HexaShell) · [OpenAI Codex CLI](https://github.com/openai/codex) · [SAM 3](https://github.com/facebookresearch/sam3)

## License

GigaBrain-Harness is licensed under the [Apache License 2.0](LICENSE).
See [NOTICE](NOTICE) for attribution and the MIT license covering the bundled
[ARX X5 robot description and meshes](RAASC/assets/x5/).
