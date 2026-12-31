# claude_code_harness_robodojo_llm

**Contributor:** XPolicyLab | **Paper:** Not applicable | **arXiv:** Not applicable | **Original code:** this directory

A language model controls the robot through a few MCP tools, with [Claude Code](https://code.claude.com/docs/en/overview) as its agent loop. It supports both **Claude subscription login** (`auth: subscription`) and **Anthropic Messages API keys** (`auth: api_key`, including compatible relays via `api_base` / `ANTHROPIC_BASE_URL`). It plans its own trajectories from RGB images and robot state. The policy is evaluation-only: there are no weights to download and nothing is trained. It targets RoboDojo with `arx_x5`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

```text
RoboDojo evaluation client                                               Claude Code
eval_one_episode(TASK_ENV, model_client)
  deploy.py          gets the case from the policy server
  agent.py           runs one Claude Code episode ─────────────────────► mcp__robot__get_doc,
  mcp_server.py      bridges local HTTP MCP calls to main thread         get_robot_description,
  tools.py           runs tool calls on TASK_ENV ◄────────────────────── get_obs, take_action, finish,
                                                                         run_shell, view_image
  deploy.py          holds still to the last step
```

Claude Code decides itself when it observes and acts, so `deploy.py` differs from [demo_policy](../demo_policy/deploy.py). The harness runs inside the evaluation client, with Claude Code as a child process connected to an in-process loopback MCP server (`127.0.0.1`). The policy server validates settings and serves the case metadata; it serves no actions.

## Installation

| Where | What |
| --- | --- |
| Policy environment | XPolicyLab, installed by `install.sh`. No GPU is used. |
| Evaluation environment | RoboDojo's own. `claude_code_harness_robodojo_llm` uses Python stdlib only on top of XPolicyLab. |
| Machine of the evaluation client | The Claude Code CLI (`claude`), and either a Claude subscription login (`claude auth login` / `claude setup-token`) or an API key (`ANTHROPIC_API_KEY`). The [shell](#a-shell-for-calculations), on by default, requires Linux with user namespaces, `bwrap` (bubblewrap), `prlimit` and `taskset` (util-linux) and the Python that `install.sh` sets up. |

```bash
cd XPolicyLab/policy/claude_code_harness_robodojo_llm
npm install -g @anthropic-ai/claude-code   # tested with 2.1.358
claude auth login                          # or set ANTHROPIC_API_KEY with auth: api_key
conda create -y -n claude_code_harness python=3.11 && conda activate claude_code_harness
bash install.sh
```

## Data Processing

Not applicable. The policy uses no dataset, so there is no `process_data.sh`.

## Training

Not applicable. Nothing is trained, so there is no `train.sh` and no training release to wait for.

## Evaluation

```bash
cd XPolicyLab/policy/claude_code_harness_robodojo_llm
bash eval.sh <bench_name> <task_name> <model> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>
```

The third argument, `ckpt_name` elsewhere, is the model name passed to Claude Code (`--model`) unless `model` in `deploy.yml` overrides it. Claude Code chooses between joint and end-effector targets per call, so `action_type` only constrains the debug client:

```bash
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls claude-opus-5-5 arx_x5 ee 0 0 0 claude_code_harness RoboDojo
```

Then run in RoboDojo from its root directory:

```bash
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/claude_code_harness_robodojo_llm --task stack_bowls \
  --ckpt claude-opus-5-5 --policy-env claude_code_harness --action-type ee --seed 0 --eval-num 1
```

- **Time.** `time_limit_s` in `deploy.yml` limits the model's own time per episode, from the moment Claude Code gets the task. Its thinking, the delays of its API and the commands of its shell count. The simulation, the other tools and the waits of `retry_wait_s` do not. The instructions tell the model the limit. The results of `get_obs`, `take_action`, `view_image` and `run_shell` show it the time used and remaining as `agent_time_s`. A busy machine makes commands slower, so do not run more episodes at once than its processors can serve.
- **Early finish.** When Claude Code calls `finish`, stops on its own, hits the context limit, or runs out of time, the robot holds still for the remaining steps and RoboDojo scores the episode as usual. Grippers keep their last commanded targets.
- **Failures.** On transient errors (such as 429 or 5xx), the runner resumes the same Claude Code session (`--resume <session_id>`) up to `retries` times, waiting `retry_wait_s` seconds between attempts. After retries are exhausted, or on fatal API/auth/CLI failures (or a refusal before step 1), the episode raises `ClaudeFailed` (`ConnectionError`) and exits with status 1 so RoboDojo does not score it.
- **One environment.** Keep `eval_batch: false`.

## Configuration

[deploy.yml](deploy.yml) holds every setting with its value. [CONFIGURATION.md](CONFIGURATION.md) lists them all with the launch arguments, explains the defaults for effort, compaction, retries, sampling and time, and says what to report with a result. The evaluation client reads its local copy because it spawns Claude Code and holds the credentials; the policy server validates its copy before the simulator starts.

### Claude Code and model access

`auth` in `deploy.yml` selects one of two modes:

| `auth` | Settings | Before the run |
| --- | --- | --- |
| `subscription` | `auth_file`, by default `$CLAUDE_CONFIG_DIR/.credentials.json` (`~/.claude/.credentials.json`), or `CLAUDE_CODE_OAUTH_TOKEN` when `auth_file` is `null` | `claude auth login` (Linux file store) or `claude setup-token` + `export CLAUDE_CODE_OAUTH_TOKEN=...` (macOS Keychain / headless servers) |
| `api_key` | `api_base` (optional; falls back to `ANTHROPIC_BASE_URL` or Anthropic's default) and `api_key_env` | `export ANTHROPIC_API_KEY=...` |

- **Isolation in both modes.** Every episode runs in a fresh temporary `HOME`, `CLAUDE_CONFIG_DIR`, and empty working directory, with `--tools ""`, `--disable-slash-commands`, `--strict-mcp-config`, `--permission-mode dontAsk`, `--permission-prompts none`, and a per-episode loopback MCP server (`mcp__robot__*`) protected with a random bearer token.
  - `auth: api_key` launches with `--bare`, stripping hooks, plugins, `CLAUDE.md`, auto-memory, OAuth/keychain reads, and environment reminders. Ambient `CLAUDE_CODE_OAUTH_TOKEN` is cleared.
  - `auth: subscription` launches with `--setting-sources ""` (since `--bare` disables OAuth and `--safe-mode` disables `--mcp-config`), isolating user/project/local settings and `CLAUDE.md` inside private `HOME`/`CLAUDE_CONFIG_DIR` while keeping OAuth and the `robot` MCP server active. When using `auth_file`, the credentials file is **symlinked** (not copied) into the private `CLAUDE_CONFIG_DIR/.credentials.json` so token refreshes update the operator's own login file. Ambient `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_BASE_URL`, and `CLAUDE_CODE_SIMPLE` are cleared. Note that without `--bare`, Claude Code still prepends brief `<system-reminder>` environment/date notes to the initial user message.
- **Secrets.** API keys and OAuth tokens are read only from environment variables or `auth_file` and are never written to command lines, setup files, or episode records.
- **Compaction.** `auto_compact_tokens`, by default `512000` and at least `100000`, is passed as `--autocompact <tokens>`. `null` sets `DISABLE_AUTO_COMPACT=1`.
- **Output limit.** `max_output_tokens`, by default `128000`, is passed as `CLAUDE_CODE_MAX_OUTPUT_TOKENS`. For a model with a context window below 640,000 tokens, lower both values. See [Compaction](CONFIGURATION.md#compaction).

### A shell for calculations

With `shell: true` in `deploy.yml`, the MCP server exposes an additional `run_shell` tool backed by Linux bubblewrap (`bwrap`) via [shell.py](shell.py). Built-in Claude Code tools remain disabled (`--tools ""`). Each command starts in a folder of the model's own, the only place where it can write, with `/usr` and `shell_python` mounted read-only, minimal `/etc` (`alternatives`, `bash.bashrc`, `ld.so.cache`), `--unshare-all` (no network including `127.0.0.1`, isolated PID namespace), and `--clearenv` (no API key or OAuth token). Before Claude Code starts, `shell.check` verifies that Python has the packages below and that none of the sandbox boundaries (including `auth_file`, `api_key_env`, and `CLAUDE_CODE_OAUTH_TOKEN`) can be read; otherwise the run stops without a score. `bwrap --unshare-all --ro-bind / / true` shows whether the machine allows the sandbox. Containers and Ubuntu 24.04 often forbid it by default. Set `shell: false` to run without the tool. Results are only comparable if `shell`, `shell_image_history` and the packages are the same.

**The model's folder.** Commands start in a folder, `/work` in the sandbox, that is new for each episode. At first it holds `images/` and what the check of the sandbox left, such as Matplotlib's font cache. The model can keep scripts there and use them again, and save pictures such as an enlarged part of a camera image. The tool `view_image` shows it such a picture. The harness reads that file outside the sandbox, so it follows no link and opens nothing outside the folder.

| In `images/` | Content |
| --- | --- |
| `cam_head.jpg` | The last image that the model received from this camera, unchanged. |
| `state.json` | The control step, its time in seconds of the episode, and the robot state of the last `get_obs` or `take_action`. `image_steps` in it gives the control step of each camera's last image, which can be an earlier one. |
| `step0120_cam_head.jpg`, `step0120_state.json` | The same as received at control step 120. Only with `shell_image_history: true`, the default. |

The names count control steps, because the simulation stands still while the model thinks. Only what the model asked for is there. A camera has no image for a step at which `get_obs` did not name it.

`shell_folder_mb` limits what the model may keep, the images not counted. Above it, every tool except `run_shell` and `finish` answers that files have to be deleted, and nothing moves. No single file can grow beyond the limit. The total is only checked when one of these tools is called, so a running command can fill the disk with the machine's temporary files until then. At the end the model's files go into the [record](#records) as `scratch/`, the smallest first and up to the same limit.

`shell_cpus` sets on how many processors the commands run, 4 by default. They are chosen at random for each episode. This keeps ordinary programs, also those with many processes, from taking the whole machine. It is not a barrier, because a program can ask the system for other processors.

The model can import the standard library and nine packages. [shell_requirements.txt](shell_requirements.txt) lists them with the packages they need themselves, each with its version. To change the list, edit this file, run `install.sh` again and adapt `SHELL` in [tools.py](tools.py), which names the packages to the model.

| Package | Import | For |
| --- | --- | --- |
| NumPy | `numpy` | arrays and linear algebra |
| SciPy | `scipy` | rotations, optimisation, filters |
| OpenCV | `cv2` | image processing and camera geometry |
| Pillow | `PIL` | reading and drawing on images |
| scikit-image | `skimage` | segmentation and measuring of regions |
| scikit-learn | `sklearn` | clustering and fitting |
| Shapely | `shapely` | overlap and distance of outlines |
| Matplotlib | `matplotlib` | plots, saved as pictures |
| transforms3d | `transforms3d` | conversions between rotations |

`install.sh` creates that Python from `/usr/bin/python3` in `.venv` of this folder. It takes about 550 MB. Run it on the machine of the evaluation client too, in an environment of the policy and not in RoboDojo's, and not while an evaluation uses the folder. If the system's Python has another version, name one that fits: `SHELL_PYTHON=/path/to/python3 bash install.sh`. The sandbox can then read its whole installation. `uv` works without any environment:

```bash
uv venv --clear --python /usr/bin/python3 .venv   # or --python 3.12
uv pip install --python .venv/bin/python -r shell_requirements.txt
```

It has to be Python 3.10 to 3.12. All of its files can be read in the sandbox, so do not point `shell_python` to RoboDojo's.

## Notes

### Tools

Exposed via MCP server `robot` (`mcp__robot__<name>`):

| Tool | Purpose |
| --- | --- |
| `get_doc()` | Environment document: task, control rate, step budget, state/camera/action schemas, mounts. |
| `get_robot_description()` | Robot parts, URDF joints/origins/axes/limits, fingertips, camera mounts, intrinsics/extrinsics, and control mapping. |
| `get_obs(cameras)` | RGB JPEG images (as MCP `image` blocks) + state + step counts. Does not advance simulation. |
| `take_action(waypoints, get_obs)` | Executes up to `max_waypoints` / `max_steps_per_call`, interpolating evenly to each waypoint across its `steps`, with arrival diagnostics and optional post-action images. |
| `finish(status, summary)` | Ends the episode with `done` or `give_up`. |
| `view_image(path)` | Only present when `shell: true`; shows a picture from the [model's folder](#a-shell-for-calculations), scaled down to `view_image_pixels`. Does not advance simulation. |
| `run_shell(command, timeout_s)` | Only present when `shell: true`; runs calculation commands, also on the images received, in a network-disabled `bwrap` sandbox that can write to the model's folder only. A command is stopped after `timeout_s`, 30 s by default and 120 s at most, and other tools wait until it ends. Each of its two output streams is cut to 32,000 bytes by leaving out the middle. |

### Records

Each episode writes a folder under `record_dir` (default `claude/` next to RoboDojo's results):

| File | Content |
| --- | --- |
| `transcript.md` | Readable log of thinking/messages, tool calls, shell commands/outputs, and images. |
| `report.json` | Case metadata, settings, Claude Code version, model, stop reason, tokens, cost, steps, and timings. |
| `calls.jsonl`, `NNN_*.jpg`, `001_get_doc.md` | Every robot tool call with its result and the JPEG images Claude Code received. |
| `claude_messages.jsonl`, `rollout-*.jsonl` | Every `stream-json` line from Claude Code and Claude Code's session JSONL copy. |
| `claude_setup.json`, `claude_stderr.log` | Redacted launch setup (auth mode/source, command, allowed tools) and stderr log. |
| `scratch/` | Only when `shell: true`: the files that the model left in its folder at the end, without links, unreadable files and `images/`. If they could not be copied, `scratch_error` in the report says why. |

### Tests

```bash
python -m unittest tests.test_claude_code_harness_robodojo_llm
```
