# claude_code_harness_robodojo_llm

**Contributor:** XPolicyLab | **Paper:** Not applicable | **arXiv:** Not applicable | **Original code:** this directory

A language model controls the robot through five MCP tools, with [Claude Code](https://code.claude.com/docs/en/overview) as its agent loop. It supports both **Claude subscription login** (`auth: subscription`) and **Anthropic Messages API keys** (`auth: api_key`, including compatible relays via `api_base` / `ANTHROPIC_BASE_URL`). It plans its own trajectories from RGB images and robot state. The policy is evaluation-only: there are no weights to download and nothing is trained. It targets RoboDojo with `arx_x5`.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

```text
RoboDojo evaluation client                                               Claude Code
eval_one_episode(TASK_ENV, model_client)
  deploy.py          gets the case from the policy server
  agent.py           runs one Claude Code episode ─────────────────────► mcp__robot__get_doc,
  mcp_server.py      bridges local HTTP MCP calls to main thread         get_robot_description,
  tools.py           runs tool calls on TASK_ENV ◄────────────────────── get_obs, take_action, finish
  deploy.py          holds still to the last step
```

Claude Code decides itself when it observes and acts, so `deploy.py` differs from [demo_policy](../demo_policy/deploy.py). The harness runs inside the evaluation client, with Claude Code as a child process connected to an in-process loopback MCP server (`127.0.0.1`). The policy server validates settings and serves the case metadata; it serves no actions.

## Installation

| Where | What |
| --- | --- |
| Policy environment | XPolicyLab, installed by `install.sh`. No GPU is used. |
| Evaluation environment | RoboDojo's own. `claude_code_harness_robodojo_llm` uses Python stdlib only on top of XPolicyLab. |
| Machine of the evaluation client | The Claude Code CLI (`claude`), and either a Claude subscription login (`claude auth login` / `claude setup-token`) or an API key (`ANTHROPIC_API_KEY`). The optional [shell](#a-shell-for-calculations) requires Linux `bwrap` (bubblewrap) and a Python 3 with NumPy. |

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

- **Time.** `time_limit_s` in `deploy.yml` limits Claude Code's own time per episode. Robot tool calls (and thus simulation) do not count.
- **Early finish.** When Claude Code calls `finish`, stops on its own, hits the context limit, or runs out of time, the robot holds still for the remaining steps and RoboDojo scores the episode as usual. Grippers keep their last commanded targets.
- **Failures.** On transient errors (such as 429 or 5xx), the runner resumes the same Claude Code session (`--resume <session_id>`) up to `retries` times, waiting `retry_wait_s` seconds between attempts. After retries are exhausted, or on fatal API/auth/CLI failures (or a refusal before step 1), the episode raises `ClaudeFailed` (`ConnectionError`) and exits with status 1 so RoboDojo does not score it.
- **One environment.** Keep `eval_batch: false`.

## Configuration

[deploy.yml](deploy.yml) documents every setting. The evaluation client reads its local copy because it spawns Claude Code and holds the credentials; the policy server validates its copy before the simulator starts.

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
- **Compaction.** `auto_compact_tokens: null` sets `DISABLE_AUTO_COMPACT=1`. Setting an integer >= `100000` passes `--autocompact <tokens>`.

### A shell for calculations

With `shell: true` in `deploy.yml`, the MCP server exposes an additional `run_shell` tool backed by Linux bubblewrap (`bwrap`) via [shell.py](shell.py). Built-in Claude Code tools remain disabled (`--tools ""`). Each command runs in an empty read-only directory with `/usr` and `shell_python` mounted read-only, minimal `/etc` (`alternatives`, `bash.bashrc`, `ld.so.cache`), `--unshare-all` (no network including `127.0.0.1`, isolated PID namespace), and `--clearenv` (no API key or OAuth token). Before Claude Code starts, `shell.check` verifies NumPy works and that none of the sandbox boundaries (including `auth_file`, `api_key_env`, and `CLAUDE_CODE_OAUTH_TOKEN`) can be read; otherwise the run stops without a score.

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
| `run_shell(command, timeout_s)` | Only present when `shell: true`; runs calculation commands in a read-only, network-disabled `bwrap` sandbox. |

### Records

Each episode writes a folder under `record_dir` (default `claude/` next to RoboDojo's results):

| File | Content |
| --- | --- |
| `transcript.md` | Readable log of thinking/messages, tool calls, shell commands/outputs, and images. |
| `report.json` | Case metadata, settings, Claude Code version, model, stop reason, tokens, cost, steps, and timings. |
| `calls.jsonl`, `NNN_*.jpg`, `001_get_doc.md` | Every robot tool call with its result and the JPEG images Claude Code received. |
| `claude_messages.jsonl`, `rollout-*.jsonl` | Every `stream-json` line from Claude Code and Claude Code's session JSONL copy. |
| `claude_setup.json`, `claude_stderr.log` | Redacted launch setup (auth mode/source, command, allowed tools) and stderr log. |

### Tests

```bash
python -m unittest tests.test_claude_code_harness_robodojo_llm
```
