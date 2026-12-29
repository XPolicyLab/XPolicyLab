# Configuration of claude_code_harness_robodojo_llm

How the settings affect results, and when to change them. The settings live in [deploy.yml](deploy.yml). Edit that file on the evaluation client machine, because Claude Code runs there. A test checks that the defaults on this page match that file.

- [Launch arguments](#launch-arguments)
- [Settings](#settings)
- [Questions about the defaults](#questions-about-the-defaults)
- [What to report with a result](#what-to-report-with-a-result)

## Launch arguments

These specify what to evaluate. Everything about the agent is in `deploy.yml`.

| `robodojo.sh eval` | `eval.sh` | Meaning |
| --- | --- | --- |
| `--task` | 2nd, `task_name` | The RoboDojo task. |
| `--ckpt` | 3rd, `ckpt_name` | The model name, sent to the API as is. If `model` is set, this is only a label for the result path. |
| `--action-type` | 5th, `action_type` | Only used by the debug client. The model itself chooses joint or end-effector targets in each call. |
| `--seed` | 6th, `seed` | RoboDojo's layout seed. It does not make the model deterministic. |
| `--eval-num` | variable `EVAL_NUM` | The number of episodes. |
| `--policy-gpu`, `--env-gpu` | 7th and 8th | The policy uses no GPU, the simulator does. |
| `--policy-env` | 9th | The conda environment in which `install.sh` ran. |

Two environment variables also matter: the one named by `api_key_env` holds the API key, and `ROBODOJO_RUN_ID` resumes an earlier run after its finished episodes.

## Settings

### Model and access

| Setting | Default | Meaning |
| --- | --- | --- |
| `model` | `null` | The model's name at the API. Null uses `ckpt_name`. |
| `auth` | `subscription` | `subscription` uses a Claude login, `api_key` an API key. |
| `auth_file` | `null` | The login file. Null uses `CLAUDE_CODE_OAUTH_TOKEN`, or the login of `claude auth login`. |
| `api_base` | `null` | The address of an API in Anthropic's format, for `auth: api_key`. Null uses `ANTHROPIC_BASE_URL`, or Anthropic's own. |
| `api_key_env` | `ANTHROPIC_API_KEY` | The variable that holds the key. |
| `claude_bin` | `claude` | The Claude Code executable. |

[Claude Code and model access](README.md#claude-code-and-model-access) describes both ways. Models from other vendors must accept images inside tool results. Some APIs drop them silently, leaving the model to guess what it sees, so test one episode with the debug client first.

### Settings that change a result

Keep these the same for all models that you compare.

| Setting | Default | Meaning | When to change it |
| --- | --- | --- | --- |
| `effort` | `max` | How much the model thinks. | If the API refuses `max`. See [Effort](#effort). |
| `auto_compact_tokens` | `512000` | Token threshold for replacing the conversation with a summary. | If the model's context window is below 640,000 tokens. See [Compaction](#compaction). |
| `max_output_tokens` | `128000` | Maximum tokens per response, including thinking. | If the API has a lower limit or the model's context window is below 640,000 tokens. See [Output limit and sampling](#output-limit-and-sampling). |
| `time_limit_s` | `5400` | The model's own time per episode, in seconds. See [Time](#time). | To follow the rules of a benchmark. |
| `step_limit_scale` | `2` | The factor on RoboDojo's step limits. | Set it to `1` if your RoboDojo does not read this setting. |
| `shell` | `true` | Gives the model a sandboxed shell for calculations. | If the machine cannot run the sandbox. |
| `shell_python` | `.venv/bin/python` | The shell's Python, with the packages of `shell_requirements.txt`. | If you installed it elsewhere. |
| `shell_image_history` | `true` | Keeps every image and state that the model received for its commands. | |
| `shell_folder_mb` | `500` | How many MB the model may keep in its folder. | |
| `shell_cpus` | `4` | The processors for its commands. | |
| `view_image_pixels` | `1280` | The longest side of a picture that `view_image` shows. | |
| `max_steps_per_call` | `200` | Control steps in one `take_action` call. | |
| `max_waypoints` | `20` | Waypoints in one `take_action` call. | |
| `jpeg_quality` | `95` | Quality of the camera images. | |
| `decimals` | `4` | Decimal places of the numbers that the model gets. | |
| `narrate` | `false` | Asks the model to explain each tool call. | For debugging only, since it changes the instructions. |

### Failures and records

These do not change what the model can do in an episode that runs without failures.

| Setting | Default | Meaning | When to change it |
| --- | --- | --- | --- |
| `retries` | `20` | How many times to resume Claude Code after it gives up on a model request. | Raise it if API instability still causes episodes to fail. See [Unstable APIs](#unstable-apis). |
| `retry_wait_s` | `30` | Seconds to wait before each of these attempts. | Raise it for an API with strict rate limits. |
| `end_wait_s` | `30` | The seconds that Claude Code gets to exit after the episode. | |
| `record_dir` | `null` | Where the records go. Null uses the result folder. | |

### What stays off

Everything meant to help the model with a task is enabled by default: the shell and its packages, earlier images, automatic compaction, and the highest effort. The following stay off intentionally:

| Off | Why |
| --- | --- |
| `narrate` | Changes the instructions and uses the model's time. It only makes records easier to read. |
| Web search and network access | The model could look up a task instead of solving it. |
| Claude Code's own coding tools, subagents, plugins, and skills | Keeps the model's tools identical for every user, regardless of what is installed on the machine or in the account. |
| `eval_batch` | The policy runs one episode at a time. |

## Questions about the defaults

### Compaction

**Automatic compaction is enabled.** Shortly before the conversation reaches `auto_compact_tokens`, at about 479,000 tokens with the default, Claude Code asks the model to summarize it and continues with only the summary. Without compaction, a conversation that exceeds the context window ends the turn, and the robot stays still for the rest of the episode. This can happen in long episodes at high effort or when `auto_compact_tokens` is too high for the model.

The summary contains no images, and exact numbers can be lost. The model can still call `get_doc` and `get_robot_description` again, and with `shell_image_history: true` it can still find earlier images and states in its folder. Claude Code also limits each request to about 100 images and drops the oldest ones first.

For Claude models, Claude Code caps both token settings at what the model supports. It does not know the context window of other vendors' models and [assumes 1,000,000 tokens](https://code.claude.com/docs/en/model-config) for unrecognized names. Look up the model's context window before a run:

| Context window of the model | `auto_compact_tokens` and `max_output_tokens` |
| --- | --- |
| 640,000 tokens or more | Keep `512000` and `128000`. Lowering `auto_compact_tokens` makes requests cheaper but keeps less of the conversation. |
| Less | Lower both until their sum fits within the window, because many APIs count the output limit toward it. For a 256,000-token window, use `192000` and `64000`. The minimum `auto_compact_tokens` value is `100000`. |

`null` switches compaction off. `report.json` counts the `compactions` of each episode.

### Effort

**The default is `max`**, so every model shows what it can do. It uses more time and tokens than `medium`, and that time counts toward `time_limit_s`. For a Claude model without this level, Claude Code takes the [highest one below it](https://code.claude.com/docs/en/model-config).

For models from other vendors, Claude Code sends the level as is. If the API rejects the first request, set the highest level it accepts. Setting `null` leaves the choice to Claude Code. The variable `CLAUDE_CODE_EFFORT_LEVEL` overrides this setting, so leave it unset.

### Unstable APIs

**An episode that an API failure ends is not scored.** Three steps happen in order:

1. Claude Code automatically retries a failed request, [10 times by default](https://code.claude.com/docs/en/env-vars), with increasing delays. If the API answers with errors right away, this takes about three minutes in total.
2. If Claude Code gives up, the policy waits `retry_wait_s` and resumes the same session, up to `retries` times per episode.
3. After that, the evaluation stops without scoring the episode. Running the same command with the same `ROBODOJO_RUN_ID` plays it again.

Waits in step 2 do not count toward `time_limit_s`. Time spent in step 1 does, so frequent short failures use up some of the model's time. The `retries` limit applies to the whole episode and does not reset after a success. The default is high because some APIs fail often. Retries do not give the model extra time. An invalid key or model name ends the evaluation at once.

`retries` and `agent_time_s` in `report.json` show how much an episode was affected.

### Output limit and sampling

**`max_output_tokens` is `128000`**, the highest value Claude Code sends. The request sends it as `max_tokens`, and it includes thinking. Longer responses are truncated, and Claude Code asks the model to continue. If the API rejects the first request because its limit is lower, set it to the API's limit. `null` leaves the value to Claude Code, which uses 32,000 for unknown models.

**`temperature` and `top_p` are not sent by default**, so the API defaults apply. Neither has a default here because no single value works for every model. [Current Claude models](https://platform.claude.com/docs/en/build-with-claude/thinking/reference/configuration), for example, reject requests that include both. If your model needs them or other API fields, set Claude Code's [environment variable](https://code.claude.com/docs/en/env-vars) where the evaluation client starts:

```bash
export CLAUDE_CODE_EXTRA_BODY='{"temperature": 1.0, "top_p": 0.95}'
```

The records do not capture this variable. Report it with the result.

### Time

`time_limit_s` counts from the moment Claude Code gets the task:

| Counts | Does not count |
| --- | --- |
| thinking and writing the answers | the simulation and the robot tools |
| the API's delays, such as queues and slow serving | the waits of `retry_wait_s` |
| the commands of the shell | starting and ending Claude Code |

The policy cannot tell a slow server from a model that thinks for a long time, so both draw from the same budget. Before a run, make sure the API can serve all parallel episodes without queuing and with its prompt cache working. If it cannot, run fewer episodes at once.

## What to report with a result

Results are comparable only when these are the same or reported:

- the model's name, the API and the date
- `effort`, `auto_compact_tokens`, `max_output_tokens`, `time_limit_s` and `step_limit_scale`
- `shell`, `shell_image_history` and any change to `shell_requirements.txt`
- the versions of Claude Code, XPolicyLab and RoboDojo
- the variables of Claude Code that you set

In each `report.json`, `settings` records all settings as applied, and `claude` records the Claude Code version.
