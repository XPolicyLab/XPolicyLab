# codex_harness_robodojo_llm

**Contributor:** WondayAI | **Paper:** Not applicable | **arXiv:** Not applicable | **Original code:** this directory

A language model controls the robot through a few tools, with [Codex](https://github.com/openai/codex) as its agent loop. The model can be one of Codex's own or any other behind an API in OpenAI's format. It plans its own trajectories from images and robot state. The policy is evaluation-only: there are no weights to download and nothing is trained. It has been run on RoboDojo with `arx_x5`, not on other benchmarks or robots.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

```text
RoboDojo evaluation client                                                   Codex
eval_one_episode(TASK_ENV, model_client)
  deploy.py       gets the case from the policy server
  agent.py        runs one Codex turn ─────────────────────────────────────► get_doc, get_robot_description,
  tools.py        runs its tool calls on TASK_ENV ◄──────────────────────── get_obs, take_action, finish,
                                                                             view_image
  deploy.py       holds still to the last step
```

Codex decides itself when it observes and acts, so `deploy.py` differs from [demo_policy](../demo_policy/deploy.py). The harness runs inside the evaluation client, and Codex is a child process of it. The policy server checks the settings and names the case. It serves no actions.

## Installation

| Where | What |
| --- | --- |
| Policy environment | XPolicyLab, which `install.sh` installs. No GPU is used. |
| Evaluation environment | RoboDojo's own. codex_harness_robodojo_llm adds no Python package to it. |
| Machine of the evaluation client | The Codex CLI, and a Codex login or an API key. The [shell](#a-shell-for-calculations), on by default, also needs user namespaces and the Python that `install.sh` sets up. |

```bash
cd XPolicyLab/policy/codex_harness_robodojo_llm
npm install -g @openai/codex@0.178.0   # the version that this policy was tested with
codex login                            # or use an API key, see "Codex and model access"
conda create -y -n codex_harness python=3.11 && conda activate codex_harness
bash install.sh
```

## Data Processing

Not applicable. The policy uses no dataset, so there is no `process_data.sh`.

## Training

Not applicable. Nothing is trained, so there is no `train.sh` and no training release to wait for.

## Evaluation

```bash
cd XPolicyLab/policy/codex_harness_robodojo_llm
bash eval.sh <bench_name> <task_name> <model> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_conda_env> <eval_env_conda_env>
```

The third argument, `ckpt_name` elsewhere, is the model's name. It is passed on as it is. Codex chooses between joint and end-effector targets in each call, so `action_type` only matters to the debug client, which accepts one of them. Start there. It needs no simulator, but it calls the model for ten short episodes:

```bash
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls gpt-6.3-astra arx_x5 ee 0 0 0 codex_harness RoboDojo
```

Then play one episode in RoboDojo, from its root directory:

```bash
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/codex_harness_robodojo_llm --task stack_bowls \
  --ckpt gpt-6.3-astra --policy-env codex_harness --action-type ee --seed 0 --eval-num 1
```

- **Time.** `time_limit_s` in `deploy.yml` limits the model's own time per episode, from the moment Codex gets the task. Its thinking, the delays of its API and the commands of its shell count. The simulation, the other tools and the waits of `retry_wait_s` do not. The instructions tell the model the limit. The results of `get_obs`, `take_action` and `view_image` show it the time used and remaining as `agent_time_s`, and so does a message after each command of the shell. A busy machine makes commands slower, so do not run more episodes at once than its processors can serve.
- **Early finish.** When Codex calls `finish`, stops or runs out of time, the robot holds still for the remaining steps and RoboDojo scores the episode as usual. The grippers keep their last targets. The same happens when the conversation outgrows the model's context window, or when the model's API refuses to go on with it. If the API refuses before the robot has made a step, a setting is probably wrong, such as a model that takes no images. The evaluation then stops at once without a score.
- **Failures.** Codex repeats a failed model request a few times. When it gives up, which at a rate limit it does at once, the policy asks it to go on with the same conversation, `retries` times and `retry_wait_s` seconds apart. After that, or when the time runs out while the model does not answer, the evaluation stops with exit status 1 and the episode is not scored. Run the same command with the same `ROBODOJO_RUN_ID` to continue after the finished episodes. The client prints that ID when it starts. Failures of the simulator are left to RoboDojo.
- **One environment.** Keep `eval_batch: false`.

## Configuration

[deploy.yml](deploy.yml) holds every setting with its value. [CONFIGURATION.md](CONFIGURATION.md) lists them all with the launch arguments, explains the defaults for effort, compaction, retries, sampling and time, and says what to report with a result. The evaluation client uses the copy on its own machine, because it runs Codex and holds the access to the model. In a split-machine deployment, edit it there. The policy server checks its copy and refuses a value of the wrong type or range before the simulator starts. The login, the key, the Codex executable and its settings file are checked when an episode starts, and so is the effort for one of Codex's own models with `api_format: responses`.

### Codex and model access

`auth` in `deploy.yml` selects one of two ways:

| `auth` | Settings | Before the run |
| --- | --- | --- |
| `subscription` | `auth_file`, by default the login of `codex login` | `codex login` |
| `api_key` | `api_base`, the API's address, `api_format`, and `api_key_env`, the variable that holds the key | `export OPENAI_API_KEY=...` |

**Models of other vendors.** Any API in one of OpenAI's two formats works, if the model takes images and calls functions. Set `api_format` to the format that the API speaks:

| API | `api_base` | `api_format` |
| --- | --- | --- |
| [DeepSeek](https://api-docs.deepseek.com/guides/responses_api) | `https://api.deepseek.com` | `responses` |
| [Alibaba Cloud Model Studio](https://www.alibabacloud.com/help/en/model-studio/codex) | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `responses` or `chat` |
| [Gemini](https://ai.google.dev/gemini-api/docs/openai) | `https://generativelanguage.googleapis.com/v1beta/openai` | `chat` |
| [Claude](https://platform.claude.com/docs/en/cli-sdks-libraries/libraries/openai-sdk) | `https://api.anthropic.com/v1` | `chat` |
| Your own server or a gateway | its address, often ending in `/v1` | what it offers |

```yaml
model: <the model's name at that API>
effort: high              # the highest level that the API has, or null for its default
auth: api_key
api_base: https://generativelanguage.googleapis.com/v1beta/openai
api_format: chat
api_key_env: GEMINI_API_KEY
```

Codex itself speaks only the Responses API. For `chat`, [chat_api.py](chat_api.py) converts its requests and the answers inside the evaluation client, on a local port that is open during the episode. Images follow the tool results in a user message, because a tool message can only hold text. Fields that a vendor adds to its tool calls, such as Gemini's thought signatures, are sent back unchanged. Answers are not streamed, so a model that only streams cannot be used with `chat`, and one answer may take `chat_timeout_s` at most.

**Long conversations.** When a request reaches `auto_compact_tokens`, by default 512,000, Codex has the model write a summary and goes on with the task and the summary alone, so earlier images and documents are gone. Lower the value for a model with a context window below 640,000 tokens. With `null` nothing is cut, and a conversation that outgrows the window ends the turn. The request for the summary and the sentence before it are Codex's own texts. `compact_prompt` in [codex_config.toml](codex_config.toml) replaces the first one. `report.json` counts the `compactions`.

`model` overrides the third argument of `eval.sh`, which is then only a label. It is needed for names with a slash or a colon, because RoboDojo puts the argument into the path of the results. The name is not checked. If the API does not know it, the first request fails and the evaluation stops without a score.

The key is only read from the environment. It is in no command line, file or record, and an `api_base` with a login or a query is refused. Each episode starts a fresh Codex with a private home, so your own skills, MCP servers and settings do not affect it. Settings for the whole machine in `/etc/codex` still do. [codex_config.toml](codex_config.toml) switches off Codex's web search and other tools, the plugins of the login's account and usage reports. `shell` in `deploy.yml` alone decides whether the model has Codex's shell.

**What the model reads.** Only this policy's instructions (`INSTRUCTIONS` in [tools.py](tools.py)), its tools, the task and the tool results. With `shell: true`, a note about it (`SHELL` in the same file), Codex's descriptions of its two shell tools and the time after each command are added, and Codex says which commands still run in the background. The task is RoboDojo's `instruction` followed by its `detailed_instruction`. Codex's own system prompt is replaced. Its notes about its sandbox, directory and date are switched off, and so is its automatic compaction with `auto_compact_tokens: null`. This was checked on the requests that Codex 0.178.0 sends. Check them again after an update of Codex, because a new version may add texts.

### A shell for calculations

By default, with `shell: true` in `deploy.yml`, the model can run commands, such as a few lines of Python with NumPy, through Codex's own tools `exec_command` and `write_stdin`. With `shell: false` it has to work out rotations and frame transforms in its head. Results are only comparable if `shell`, `shell_image_history` and the packages are the same, so name them next to the result.

The commands run in Codex's sandbox, which [shell.py](shell.py) sets up for each episode:

| A command can | A command cannot |
| --- | --- |
| run the programs in `/usr` and `shell_python` | read any other file, such as RoboDojo, the datasets, earlier records, the login or most of `/etc` |
| read the images and robot states that the model received | change them, or read an image that the model did not ask for |
| write in the model's own folder | write anywhere else |
| calculate and print | reach the network, this machine's ports included, or see other processes and the API key |

**The model's folder.** Commands start in a folder that is new for each episode. At first it holds `images/` and what the check of the sandbox left, such as Matplotlib's font cache. The model can keep scripts there and use them again, and save pictures such as an enlarged part of a camera image. The tool `view_image` shows it such a picture. The harness reads that file outside the sandbox, so it follows no link and opens nothing outside the folder.

| In `images/` | Content |
| --- | --- |
| `cam_head.jpg` | The last image that the model received from this camera, unchanged. |
| `state.json` | The control step, its time in seconds of the episode, and the robot state of the last `get_obs` or `take_action`. `image_steps` in it gives the control step of each camera's last image, which can be an earlier one. |
| `step0120_cam_head.jpg`, `step0120_state.json` | The same as received at control step 120. Only with `shell_image_history: true`, the default. |

The names count control steps, because the simulation stands still while the model thinks. Only what the model asked for is there. A camera has no image for a step at which `get_obs` did not name it.

`shell_folder_mb` limits what the model may keep, the images not counted. Above it, every robot tool except `finish` answers that files have to be deleted, and nothing moves. No single file can grow beyond the limit. The total is only checked when one of these tools is called, so a running command can fill the disk with the machine's temporary files until then. At the end the model's files go into the [record](#records) as `scratch/`, the smallest first and up to the same limit.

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

Before the first request to the model, the policy tries out in the sandbox that Python has these packages and that these limits hold. If not, the evaluation stops without a score. It never goes on with a weaker sandbox. The following is needed on the machine of the evaluation client, unless you set `shell: false`:

- **Linux with user namespaces, `prlimit` and `taskset`.** The last two are part of util-linux. `codex sandbox -P :read-only -- true` shows whether Codex can start its sandbox. Containers and Ubuntu 24.04 often forbid it by default.
- **The shell's own Python, 3.10 to 3.12.** `shell_python` names it. All of its files can be read in the sandbox, so do not name RoboDojo's.

`install.sh` creates that Python from `/usr/bin/python3` in `.venv` of this folder. It takes about 550 MB. Run it on the machine of the evaluation client too, in an environment of the policy and not in RoboDojo's, and not while an evaluation uses the folder. If the system's Python has another version, name one that fits: `SHELL_PYTHON=/path/to/python3 bash install.sh`. The sandbox can then read its whole installation. `uv` works without any environment:

```bash
uv venv --clear --python /usr/bin/python3 .venv   # or --python 3.12
uv pip install --python .venv/bin/python -r shell_requirements.txt
```

`shell_cpus` sets on how many processors the commands run, 4 by default. They are chosen at random for each episode. This keeps ordinary programs, also those with many processes, from taking the whole machine. It is not a barrier, because a program can ask the system for other processors.

The memory and the temporary disk space of the machine are not limited until the turn ends. The time of the commands counts toward `time_limit_s`.

## Notes

### Tools

| Tool | What Codex gets |
| --- | --- |
| `get_doc()` | The task, the control rate and step budget, every state, camera and action field with its shape, unit and frame, and where the arms and the head camera are mounted. |
| `get_robot_description()` | The robot's parts with their joints and links, the joints of its URDF (parent, child, origin, axis and limits), the fingertips, the cameras' mount links, intrinsics and extrinsics, and the joint or link that each component of a field belongs to. |
| `get_obs(cameras)` | RGB images of the chosen cameras, by default all, the robot state, and the steps used and remaining. Does not advance the simulation. |
| `take_action(waypoints, get_obs)` | Runs a list of waypoints. Each has an `action`, `{part: {field: [numbers]}}`, and the `steps` over which to interpolate to it. Returns the state after the last step, the steps used and remaining, and images if `get_obs` is given. |
| `finish(status, summary)` | Ends Codex's turn with `done` or `give_up`. |
| `view_image(path)` | Only with `shell: true`. Shows a picture from the [model's folder](#a-shell-for-calculations), scaled down to `view_image_pixels`. Does not advance the simulation. |

RoboDojo's own `take_action` moves to its target in a single control step, or as fast as joint speed limits allow. Sending the same target `steps` times would make the arm rush there and then wait, so the harness interpolates across `steps`. It does no other planning: the model chooses the waypoints and the pace. `take_action` behaves as follows:

- Codex gives only what changes. A gripper that is left out keeps the last target it was sent, also in later calls, so it does not drop what it holds. An arm that is left out holds its target from the previous waypoint, or its current reading in the first waypoint of a call.
- `arrival` in the result compares each target with the reading after the last step, because RoboDojo skips any pose that its inverse kinematics cannot reach, including intermediate targets along the path. For an out-of-reach target, the arm moves toward it and usually stops where the path leaves its reach, though near that limit inverse kinematics can switch joint solutions between steps and swing the arm off the path. The harness cannot prevent this because it only sends poses; `arrival` shows where the arm ended up.
- All waypoints are checked before the first one runs. A mistake goes back to Codex as an error and nothing moves.

Codex plans with the step limit. It gets no score, success flag, task name, seed, layout or simulator state. Its instructions are the same for every task, and no episode leaves anything for the next one. [environment.py](environment.py) is the only file that touches `TASK_ENV`:

| Read from `TASK_ENV` | For |
| --- | --- |
| `get_obs()`, `take_action()`, `is_episode_end()` | The episode, as in other policies. `done` in a result is `is_episode_end()`, and Codex can do nothing after it. |
| `action_type` of the debug client | The one kind of action that it takes |
| `env_seeds`, `save_dir` | The record on disk: which layout it was, and where it goes. Codex never gets them. |

What `get_doc` and `get_robot_description` say about the robot and the cameras comes from [robots/RoboDojo_arx_x5.yml](robots/RoboDojo_arx_x5.yml): joint and link names, field sizes, the joints of the URDF, the fingertips, and where the arms and cameras are mounted. These facts are the same in every task. The file is copied from RoboDojo's configuration and names its sources. The fingertips are measured on the finger meshes of the URDF, because its joints end at the root of a finger, 71 mm behind the tip. The cameras' `extrinsics` are poses with OpenCV axes, x right, y down and z forward: of `cam_head` in `env`, and of the wrist cameras in `link6` of their own arm, which they move with. RoboDojo's observations have neither matrix, since `env_cfg/arx_x5.yml` switches both off, so these come from its public camera configuration. The joint limits are those that the simulator runs with, ±10 rad for the first five joints of an arm. The real arm moves less. Another robot needs its own `robots/<bench_name>_<env_cfg_type>.yml`.

The step limit that Codex is told is the task's number in [step_limits.yml](step_limits.yml), times `step_limit_scale` in `deploy.yml`, which is 2. The file is copied from RoboDojo as well, and a new task has to be added there. RoboDojo is what ends an episode, so it has to apply the same `step_limit_scale` to the `step_lim` of the task. A RoboDojo that does not read this setting still ends the episode at the unscaled limit. Set the scale to 1 there. When the robot or the task is missing, the policy server stops before the simulator starts. The debug client ends every episode after 20 steps, whatever limit the model was told.

### Records

Each episode gets a folder in `record_dir`, by default `codex/` next to RoboDojo's `_result.json`. The report, Codex's `rollout-*.jsonl` and `scratch/` are written when the turn ends, and a killed client leaves none of them. Everything else is written while the episode runs.

| File | Content |
| --- | --- |
| `transcript.md` | The episode for reading: what the model thought and said, each tool call with its result, each shell command with its output, and the images. |
| `report.json` | Layout, Codex version, model, settings, stop reason, tokens, steps and times. [agent.py](agent.py) and the end of [app_server.py](app_server.py) explain each key. |
| `calls.jsonl`, `NNN_*.jpg`, `001_get_doc.md` | Every tool call up to the end of the episode with its full result, and the images Codex saw. |
| `codex_messages.jsonl`, `rollout-*.jsonl` | Every message exchanged with Codex, and Codex's own record of the thread. |
| `codex_setup.json`, `codex_stderr.log` | The command and model entry that Codex ran with, and its log. |
| `scratch/` | Only with `shell: true`: the files that the model left in its folder, without links, unreadable files and `images/`. If they could not be copied, `scratch_error` in the report says why. |

The model's thinking is kept as far as its API gives it. Other vendors usually return the whole text, as `reasoning_content` or `reasoning` with `api_format: chat`. OpenAI returns the text only encrypted, which is kept in `rollout-*.jsonl`, and a summary that can be as short as a few headings. `model_reasoning_summary` in [codex_config.toml](codex_config.toml) asks for it. If that is not enough, set `narrate: true` to have the model say what it sees and intends before each tool call.

The score is RoboDojo's and is not here. Match a report to it by `layout_id`.

Check a record before you share it. `codex_messages.jsonl` and `rollout-*.jsonl` can contain account identifiers, and several files contain paths of your machine.

### Tests

`tests/test_codex_harness_robodojo_llm.py` covers the tools, the turn and the failures with a scripted Codex: `python -m unittest tests.test_codex_harness_robodojo_llm` from the XPolicyLab root.
