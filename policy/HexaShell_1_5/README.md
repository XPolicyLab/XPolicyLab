# HexaShell_1_5

**Contributor:** HexaFuture | **Paper:** HexaShell: A Universal Harness for Robot Coding Agents in Simulation and the Real World | **arXiv:** https://arxiv.org/abs/2610.23479 | **Original code:** See vendored `hexashell/`; public repository: https://github.com/HexaFuture/HexaShell

Evaluation-only agent policy. A language model (`gpt-6.2-astra`, through an OpenAI-compatible chat API) works the two ARX X5 arms by writing Python cells against a `robot` object: it looks (the three RGB cameras, SAM3 segmentation, 3D measurement from several views) and moves (joint paths planned in this directory and streamed through the standard action contract), until the task is done or the episode ends. The harness (`hexashell/`) and its system prompt (`prompts/robodojo/`, the same for every task) are vendored here; SAM3 runs as a local service (`services/sam3_server.py`). The only task-specific text the model gets is the task's instruction and RoboDojo's official Description and Scoring (`obs["extra_info"]["detailed_instruction"]`), and no code is selected by task. Where its numbers come from is stated under [Notes](#notes) (Provenance).

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Requirements on the policy machine: Linux 5.13 or later with Landlock enabled, on x86-64 (for the sandbox of the model's cells); conda (or `python3.11` for a venv); a CUDA GPU for SAM3 (about 3 GB; the policy server itself uses no GPU); access to [facebook/sam3](https://huggingface.co/facebook/sam3) on Hugging Face (gated: accept its license, then `hf auth login` or set `HF_TOKEN`); an OpenAI-compatible chat completions endpoint that serves `gpt-6.2-astra`, and its key (for the official evaluation, the contributors send both to the evaluators). The simulator side is the stock RoboDojo setup (Isaac Sim 5.1); the official task text needs RoboDojo `fbfbbcb` or later.

```bash
cd XPolicyLab/policy/HexaShell_1_5
bash install.sh            # first run only creates config.env from config.env.example
vi config.env              # endpoint, key file, SAM3 checkpoint path
bash install.sh            # conda env "hexashell": requirements.txt, torch 2.7 (cu128), SAM3, and sam3.pt
# or: bash install.sh /path/to/venv
```

Nothing upstream is modified, and the stock `arx_x5` observation config is used.

## Data Processing

Unsupported. This is an eval-only adapter: `process_data.sh` is omitted, and it does not convert datasets.

## Training

Unsupported. `train.sh` is omitted. The policy has no weights: the model is called through the provider API at evaluation time, and the system prompt (`prompts/robodojo/`) is frozen.

## Evaluation

```bash
cd XPolicyLab/policy/HexaShell_1_5
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env>

# Example: stack_bowls, seed 0, simulator, policy server and SAM3 on GPU 0
bash eval.sh RoboDojo stack_bowls gpt-6.2-astra arx_x5 joint 0 0 0 hexashell <eval_env>
```

- `env_cfg_type` is the stock `arx_x5` (three 640x480 RGB cameras; depth is not used). `action_type` must stay `joint`. `ckpt_name` is a label only; `gpt-6.2-astra` is the convention.
- `<policy_env>` is the conda environment from `install.sh`, or the path of a venv.
- `setup_eval_policy_server.sh` starts the SAM3 service on the policy GPU (`SAM3_GPU` in `config.env` chooses another) when nothing answers on `SAM3_PORT`. The service stays up for later runs and is shared by them; `bash scripts/sam3_service.sh stop 18300` stops it.
- One environment at a time (`eval_batch: false`).
- Each episode is recorded under `results/<task>_s<seed>-<time>/` (`<seed>` is the policy server's `seed` argument): `result.json`, the full prompt, every cell with its output, every action, and the pictures the model saw. `events.jsonl` has a `request` line for every request to the model: its start in UTC (`at`), its duration in seconds, and the tokens the endpoint reports (`usage`: `prompt`, `completion` - the output tokens, reasoning included - `cached` and `reasoning`).
- Almost all of an episode's wall-clock time is model latency. `budget_s` caps the agent's time per episode at 90 minutes (time lost to endpoint failures is given back, up to one more budget), `max_turns` at 100 replies of the model.

Offline wiring check (no simulator, no endpoint, no SAM3 needed): with `EVAL_ENV_TYPE=debug` the policy server starts no agent and answers every step with an action that holds the joints where they are:

```bash
export EVAL_ENV_TYPE=debug
bash eval.sh RoboDojo stack_bowls gpt-6.2-astra arx_x5 joint 0 0 0 hexashell <eval_env>
```

## Configuration

`config.env` (not tracked; see `config.env.example`):

| Variable | Role |
| --- | --- |
| `HEXASHELL_API_BASE` | OpenAI-compatible endpoint (`<base>/chat/completions`, streamed); for a self-hosted model, several replicas separated by commas (below) |
| `HEXASHELL_MODEL`, `HEXASHELL_REASONING_EFFORT` | `gpt-6.2-astra`, `xhigh` (the setting for the leaderboard evaluation; `max_tokens` 32000 in `deploy.yml`) |
| `HEXASHELL_API_KEY_FILE` | file holding the API key (else `OPENAI_API_KEY`); read by the policy server only |
| `SAM3_PYTHON`, `SAM3_CHECKPOINT_PATH` | Python of the SAM3 service (default: the policy environment's) and `sam3.pt` |
| `SAM3_PORT`, `SAM3_GPU` | port of the service (18300) and its GPU (default: the policy GPU) |
| `POLICY_CONDA_ENV` | conda environment `install.sh` creates (`hexashell`) |

Any `deploy.yml` key below the standard ones, except `poll_s` and `wrap_up_s`, can be overridden by a `HEXASHELL_<KEY>` variable. The keys: `api`, `api_base`, `api_key_file`, `ca_file`, `model`, `reasoning_effort`, `thinking_display`, `max_tokens`, `stream`, `stream_exec`, `prompt_cache_key`, `history_reasoning`, `data_parallel_size`, `session_header` (the agent); `max_turns`, `budget_s`, `nudges`, `images_max`, `images_low`, `images_bytes_max`, `jpeg_quality`, `context_window`, `compact_limit`, `cell_cpu_s`, `cell_idle_s`, `cell_total_s` (limits of one episode); `held_width`, `fingertips` (the robot API); `sam3_url`; `poll_s`, `wrap_up_s`, `result_dir` (plumbing). Each is commented in `deploy.yml`. What `config.env` sets wins over the caller's environment, and `setup_eval_policy_server.sh` sets `sam3_url` from `SAM3_PORT`.

### Self-hosted Qwen model (vLLM)

The policy can also use a self-hosted model, for example a Qwen model served by vLLM. This is not the configuration submitted for the leaderboard, and no weights are provided here. Two things differ from a hosted model.

- **Reasoning in the history.** A model may have been trained on whole conversations with their thinking. With `HEXASHELL_HISTORY_REASONING=1`, each reply's reasoning goes back with it in every later request (a `reasoning` field on the assistant message, which vLLM passes to the chat template as `reasoning_content`; the Qwen template renders it in every earlier turn). vLLM needs `--reasoning-parser qwen3` to return the reasoning apart from the reply.
- **One episode, one replica.** Every request resends the whole conversation, tens of thousands of tokens late in an episode, and each vLLM replica keeps its own prefix cache, so all requests of an episode should reach the same replica. Each episode has a name (its record's name and a random part), and there are three ways to keep it on one replica:
  - Several vLLM servers: list them in `HEXASHELL_API_BASE`, separated by commas. The name picks one replica; every request of the episode goes there. After a transient failure (no answer, 408, 409, 425, 5xx) the episode moves to the next replica and stays there. In `events.jsonl` each `request` line then carries its `replica` (the index in the list), and a `replica` line records each move.
  - One vLLM server started with `--data-parallel-size N`: set `HEXASHELL_DATA_PARALLEL_SIZE=N`. Every request carries `X-data-parallel-rank`, picked by the name and the same for the whole episode. Without it, vLLM's own balancer places each request by load, not by prefix.
  - A router in front of the replicas: set `HEXASHELL_SESSION_HEADER=1`, so that every request carries the name as `X-Session-Id`, and route on it, e.g. nginx `hash $http_x_session_id consistent;`. Only then is the header sent; a hosted endpoint never gets it.

The `config.env` lines are in `config.env.example`. An example of one replica, on two 80 GB GPUs:

```bash
vllm serve /path/to/checkpoint --served-model-name my-model --port 8280 \
  --tensor-parallel-size 2 --dtype bfloat16 --trust-remote-code \
  --max-model-len 262144 --max-num-seqs 32 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --enable-chunked-prefill \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": 96}'
```

`--limit-mm-per-prompt` must allow `images_max` (20) pictures per request. With `--enable-prompt-tokens-details` vLLM also reports each request's cached prompt tokens (`cached` in `events.jsonl`), which shows whether the episode stays in its replica's cache. vLLM reports no reasoning tokens, so `reasoning` stays 0.

## Notes

- **Prompt.** The system prompt is `prompts/robodojo/01_rules.md` to `06_checking.md`: rules, world and robot, the `robot` API, seeing, moving, checking. It is the same for every task. It describes the scene, the tools and general principles of handling objects; it holds no task workflows, checker tolerances, step costs or recovery recipes, and no distances, heights or percentages to act by. The numbers in it are the scene's geometry (RoboDojo's public configuration), the reach computed from the arm's kinematics, and the tools' own limits. The task card (`hexashell/runtime/card.py`) is built from the first observation: the instruction, RoboDojo's official Description and Scoring of the task verbatim (`obs["extra_info"]["detailed_instruction"]`; an older environment without the field gets the instruction only), the start pose of both arms, and the three start pictures. We add no task name to it (RoboDojo's own text names some tasks).
- **Model and inference settings.** `gpt-6.2-astra` at reasoning effort `xhigh`, `max_tokens` 32000, streamed. The model has two tools, `python` (run a cell) and `finish` (end the episode), with `tool_choice` `auto`. No sampling parameter is sent: temperature, top_p and the others are the endpoint's defaults. `gpt-6.2-astra` is the name sent to the endpoint, and no dated version is pinned; each `request` line in `events.jsonl` records the model name the endpoint reports (`model`, when it sends one), so a change during an evaluation shows in the records. A self-hosted Qwen model: see "Self-hosted Qwen model (vLLM)" above.
- **Streamed execution.** While a reply still streams in, the complete statements of its first `python` call already run (`stream_exec`, `hexashell/runtime/stream_exec.py`); the call still has one cell record and one answer. When the stream breaks off after that, the request is not repeated: the model is told that only the code shown ran. `HEXASHELL_STREAM_EXEC=0` waits for the complete reply.
- **Long episodes.** The conversation keeps the three start pictures and at most 20 pictures in all; beyond that the later ones are sampled evenly down to 10, and the others leave their number and caption. The pictures of the model's latest reply stay together, so that every picture it asks for is sent at least once. Before the conversation would outgrow `context_window` (262144 tokens), the same model writes a summary that takes its place after the system prompt and the task card (`hexashell/runtime/compaction.py`, after OpenAI Codex's compaction; see [NOTICE](NOTICE)); the record keeps the conversation as it stood (`transcript_before_compaction_N.json`).
- **Motion.** Every motion runs at one pace, whatever the hand holds: starting from the measured joint angles, no joint's target moves more than 0.20 rad per action (5 rad/s, the limit of joints 1-6 in RoboDojo's robot configuration), and on a straight line the grasp point's target moves at most 2.5 cm and turns at most 8 degrees. A line is solved every 1 cm or 4 degrees, and its actions are spread over it by those limits; near half a turn (over 160 degrees) the hand turns the way round the wrist has room for. After the last target the motion waits until the arm has arrived or stands still, at most 8 actions. (An arm that is held back keeps its last target; once free, it goes there at the simulator's own limit.) A pose without an exact solution, however little is missing, or without a way there clear of the table, is refused; for a pose out of reach, reachable ones near it are listed where some are found (of the dry runs refused in one turn, only for the first three). The target is never changed. Neither objects nor the other arm are checked. A motion that has started runs to its end: nothing stops it early or raises an error when the arm meets something or the gripper loses what it held. Its result states the readings (where the grasp point ended, how far behind its command, what the gripper reads), and what to make of them is left to the model. It also states how low the hand came, and the measured object it holds (`lowest z`, computed from the meshes of the hand). `home()` is never refused; its result says when its way was not clear of the table.
- **Dry runs.** `goto` and `gripper` take `dry_run=True`, or the result of an earlier dry run to go on from, so a grasp, the close and the carry can be checked as one path without a simulator step: whether each pose is in reach, whether the way there is clear of the table, and how many steps it takes. For a hand that holds nothing it also says when a joint swing would take at least three steps fewer than the line, and how far the swing leaves it. Objects are not checked. A carry's `down_at_grasp` says which direction at the close will point down at its end, assuming a rigid grip. It is computed from the planned hand poses alone. `robot.reach(arm, xyz)` lists the angles at which an arm reaches a point, or the heights it reaches at given angles, from the same solver; it looks at the end pose only and moves nothing.
- **Readings.** A gripper that holds cloth or a coin reads closed fully, like an empty one. After such a close, and after a later move of that hand, its wrist picture is compared with the place where the closed fingers must appear in it, and the result says `something`, `empty` or `unclear` (`.tips`, `hexashell/vision/fingertips.py`; `HEXASHELL_FINGERTIPS=0` turns it off). An object measured from two or more pictures prints the share of their outlines that its place and size explain (`agree 97%`).
- **Task-specific content.** None beyond the official text: no task-specific notes, score ladders, demonstrations or code: every task uses the same system prompt and the same `robot` API. The task name reaches the policy only as the policy server's standard `task_name` argument, to name the episode's record. (The cells' working directory joins the record when the episode is over; until then its path, which error messages show, is a neutral one.)
- **Skill library.** None: there are no task skills and no skill files. The model's only tools are `python` and `finish`; inside a cell it uses the `robot` API (`prompts/robodojo/03_api.md`), the same for every task.
- **What the agent sees.** The three RGB images, joint angles, gripper openings and end-effector poses of the official observation, the official task text above, and the number of steps used so far, which the policy counts itself (one per action it sent). The step limit is not shown. Positions are measured from the colour images: a pixel defines a ray through the camera model (`hexashell/vision/cameras.py`: fixed intrinsics and head-camera pose, wrist cameras from the reported end-effector pose), intersected with a measured plane or with the same point seen by another camera; SAM3 finds the objects' outlines. The robot's own pixels are masked with a model of its links (`hexashell/assets/`).
- **Sandbox.** The model's cells run in a separate process confined by Landlock and seccomp (`hexashell/kernel/`): it can read only the Python installation, `hexashell/` and system libraries, write only its episode workspace, and cannot open network connections, start programs or signal other processes. Both locks need Linux 5.13 or later with Landlock enabled, on x86-64; elsewhere only the checks in Python hold, and the `worker_start` line of `events.jsonl` says so. The API key is held by the policy server and never reaches the cells.
- **Episode loop (`deploy.py`).** It differs from `demo_policy/deploy.py` in four ways:
  1. `get_action` may answer "wait" while the model is still working (after `poll_s` seconds without an action); the loop asks again and the simulator does not step meanwhile.
  2. An empty answer means the agent has finished. The loop then holds the robot still, repeating the last action, until RoboDojo ends the episode and judges it. The simulator runs the steps that are left; the model is not called any more.
  3. When the episode is over, the loop tells the policy server through the standard `trial_end` call, with nothing in it.
  4. `validate_action_chunk` is not called, because it reads more of the environment than the three calls named below. Each answer is one action, built by the policy's own motion code.

  The observations go to the policy server as RoboDojo returns them, with nothing added. Of the environment the loop uses `get_obs`, `take_action` and `is_episode_end` only: it neither reads nor changes the step count, step limit, task name, success or score.
- **Images.** `model.py` decodes nothing: it receives the RGB arrays the policy server has decoded, and no XPolicyLab trajectory bits or datasets are read or written. Inside the policy, the pictures shown to the model are encoded as JPEG with PIL from those RGB arrays (`hexashell/vision/overlay.py`), the record keeps JPEG copies, and the SAM3 service and its client exchange the policy's own pictures and masks as PNG or raw RGB (`services/sam3_server.py`, `hexashell/vision/sam3_client.py`). These files, `hexashell/runtime/conversation.py` (the policy's own RGB pictures before they are encoded) and `hexashell/kernel/wire.py` (arrays passed between the policy and the cells' process) are the grep hits for `np.frombuffer` and `Image.open`; there is no `cv2.imencode`, `cv2.imdecode` or channel swap.
- **Provenance.** `hexashell/`, `services/`, `scripts/sam3_service.sh` and `prompts/robodojo/` come from the RoboDojo agent of HexaShell-1.5, commit `d1045df` of our development repository, with the changes made there in commits `1661488` to `6f8872b`. Left out: the ports to other benchmarks with the code only they use, options that are off by default there, and the option to run a file of cells instead of asking the model. Changed here: the motion code (one pace for every motion; a motion that has started runs to its end; a pose without an exact solution or a clear way is refused); the messages of the motion code and the perception, which state readings and give no advice; the system prompt, the `finish` tool's text and the reminder after a reply without a tool call; three limits (the fingertips' clearance above the table, 1.5 to 2 mm; the reading from which a closing gripper counts as blocked, 0.78 to 0.79; the pitch from which angles are printed as straight down, 80 to 87 degrees); the defaults of `api_base`, `reasoning_effort` and `max_tokens` (`hexashell/runtime/episode.py`, as in `deploy.yml`) and of the SAM3 checkpoint path (`services/sam3_server.py`); the machine paths in `scripts/sam3_service.sh` (read from `config.env`); the record names and the cells' working directory (`hexashell/runtime/records.py`, `hexashell/xpl/adapter.py`: the task name and the seed are the policy server's arguments, and the layout index is not sent); and `deploy.py`, which sends no verdict to the policy server. Where the numbers come from:
  - The table, the arm bases, the gripper and the cameras are computed from RoboDojo's public configuration with the files named in `hexashell/world.py` and `hexashell/vision/cameras.py`. `hexashell/assets/X5A.urdf` is a copy of the ARX X5 robot description in RoboDojo's assets (MIT), and `hexashell/assets/robot_model.npz` holds triangles derived from its meshes.
  - Most limits of the motion code (joint ranges, tolerances, table clearances, settling, the 8 degrees per action on a straight line, the lift before going home) and eleven thresholds of the perception have the values of the open-source RoboDojo tools of [PyRUA-Lean](https://github.com/DAGroup-PKU/PyRUA-Lean) (Apache-2.0). By its comments, three of them were set from runs in RoboDojo's simulator: the joint ranges, the reading of a gripper that has closed fully, and the lift before going home. The rest of the pace, 0.20 rad per action and 2.5 cm on a straight line, has the default values of the RoboDojo tools of [Galbot-RUA](../Galbot_RUA) (Apache-2.0). [NOTICE](NOTICE) lists each value, and the code, text and ideas taken from there.
  - The limits and thresholds that NOTICE does not list are our own. Of these, the ones of `hexashell/vision/fingertips.py` were set on wrist pictures recorded in RoboDojo episodes, and `EXPLAINED` to `AROUND` in `hexashell/vision/hull.py`, `CLICK_MIN_SCORE` and `SCORE_COST` in `matching.py` and `DOUBTFUL` in `scene.py` on made-up boxes and training scenes of LIBERO-Pro 2.0.
- Data processing and training are unsupported.
