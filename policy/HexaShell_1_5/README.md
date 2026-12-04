# HexaShell_1_5

**Contributor:** HexaFuture | **Paper:** TBD | **arXiv:** TBD | **Original code:** See vendored `hexashell/`.

Evaluation-only agent policy. A language model (`gpt-6.2-astra`, through an OpenAI-compatible chat API) works the two ARX X5 arms by writing Python cells against a `robot` object: it looks (the three RGB cameras, SAM3 segmentation, 3D measurement from several views) and moves (joint paths planned in this directory and streamed through the standard action contract), until the task is done or the step budget is spent. The harness (`hexashell/`) and its system prompt (`prompts/robodojo/`, the same for every task) are vendored here; SAM3 runs as a local service (`services/sam3_server.py`). The policy follows RoboDojo's Agent Track rules of 2026-11-14: the only task-specific text the model gets is the task's instruction and RoboDojo's official Description and Scoring (`obs["extra_info"]["detailed_instruction"]`), and no code is selected by task.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Requirements on the policy machine: conda (or `python3.11` for a venv); a CUDA GPU for SAM3 (about 3 GB; the policy server itself uses no GPU); access to [facebook/sam3](https://huggingface.co/facebook/sam3) on Hugging Face (gated: accept its license, then `hf auth login` or set `HF_TOKEN`); an OpenAI-compatible chat completions endpoint that serves `gpt-6.2-astra`, and its key (for the official evaluation, the contributors send both to the evaluators). The simulator side is the stock RoboDojo setup (Isaac Sim 5.1); the official task text needs RoboDojo `fbfbbcb` or later.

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
- Almost all of an episode's wall-clock time is model latency. `budget_s` caps the agent's time per episode at 90 minutes (time lost to endpoint failures is given back, up to one more budget), `max_turns` at 100 cells.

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

Any `deploy.yml` key below the standard ones can be overridden by a `HEXASHELL_<KEY>` variable. The keys: `api`, `api_base`, `api_key_file`, `ca_file`, `model`, `reasoning_effort`, `thinking_display`, `max_tokens`, `stream`, `history_reasoning`, `data_parallel_size`, `session_header` (the agent); `max_turns`, `budget_s`, `nudges`, `images_max`, `images_low`, `images_bytes_max`, `jpeg_quality`, `cell_cpu_s`, `cell_idle_s`, `cell_total_s` (limits of one episode); `sam3_url`; `poll_s`, `wrap_up_s`, `result_dir` (plumbing). Each is commented in `deploy.yml`.

### Self-hosted Qwen model (vLLM)

The policy also runs a Qwen model served by vLLM, such as our 27B model trained on HexaShell episodes. Two things differ from a hosted model.

- **Reasoning in the history.** The model is trained on whole conversations with their thinking. With `HEXASHELL_HISTORY_REASONING=1`, each reply's reasoning goes back with it in every later request (a `reasoning` field on the assistant message, which vLLM passes to the chat template as `reasoning_content`; the Qwen template renders it in every earlier turn). vLLM needs `--reasoning-parser qwen3` to return the reasoning apart from the reply.
- **One episode, one replica.** Every request resends the whole conversation, tens of thousands of tokens late in an episode, and each vLLM replica keeps its own prefix cache, so all requests of an episode should reach the same replica. Each episode has a name (its record's name and a random part), and there are three ways to keep it on one replica:
  - Several vLLM servers: list them in `HEXASHELL_API_BASE`, separated by commas. The name picks one replica; every request of the episode goes there. After a transient failure (no answer, 408, 409, 425, 5xx) the episode moves to the next replica and stays there. In `events.jsonl` each `request` line then carries its `replica` (the index in the list), and a `replica` line records each move.
  - One vLLM server started with `--data-parallel-size N`: set `HEXASHELL_DATA_PARALLEL_SIZE=N`. Every request carries `X-data-parallel-rank`, picked by the name and the same for the whole episode. Without it, vLLM's own balancer places each request by load, not by prefix.
  - A router in front of the replicas: set `HEXASHELL_SESSION_HEADER=1`, so that every request carries the name as `X-Session-Id`, and route on it, e.g. nginx `hash $http_x_session_id consistent;`. Only then is the header sent; a hosted endpoint never gets it.

The `config.env` lines are in `config.env.example`. One replica as we run it, on two 80 GB GPUs (one replica per GPU pair, ports 8280-8283):

```bash
vllm serve /path/to/checkpoint --served-model-name hexashell-27b --port 8280 \
  --tensor-parallel-size 2 --dtype bfloat16 --trust-remote-code \
  --max-model-len 262144 --max-num-seqs 32 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.85 \
  --enable-prefix-caching --enable-chunked-prefill \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": 96}'
```

`--limit-mm-per-prompt` must allow `images_max` (90) pictures per request. Our evaluations of the 27B model used `max_tokens` 16384 and reasoning effort `xhigh`, the chat template's default. With `--enable-prompt-tokens-details` vLLM also reports each request's cached prompt tokens (`cached` in `events.jsonl`), which shows whether the episode stays in its replica's cache. vLLM reports no reasoning tokens, so `reasoning` stays 0.

## Notes

- **Prompt.** The system prompt is `prompts/robodojo/01_rules.md` to `06_checking.md`: rules, world and robot, the `robot` API, seeing, moving, checking. It is the same for every task and holds no task workflows and no checker tolerances. The task card (`hexashell/runtime/card.py`) is built from the first observation: the instruction, RoboDojo's official Description and Scoring of the task verbatim (`obs["extra_info"]["detailed_instruction"]`; an older environment without the field gets the instruction only), the step budget, the start pose of both arms, and the three start pictures. The task's name is not shown to the model.
- **Model and inference settings.** `gpt-6.2-astra` at reasoning effort `xhigh`, `max_tokens` 32000, streamed. The model has two tools, `python` (run a cell) and `finish` (end the episode), with `tool_choice` `auto`. No sampling parameter is sent: temperature, top_p and the others are the endpoint's defaults. A self-hosted Qwen model: see "Self-hosted Qwen model (vLLM)" above.
- **Agent Track rules.** No task-specific notes, score ladders, demonstrations or code: every task uses the same system prompt and the same `robot` API. The task name reaches the policy only to name the episode's record.
- **Skill library.** None: there are no task skills and no skill files. The model's only tools are `python` and `finish`; inside a cell it uses the `robot` API (`prompts/robodojo/03_api.md`), the same for every task.
- **What the agent sees.** The three RGB images, joint angles, gripper openings and end-effector poses of the official observation, the official task text above, and the episode's step count and step limit (below). Positions are measured from the colour images: a pixel defines a ray through the camera model (`hexashell/vision/cameras.py`: fixed intrinsics and head-camera pose, wrist cameras from the reported end-effector pose), intersected with a measured plane or with the same point seen by another camera; SAM3 finds the objects' outlines. The robot's own pixels are masked with a model of its links (`hexashell/assets/`).
- **Sandbox.** The model's cells run in a separate process confined by Landlock and seccomp (`hexashell/kernel/`): it can read only the Python installation, `hexashell/` and system libraries, write only its episode workspace, and cannot open network connections, start programs or signal other processes. The API key is held by the policy server and never reaches it.
- **Episode loop (`deploy.py`).** It differs from `demo_policy/deploy.py` in four ways:
  1. `get_action` may answer "wait" while the model is still working (after `poll_s` seconds without an action); the loop asks again and the simulator does not step meanwhile.
  2. An empty answer means the agent has finished. The loop then ends the episode: it marks the running environment as not yet successful and calls `is_episode_end()`, so RoboDojo's final check judges the scene as it stands (the same check as at the step limit).
  3. Each observation carries `additional_info["hexashell"]`: the task name (for the record's name only), the step count and step limit (shown to the agent, which budgets its motions with them), and whether the client renders the pictures of the current state (older RoboDojo clients hand out the previous frame). Nothing else of the simulator is sent: no seed, layout or scene state.
  4. When the episode is over, the loop tells the policy server through the standard `trial_end` call, with the status of item 3; RoboDojo's success and score are not read.
- **Images.** `model.py` decodes nothing: it receives the RGB arrays the policy server has decoded, and no XPolicyLab trajectory bits or datasets are read or written. Inside the policy, the pictures shown to the model are encoded as JPEG with PIL from those RGB arrays (`hexashell/vision/overlay.py`), the record keeps JPEG copies, and the SAM3 service and its client exchange the policy's own pictures and masks as PNG or raw RGB (`services/sam3_server.py`, `hexashell/vision/sam3_client.py`). These are the grep hits for `np.frombuffer` and `Image.open`; there is no `cv2.imencode`, `cv2.imdecode` or channel swap.
- **Provenance.** `hexashell/`, `services/`, `scripts/sam3_service.sh` and `prompts/robodojo/` are the RoboDojo agent of HexaShell-1.5 at commit `9b39f6e`, plus the RoboDojo part of four later commits: `2dfa05e` (after a carry, a re-measure looks where the hand set the object down: `hexashell/robot/host.py`, `hexashell/vision/scene.py`), `23a7fdc` (the picture window: at most 90 pictures and 10 MB of them as sent, was 20: `hexashell/runtime/conversation.py`, `hexashell/runtime/episode.py`), `22f7ffb` (the Agent Track rules: the official task text in the task card and no task name, `hexashell/runtime/card.py`, `hexashell/state.py`, and the system prompt in `prompts/robodojo/`) and `26cd49f` (a byte-order mark opening an event stream is dropped: `hexashell/runtime/llm.py`). Left out: the ports to other benchmarks. Changed here: the defaults of `api_base`, `model`, `reasoning_effort` and `max_tokens` (`hexashell/runtime/episode.py`, as in `deploy.yml`) and of the SAM3 checkpoint path (`services/sam3_server.py`), the machine paths in `scripts/sam3_service.sh` (now read from `config.env`), the record names (`hexashell/runtime/records.py`, `hexashell/xpl/adapter.py`: the seed is now the policy server's argument, and the layout index is no longer sent), the line endings of `hexashell/assets/X5A.urdf`, the start in UTC of each request in the record (`hexashell/runtime/llm.py`), the table, the arm bases, the gripper and the cameras, now computed from RoboDojo's public configuration with the files named in `hexashell/world.py` and `hexashell/vision/cameras.py` (also `hexashell/motion/rig.py`), and a single motion speed (`hexashell/motion/ik.py`, `hexashell/motion/driver.py`; the `motion` key and its three profiles are gone). Added here: several replicas in `api_base` with each episode kept on one, `data_parallel_size`, and `session_header` (the episode's name as `X-Session-Id`, for a router) (`hexashell/runtime/llm.py`, `hexashell/runtime/episode.py`). `hexashell/assets/X5A.urdf` is a copy of the ARX X5 robot description in RoboDojo's assets (MIT), and `hexashell/assets/robot_model.npz` holds triangles derived from its meshes.
- Data processing and training are unsupported.
