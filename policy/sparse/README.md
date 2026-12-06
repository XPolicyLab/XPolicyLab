# sparse

**Contributor:** sparse-team (THU) | **Paper:** technical report planned for release by 7 January 2027 | **arXiv:** - | **Original code:** -

sparse is an Agent-track policy for RoboDojo. A general multimodal model plans gripper poses as world-frame
points, and a fixed controller turns them into joint motion. At the start of every episode a separate model call
studies the official demonstrations of the current task and writes a summary that is used in that episode only.
Depth is estimated from the RGB cameras by a stereo model; the simulator's depth is never requested. The adapter
is evaluation-only: there is no training stage and no policy checkpoint.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Placeholders used below:

| Placeholder | Meaning |
| --- | --- |
| `<ENV_ROOT>` | any empty folder; the five Python environments are created in it (about 22 GB) |
| `<MODEL_ROOT>` | any empty folder; the two perception models are downloaded into it (about 6.8 GB) |
| `<DATASET_ROOT>` | folder that holds the official demonstration dataset (about 112 GB) |
| `<GPU>` | a GPU index |

Unless stated otherwise, commands are run from the `XPolicyLab` folder of the RoboDojo checkout.


**Requirements**

- Linux x86_64 with NVIDIA GPUs
- `python3.11` and `python3.12` on the PATH (or their paths in `PYTHON311` and `PYTHON312`)
- Docker, with the image `ubuntu:24.04` (sandbox of the model's Python tool)
- `ffmpeg` with an AV1 decoder (libdav1d) on `/usr/bin:/bin`, or its path in `SPARSE_FFMPEG`
- The official RoboDojo simulator environment, installed as described in the RoboDojo README

**Step 1. Python environments**

```bash
bash policy/sparse/install.sh <ENV_ROOT>
```

This creates five environments from the pinned `requirements-*.txt` files (about 10 GB downloaded):

| Environment | Python | Used by |
| --- | --- | --- |
| `sparse-policy` | 3.11 | policy server and motion controller (GPU, CuRobo) |
| `sparse-agent` | 3.11 | model API loop |
| `sparse-demo` | 3.11 | reading the demonstration dataset |
| `sparse-sam3` | 3.12 | segmentation service |
| `sparse-stereo` | 3.12 | stereo depth service |

The script needs the official PyPI index (some mirrors lag behind and miss recent versions), the PyTorch index
(already named in the requirement files) and GitHub (two pinned repositories: `NVlabs/curobo`,
`facebookresearch/sam3`).

The script only runs the commands below; they can also be typed by hand, one environment at a time. Each
environment is a plain `venv` (no conda needed) built from one requirement file:

```bash
# sparse-policy (Python 3.11)
python3.11 -m venv <ENV_ROOT>/sparse-policy
<ENV_ROOT>/sparse-policy/bin/python -m pip install --upgrade pip
<ENV_ROOT>/sparse-policy/bin/python -m pip install -r policy/sparse/requirements-sparse-policy.txt
<ENV_ROOT>/sparse-policy/bin/python -m pip install -e .
```

```bash
# sparse-agent (Python 3.11)
python3.11 -m venv <ENV_ROOT>/sparse-agent
<ENV_ROOT>/sparse-agent/bin/python -m pip install --upgrade pip
<ENV_ROOT>/sparse-agent/bin/python -m pip install -r policy/sparse/requirements-sparse-agent.txt
<ENV_ROOT>/sparse-agent/bin/python -m pip install -e .
```

```bash
# sparse-demo (Python 3.11)
python3.11 -m venv <ENV_ROOT>/sparse-demo
<ENV_ROOT>/sparse-demo/bin/python -m pip install --upgrade pip
<ENV_ROOT>/sparse-demo/bin/python -m pip install -r policy/sparse/requirements-demo.txt
<ENV_ROOT>/sparse-demo/bin/python -m pip install -e .
```

```bash
# sparse-sam3 (Python 3.12)
python3.12 -m venv <ENV_ROOT>/sparse-sam3
<ENV_ROOT>/sparse-sam3/bin/python -m pip install --upgrade pip
<ENV_ROOT>/sparse-sam3/bin/python -m pip install -r policy/sparse/requirements-sam3.txt
```

```bash
# sparse-stereo (Python 3.12)
python3.12 -m venv <ENV_ROOT>/sparse-stereo
<ENV_ROOT>/sparse-stereo/bin/python -m pip install --upgrade pip
<ENV_ROOT>/sparse-stereo/bin/python -m pip install -r policy/sparse/requirements-stereo.txt
```

`pip install -e .` installs XPolicyLab itself from this checkout; the first three environments import it, the
two perception environments do not need it.

Check that the installation worked (each line should print without an error):

```bash
<ENV_ROOT>/sparse-policy/bin/python -c "import torch, curobo, XPolicyLab; print(torch.__version__, torch.cuda.is_available())"
<ENV_ROOT>/sparse-agent/bin/python -c "import cv2, pydantic, websockets, XPolicyLab; print('ok')"
<ENV_ROOT>/sparse-demo/bin/python -c "import pandas, pyarrow, cv2, XPolicyLab; print('ok')"
<ENV_ROOT>/sparse-sam3/bin/python -c "import torch, sam3; print(torch.__version__, torch.cuda.is_available())"
<ENV_ROOT>/sparse-stereo/bin/python -c "import torch, numpy; print(torch.__version__, numpy.__version__, torch.cuda.is_available())"
```

**Step 2. Perception models**

```bash
bash policy/sparse/tools/download_models.sh <MODEL_ROOT>
```

Downloads the SAM 3 weights and the FoundationStereo code and checkpoint; every file is checked against a pinned
SHA-256 and the script stops on a mismatch.

**Step 3. Docker image**

```bash
docker pull ubuntu:24.04
```

**Step 4. Official demonstration dataset**

The policy reads the official demonstrations at test time. If the dataset is already on the machine, skip the
download and only note its path. Otherwise download the folder `data/RoboDojo_lerobot_v30_video` of the official
Hugging Face dataset `RoboDojo-Benchmark/RoboDojo`:

```bash
huggingface-cli download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --include "data/RoboDojo_lerobot_v30_video/*" --local-dir <DATASET_ROOT>
```

The folder to use later is the one that directly contains `data/`, `meta/` and `videos/`, here
`<DATASET_ROOT>/data/RoboDojo_lerobot_v30_video`.

**Step 5. Camera matrices in the evaluator configuration**

In `env_cfg/arx_x5.yml` of the RoboDojo checkout, under `observation` → `vision`, set:

```yaml
  vision:
    depth: false
    intrinsic_matrix: true
    extrinsic_matrix: true
```

Depth stays disabled. Without the two camera matrices the policy stops at the first observation with
`Missing authorized calibration`.

## Data Processing

Not applicable. There is no `process_data.sh`: the policy reads the official demonstrations directly at test time (LeRobot v3.0 video export of the official dataset, used as released; see Step 4 of Installation) and never writes derived data that outlives an episode.

## Training

Not applicable. This is an eval-only adapter: there is no local training, no learned policy checkpoint and no `train.sh`.

## Evaluation

### Model API Access

The planning model is a third-party API model. **No API key is stored in this repository.**

1. Contact us privately: sparse-team, tyy24@mails.tsinghua.edu.cn.
2. We send a key for the evaluation directly to the evaluators.
3. Set it as an environment variable on the machine that runs the policy server, and nowhere else:

```bash
export SPARSE_API_KEY=<key received from us>
```

Do not write the key into any file of the checkout. If the evaluation machines cannot reach the endpoint in
`config/agent.json` (`https://api.openai.com/v1`), tell us and we will provide a reachable address:

```bash
export SPARSE_API_BASE_URL=<address received from us>
```

### Running the evaluation

Supported configuration: `RoboDojo` / `arx_x5` / `joint`, 25 Hz, one simulator per policy server.

**Step 1. Start the two perception services** (once per machine; they serve all tasks and keep running)

```bash
# segmentation service, port 18800
CUDA_VISIBLE_DEVICES=<GPU> <ENV_ROOT>/sparse-sam3/bin/python -u policy/sparse/perception/sam3_server.py \
  --port 18800 --checkpoint <MODEL_ROOT>/sam3/sam3.pt
```

```bash
# stereo depth service, port 18810
cd policy/sparse/perception
CUDA_VISIBLE_DEVICES=<GPU> <ENV_ROOT>/sparse-stereo/bin/python stereo_server.py \
  --port 18810 --model-root <MODEL_ROOT>/FoundationStereo
```

**Step 2. Set the environment variables** (in the shell that starts the evaluation)

```bash
export SPARSE_API_KEY=<key received from us>
export SPARSE_AGENT_PREFIX=<ENV_ROOT>/sparse-agent
export SPARSE_DEMO_PYTHON=<ENV_ROOT>/sparse-demo/bin/python
export SPARSE_DEMO_DATASET=<DATASET_ROOT>/data/RoboDojo_lerobot_v30_video
```

**Step 3. Run**

One task, with the official entry (from the RoboDojo root):

```bash
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/sparse --task stack_bowls \
  --ckpt api --action-type joint --policy-env <ENV_ROOT>/sparse-policy --eval-env RoboDojo \
  --policy-gpu <GPU> --env-gpu <GPU>
```

The full benchmark:

```bash
bash scripts/robodojo.sh benchmark --policy-dir XPolicyLab/policy/sparse \
  --ckpt api --action-type joint --policy-env <ENV_ROOT>/sparse-policy --eval-env RoboDojo \
  --policy-gpu <GPU> --env-gpu <GPU> --run-id <RUN_ID>
```

The same through the adapter's own script (from the `XPolicyLab` folder):

```bash
# bash policy/sparse/eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
#   <policy_gpu_id> <env_gpu_id> <policy_env> <eval_env_conda_env>
bash policy/sparse/eval.sh RoboDojo stack_bowls api arx_x5 joint 0 0 1 <ENV_ROOT>/sparse-policy RoboDojo
```

`api` is a label, not a checkpoint file; always pass `--ckpt api --action-type joint`.

**What to expect**

- An episode takes 59 minutes on average (23 to 100 minutes depending on the task). Planning one action can take
  several minutes; no control step is consumed while waiting, and the evaluator's timeout does not need to be
  raised.
- The four Agent Track dimensions are 1700 episodes, about 1700 GPU-hours. Please read "Scheduling across GPUs"
  below before placing tasks on GPUs: an unbalanced placement can exceed three days.
- If the model API becomes unavailable (key rejected, balance used up, endpoint unreachable), the policy service
  stops instead of recording failed episodes. After the API is available again, rerun the same `benchmark`
  command with the same `--run-id` and add `--resume`.

If any step fails, please contact us and we will help at once.

### Waiting for plans

The deployment loop asks the policy server in bounded waits (`poll_action`, 45 s by default,
`SPARSE_POLL_SECONDS`) until the plan is ready.

### Scheduling across GPUs

Episodes are long and their length differs by a factor of four between tasks, so how tasks are placed on GPUs
decides the total evaluation time. In our local run of the four Agent Track dimensions (1700 episodes, one
simulator per GPU) an episode took 59 minutes on average, about 1700 GPU-hours in total. On 24 simulators
(3 × 8 × 1) this is about 71 hours **only if the load is balanced**.

**Do not run all layouts of one task one after another on a single GPU.** A 50-layout task then takes between
20 hours (`stack_blocks`: 25 layouts, 10 hours) and 84 hours (`fill_pen_holder`), so some GPUs finish on the first
day while others are still running after the third.

Recommended:

1. Run one simulator per GPU, and start the two perception services once per machine.
2. Split each task into parts of a few consecutive layouts (we used 5) and treat every part as one job, with a
   fixed `--run-id` per part.
3. Put all jobs in one queue, longest task first, and let every GPU take the next job when it becomes free,
   instead of assigning tasks to GPUs in advance.
4. If parts are not possible, balance whole tasks by expected GPU-hours (table below × number of layouts), not by
   task count, and give the slowest tasks a GPU of their own from the start.

Mean wall-clock minutes per episode in our local run (planning time dominates; it varies with API latency):

| Minutes | Tasks |
| --- | --- |
| 85–100 | `fill_pen_holder`, `sweep_blocks`(+`_random`), `play_stacking_toy`, `imitate_sorting_sequence`, `pack_objects_into_box_random`, `fasten_screws`, `make_toast_random`, `build_tower` |
| 60–80 | `hang_mugs`(+`_random`), `pack_objects_into_box`, `play_Xylophone`, `make_toast`, `organize_table`, `store_laptop_and_headphones`(+`_random`), `classify_objects`, `arrange_largest_number_random` |
| 40–60 | `sort_nesting_dolls_by_size`(+`_random`), `plug_in_charger`, `cover_blocks`, `put_bottles_into_dustbin`, `swap_blocks`, `insert_tubes`, `play_tic_tac_toe`, `arrange_largest_number`, `insert_key`, `fill_egg_holder`, `swap_T`, `pour_balls_into_vase`, `stack_bowls`(+`_random`), `fold_clothes`(+`_random`), `make_kong` |
| 23–36 | `deposit_coin`, `press_by_number`, `push_T`(+`_random`), `pour_liquid_into_cup`(+`_random`), `match_and_pick_from_conveyor`, `stack_blocks`(+`_random`) |

## Model Assets

| Asset | Source | How it is used |
| --- | --- | --- |
| Planning model | third-party API, `gpt-6.2-sol`, `reasoning_effort: max` (`config/agent.json`) | planning, demo study, checkpoints |
| SAM3 | code `facebookresearch/sam3` at commit `f92a5ef`; weights `facebook/sam3` `sam3.pt` (ModelScope, or Hugging Face with `HF_TOKEN`), SHA-256 `9999e234…` | segmentation tool, same for all tasks |
| FoundationStereo | code `NVlabs/FoundationStereo` at commit `6e88068`; checkpoint `23-51-11` (ViT-L) `model_best_bp2.pth`, SHA-256 `60e79bde…` | depth from RGB, same for all tasks |
| Official demonstrations | `RoboDojo-Benchmark/RoboDojo` on Hugging Face, `data/`, LeRobot v3.0 video export (about 112 GB) | read at the start of each episode, selected by task name |

**Third-party model disclosure.** Planning, the demonstration study and the checkpoint review all call one
third-party closed-source model through its API; no weights of it are held or released by us.

| Item | Value |
| --- | --- |
| Provider and endpoint | OpenAI, Responses API, `https://api.openai.com/v1` |
| Model identifier | `gpt-6.2-sol` (sent as the `model` field of every request) |
| Version pinning | The identifier above is the only version selector we use; we do not have a dated snapshot identifier. The responses return the same string in their `model` field. This is a limitation: a provider-side change behind the identifier cannot be excluded by us |
| Reasoning effort | `max` for planning and the demonstration study; `low` for the checkpoint review |
| Output limit | `max_output_tokens: 49152` |
| Sampling | provider defaults; no temperature or top-p is set |
| Tool calls | function tools only (`submit_trajectory`, `run_python`, `view_image`, `end_attempt`; `checkpoint_decision`; `submit_episode_demo_summary`); no provider-hosted tools, no web access |
| Other request settings | `stream: false`, `store: false`, `parallel_tool_calls: false` |

Consistency across tasks and runs: every episode uses the same `config/agent.json`; the request and the raw
response of every call (including the returned `model`, response id, creation time and request id) are archived
under `runs/sparse/<run_uuid>/.../api/`, so the model string and the dates of all calls can be checked. If the
returned `model` field or the behaviour of the API changes during an evaluation, we will report it to the
Committee.

`tools/download_models.sh` fetches the SAM3 weights and the FoundationStereo code and checkpoint, and stops on any
SHA-256 mismatch. The FoundationStereo checkpoint is taken from the Hugging Face copy
`shriarul5273/FoundationStereo_models`; NVlabs publishes the same checkpoint folder through the link in its
repository README. The script makes two one-line edits to the FoundationStereo code so that the backbones are
built without downloading pretrained weights (the checkpoint already contains them): DINOv2 is loaded from the copy
inside the repository, and EdgeNeXt is created with `pretrained=False`. Both models are under their own research
licences (SAM License; NVIDIA licence of FoundationStereo); their weights are not redistributed with this adapter.

Bundled with the adapter:

| Location | Purpose |
| --- | --- |
| `assets/prompts/` | planning, checkpoint and geometry prompts, tool description, and the demonstration-study skill (identical for all tasks) |
| `assets/geometry/` | reference documents copied into the Python-tool workspace |
| `controller/calibration/` | X5 robot model, CuRobo configuration, collision spheres |

The adapter contains no task-specific prompt, memory, workflow or trajectory, and no control-step limits.

## Configuration

`deploy.yml` holds the standard XPolicyLab fields and the policy budgets. `config/agent.json` is the model
configuration; another file can be selected with `SPARSE_AGENT_CONFIG`.

| Variable | Default | Meaning |
| --- | --- | --- |
| `SPARSE_API_KEY` | required | API credential (environment only; provided privately, see Model API access) |
| `SPARSE_API_BASE_URL` | from `config/agent.json` | HTTPS endpoint |
| `SPARSE_AGENT_PREFIX` | active environment | Python prefix of the model API loop |
| `SPARSE_DEMO_DATASET` | `datasets/RoboDojo_lerobot_v30_video` in the adapter | official demonstration dataset |
| `SPARSE_DEMO_PYTHON` | current interpreter | Python with pandas/pyarrow/OpenCV |
| `SPARSE_FFMPEG` | `ffmpeg` | ffmpeg with AV1 decoding |
| `SPARSE_DEPTH_SOURCE` | `stereo` | depth from the stereo service |
| `SPARSE_STEREO_URL` | `http://127.0.0.1:18810` | stereo service |
| `task_tools.sam3_url` (config) | `http://127.0.0.1:18800` | segmentation service |
| `SPARSE_WALL_SECONDS` | `18000` | wall-clock budget per episode (set by `setup_eval_policy_server.sh`; it overrides `wall_seconds` in `deploy.yml`) |
| `SPARSE_POLL_SECONDS` | `45` | longest single wait of `poll_action` |
| `SPARSE_STOP_ON_API_FAILURE` | `1` | stop the policy service when the model API is unavailable (see Notes) |

## Notes

- Each episode starts from the same frozen files with an empty memory; nothing is carried to another episode.
- The policy uses RGB images, robot state, camera intrinsics/extrinsics and the official task text. It does not
  read simulator depth, hidden state, scores or checker results.
- Runs are archived under `runs/sparse/<run_uuid>/` (observations, model requests and responses, tool output).

- **API outage and resume.** When the model API rejects the credential or account (for example HTTP 401/403), or stays unreachable for the whole recovery window, the policy service exits instead of ending the episode, so the episode is not written to `_result.json` as a failure. After the API is available again, rerun the same `robodojo.sh benchmark` command with the same `--run-id` and `--resume`: finished tasks are skipped and the interrupted task continues from its first unfinished layout. The simulator client keeps trying to reconnect after the service exits; stop it before resuming. Set `SPARSE_STOP_ON_API_FAILURE=0` to end the episode instead.

- **Demonstration study at test time.** After the evaluator has started an episode and the first observation has arrived, a separate model call reads the official demonstrations of the current task (statistics over all of them and several in detail) and writes an operation summary. The summary is added to the planner's first observation and is used in this episode only. Nothing is prepared before the episode starts and nothing is kept after it ends.
- **Demonstration study retry.** If the demonstration-study call fails (for example the provider returns an incomplete response), it is repeated inside the same episode with the same material and prompt, at most two more times (`demo_study.retries`). The environment is not reset and no control step is used while waiting. Errors that a retry cannot fix (rejected credential or account, API unreachable for the whole recovery window) are not retried. If all attempts fail, the episode continues without a summary and `demo_study/record.json` records every attempt.
- **Task text.** The only task-conditioned text is the official Detail Description that the evaluator supplies in `obs["extra_info"]["detailed_instruction"]` at the start of the episode. It is passed to the model verbatim; the adapter stores no task descriptions, and an episode without this field is refused. The text received is archived in the run directory as `official_detail_description.txt`.
- **Model settings.** Planning and the demonstration study use reasoning effort `max`; the mid-action checkpoint review uses `low` (`checkpoint_effort`). Both use the same model.
- **Demonstration data.** `learning/demos.py` holds an index of where each task's episodes start in the official dataset (first episode index and a phrase of the instruction, checked against the dataset). It selects which official demonstrations are read; it contains no summaries, plans or actions. Summaries are generated after the episode starts and are not kept.

- **Agent-track materials.** `docs/` holds the materials required for the Agent Track: `APPROACH.md` (method), `COMMITMENT.md`, `SKILL_LIBRARY.md` (description and inventory of the general skill library), `EVALUATION_LOG.md` with `sample_episode/` (local evaluation log and one complete episode record) and `LOCAL_RESULTS_summary.md` (output of the official `summarize`).

### What the library does not contain

- No skill, prompt section, code path or parameter set selected by task name, task id, seed or layout.
- No stored trajectories, waypoints, target coordinates or object identities.
- No summaries or plans from earlier episodes; plans made in an episode are not added to the library.
