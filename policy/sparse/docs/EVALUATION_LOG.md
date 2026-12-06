# sparse — Evaluation Log (local evaluation)

This log describes the local evaluation whose results are in `LOCAL_RESULTS_summary.md`: what was evaluated, how
it was run, what was recorded for every episode, and where the intermediate records and trajectories are. One
complete episode record is attached as an example in `sample_episode/`.

## 1. System evaluated

| Item | Value |
| --- | --- |
| Policy | `sparse` (`policy/sparse`), one frozen version for all tasks |
| Planning model | third-party API model `gpt-6.2-sol`; reasoning effort `max` for planning and the demonstration study, `low` for the checkpoint review; `max_output_tokens` 49152 |
| General skill document | `assets/prompts/demo_study_skill.md`, SHA-256 `c7ad8a95fd1eed9e…` |
| Planning prefix (system prompt + tool definitions) | SHA-256 `96758f26851f0d108ff0a8a1434742f7470fe4d7680ae2bc5bae3ce013f76895`, recorded in every episode |
| Segmentation | SAM 3, `facebookresearch/sam3` at commit `f92a5ef`, released weights |
| Depth | FoundationStereo, `NVlabs/FoundationStereo` at commit `6e88068`, released checkpoint `23-51-11` |
| Motion planning | CuRobo, `NVlabs/curobo` at commit `895c651` |
| Evaluator | official RoboDojo simulation code, with camera intrinsics and extrinsics enabled in `env_cfg/arx_x5.yml`; simulator depth disabled |

The planning prefix is the complete fixed text and tool list sent to the planning model. Its hash was written to
the archive of every episode; it is the same value in all of them, for all 46 task configurations.

## 2. Procedure

- Scope: the four dimensions of the Agent Track, one seed (seed 0). 46 task configurations, 1700 episodes:
  Precision 8 × 50, Memory 6 × 50, Long-Horizon 8 × 50, Generalization 24 × 25.
- Entry: the official `scripts/robodojo.sh eval` with `--ckpt api --action-type joint`, robot `arx_x5`.
- Dates: 4–6 December 2026.
- Hardware: six servers, each with 8 NVIDIA RTX 4090 GPUs; one simulator and one policy server per GPU; the two perception
  services were started once per machine.
- At the start of every episode the agent is reset to its initial design and memory; it then receives the official
  Detail Description of the task from the evaluator.
- Scores and success flags are the ones written by the official evaluation code to `_result.json`; the summary was
  produced by the official `scripts/robodojo.sh summarize`.

## 3. Results

| Dimension | Success rate (%) | Score |
| --- | ---: | ---: |
| Generalization | 67.00 | 72.90 |
| Precision | 60.00 | 67.44 |
| Long-Horizon | 63.25 | 76.45 |
| Memory | 94.00 | 95.27 |
| **Average of the four dimensions** | **71.06** | **78.01** |

Per-task numbers are in `LOCAL_RESULTS_summary.md`. In that file the "Progress" column counts three seeds and the
Open dimension, which the Agent Track does not require; the four dimensions above are complete for one seed.

## 4. Run statistics

Averages over the completed episodes in the archives:

| Quantity | Mean per episode |
| --- | ---: |
| Wall-clock time | 59.6 min |
| Control steps executed | 682 |
| Action groups executed | 33.7 |
| Planning calls to the model | 61.1 |
| Demonstration-study calls (one study per episode) | 19.2 |
| Checkpoint-review calls | 12.6 |

In total about 158,000 model calls and about 1,700 GPU-hours. Mean time per episode by task is given in the
README ("Scheduling across GPUs").

## 5. What is recorded for every episode

Each policy server writes `runs/sparse/<run_uuid>/` with one folder per episode,
`sessions/<episode_uuid>/`. Nothing in it comes from the simulator's internal state: the policy only receives the
standard observations.

| File or folder | Content |
| --- | --- |
| `episode.json` | Task name, limits and start time of the episode |
| `official_detail_description.txt` | The official task text exactly as received from the evaluator |
| `planning_prefix.json` | The fixed system prompt and tool definitions, with their SHA-256 |
| `demo_study/` | The demonstration study of this episode: which official demonstrations were read, the material built from them, the summary written by the model (`summary.md`) and the status of each attempt (`record.json`) |
| `observations/obs_XXXXX/` | Every observation given to the model: the three RGB images, robot state (`observation.json`), and the depth estimate made from RGB |
| `api/NNNNN_<kind>_obs_XXXXX/` | Every model call, in order: the request, the raw response, HTTP status and timing. `<kind>` is `demo_study`, `plan` or `checkpoint` |
| `tools/`, `sandbox/` | Code run by the model in its Python tool and what it printed or saved; images it opened |
| `plan_check/` | Dry-run checks of plans requested by the model |
| `checkpoint_reviews/` | Decision (CONTINUE or REPLAN) and reason of every checkpoint review |
| `history_journal/`, `conversation_state.json`, `latest_memory.json` | The planning conversation as it grew, which rounds were in the model's context, and the model's latest note to itself |
| `execution.jsonl` | **The executed trajectory.** One line per event: every submitted plan, every action group started and completed, and for every control step the commanded joint targets, the measured joint positions, the gripper commands and the tracking error |
| `END.json` | How the episode ended on the policy side: control steps used, action groups completed, wall time. The official result is not available to the policy |

The evaluator's own output is separate: `eval_result/RoboDojo/<task>/sparse/.../_result.json` (success and score
of every episode) and three videos per episode (head and two wrist cameras).

## 6. Sample episode

`sample_episode/` contains the record of one complete episode of `stack_blocks`, run through the official entry
with the submitted code:

| File | Content |
| --- | --- |
| `episode.json`, `END.json` | Start and end records |
| `official_detail_description.txt` | Official task text received |
| `demo_study/summary.md`, `demo_study/record.json` | The summary written from the official demonstrations in this episode, and the study record |
| `checkpoint_reviews/` | The seven checkpoint decisions with their reasons |
| `latest_memory.json` | The model's last note to itself |
| `execution.jsonl` | The full executed trajectory (291 control steps) |

Course of this episode: the demonstration study took about 11 minutes (20 model calls, 19 of them running code
on the demonstration data). The planner then submitted 13 plans in 31 planning calls, executed 19 action groups
in 291 control steps (11.6 s of simulated time), and passed 7 checkpoint reviews, all CONTINUE. Wall time was
20.7 minutes. The episode was a success with full score.

The images, model requests and responses, and tool outputs of this episode are not attached because of their
size (about 0.5 GB); they are in the full archive.

## 7. Full archives

The complete archives of all episodes are kept on our evaluation machines: about 1.7 TB of run archives (Section
5) and the evaluator's videos. They are too large to attach. They will be provided to the Committee on request
and released as required by the protocol.
