# Third-party code

InnerLoop is built on Q0-Preview. Smaller parts follow or come from RoboDojo, RoboDojo's cuRobo fork, PyRUA-Lean,
XPolicyLab and RPent. This file says, file by file, what comes from where and what was changed.

Licence texts in this folder: `LICENSE.Q0-Preview.Apache-2.0`, `LICENSE.RoboDojo.MIT`, `LICENSE.cuRobo.Apache-2.0`,
`LICENSE.cuRobo.assets`.

## Q0-Preview

Q0-Preview (Qoo Tech) is released in the XPolicyLab repository under the Apache License, Version 2.0
(`LICENSE.Q0-Preview.Apache-2.0`, a copy of its `LICENSE`).

- Upstream: https://github.com/XPolicyLab/XPolicyLab/tree/main/policy/Q0_Preview
- The copy this file was checked against: XPolicyLab commit `6baccd57ff958570d0db1588370289ee36c8bb70`
  (2026-11-04).

Derived parts are in `innerloop/base`, `innerloop/planner`, `innerloop/lab/stub_policy`, `robodojo/policy`,
`robotwin/` and `robovolo/`.

The Python and shell files of the first table carry a header that names the source file and states what was changed
(the settings files `deploy.yml` carry a comment). Data files and the texts the planner reads verbatim cannot carry
one and are covered by this table alone: `prompt.md`, `geometry_context.md`, `checkpoint_prompt.md`, the workspace
`geometry_*.md`, the URDF, `curobo.yml`, the spheres and `provenance.json`. The three files of the second table take
only a helper and carry no header.

### Files derived from a Q0-Preview file

| InnerLoop file | Q0-Preview source | Change |
|---|---|---|
| `robodojo/policy/model.py` | `model.py` | the planner process is started by the policy itself (`innerloop.planner.agent`, codex over MCP) instead of a separate supervisor; `get_action` answers "wait" while no action is ready, so that the official client's 120 s request timeout holds; the control-step limit comes from the evaluator (`deploy.py`); camera matrices missing from the observation are computed on the policy side; episodes are recorded in the InnerLoop format |
| `robotwin/policy/model.py` | `model.py`, through `robodojo/policy/model.py` | the robot body is RoboTwin's (`robotwin.body`: table, cameras, gripper scale); the task brief is the instruction only (`robotwin.brief`); the step limit comes only from the environment's status block; `prepare_case` is accepted and dropped |
| `robovolo/policy/model.py` | `model.py`, through `robotwin/policy/model.py` | the robot body is RoboVoLo's (`robovolo.body`: one Franka arm with a Robotiq 2F-85, its cameras and table); the observation has one arm; the task brief is the instruction only (`robovolo.brief`); the planner reads the platform's own geometry texts (`platform_assets`) |
| `robodojo/policy/deploy.py` | `deploy.py` | `get_action` is asked again while the policy answers "wait" (no action, no simulator step); every observation carries the episode's step count and step limit under `additional_info["innerloop"]` and nothing else. Both additions follow PyRUA-Lean's adapter (see "PyRUA-Lean" below) |
| `robodojo/policy/eval.sh` | `eval.sh` | the same sequence written compactly (free port, server, wait for the server, client, cleanup of both process groups); no long request timeout is exported, because the policy answers "wait" |
| `robodojo/policy/setup_eval_policy_server.sh` | `setup_eval_policy_server.sh` | the policy environment is a virtualenv directory or a Python binary (no `tools/activate_env.sh`); XPolicyLab's `setup_policy_server.py` is started in every mode (Q0-Preview starts its supervisor `tools/policy_service.py` outside debug mode); the InnerLoop tree is put on `PYTHONPATH` |
| `robodojo/policy/setup_eval_env_client.sh` | `setup_eval_env_client.sh` | the evaluation environment is a virtualenv directory, a Python binary or a conda environment; the debug client and RoboDojo's `scripts/eval_policy.sh` are called directly instead of through XPolicyLab's `utils/setup_env_client.sh` |
| `robodojo/policy/install.sh` | `install.sh` | rewritten: links this policy shell into a RoboDojo checkout as `XPolicyLab/policy/InnerLoop` and checks the imports of the policy environment; installs nothing |
| `robodojo/policy/deploy.yml`, `robotwin/policy/deploy.yml`, `robovolo/policy/deploy.yml` | `deploy.yml` | the standard XPolicyLab fields and Q0-Preview's budget keys (`run_root`, `max_plans`, `wall_seconds`, `turn_seconds`, `checkpoint_seconds`) with InnerLoop's values (60 rounds, 5400 s, 900 s, 60 s; Q0-Preview: 100, 10800 s, 3600 s, 60 s); the planner, conversation, sandbox and reviewer settings are InnerLoop's |
| `innerloop/lab/stub_policy/deploy.py` | `deploy.py` | the same loop for a policy without a planner; the payload-free `trial_end` is sent from a `finally` block |
| `innerloop/lab/stub_policy/model.py` | `model.py` | the skeleton of the shell is kept (arx_x5 / joint only, one environment per server, `update_obs` before `get_action`, the hold-still answer of Q0-Preview's debug branch); every `get_action` answers `chunk` copies of the observed joint state; a minimal episode record is written; no backend, no planner |
| `innerloop/lab/stub_policy/deploy.yml` | `deploy.yml` | the standard XPolicyLab fields; `action_type: joint`; `chunk` |
| `innerloop/lab/stub_policy/setup_eval_policy_server.sh` | `setup_eval_policy_server.sh` | the debug branch only: XPolicyLab's `setup_policy_server.py` with the same overrides; the policy environment is a virtualenv directory or a Python binary; no supervisor |
| `innerloop/lab/stub_policy/setup_eval_env_client.sh` | `setup_eval_env_client.sh` | RoboDojo's `scripts/eval_policy.sh` is called directly with the standard client arguments; the evaluation environment is a virtualenv directory or a Python binary |
| `innerloop/base/episode.py` | `runtime/episode.py` | the task text is the evaluator's own (the instruction and the official task description; Q0-Preview's task cards and `task_reference.json` are not used); writes the InnerLoop record and starts the planner process itself; images as JPEG only; the end of an episode is classified as finish / end_attempt / budget / error; budgets default to 60 rounds and 90 minutes; the execution record carries the measured gripper gap and possession; while a planning request is open the episode answers the planner's dry-run checks and executes single groups asked from the planner's code, publishing a snapshot observation after each; a platform whose evaluator supplies no description gives the episode its own brief |
| `innerloop/base/protocol.py` | `runtime/protocol.py` | package paths; an arm target may ask to stop at contact (`until_contact`); a group may name the registered things it is meant to touch (`touch`); a plan may carry the scene the planner registered (obstacles and held things), which the planner process attaches. The plan and decision schemas are otherwise Q0-Preview's |
| `innerloop/base/termination.py`, `innerloop/base/io_utils.py` | `runtime/termination.py`, `runtime/io_utils.py` | verbatim |
| `innerloop/base/observation.py` | `runtime/remote_observation.py` | missing camera matrices are computed on the policy side instead of refusing the observation; matrices the evaluator supplies win and are checked against the policy-side ones; the evaluator's step count and limit are kept; the cameras and arms read are the platform's; of `extra_info` only the official task description (`detailed_instruction`) is kept |
| `innerloop/base/controller/backend.py` | `controller/backend.py` | package paths; control-step limit from the evaluator; timed `next_action` and a hold action; calibration fields and each arm's base position in the observation; IK rejections name target and base; the finger gap and possession measured from each wrist image (`innerloop.base.gripper_gap`); the table, the gap table, the platform block of the observation, the arm model and the arms present come from the robot body (`innerloop.base.body`): a one-arm body has no inter-arm clearance, shows its other arm as absent and refuses targets and gripper commands for it, and a binary gripper refuses a commanded width; the scene the planner registered is kept (`set_scene`), and `validate_scene` refuses a configuration in which a moving arm or the thing it holds comes too close to a registered thing; arms that already stand inside the inter-arm margin may part; a measured joint may sit up to 0.06 rad past a bound |
| `innerloop/base/controller/executor.py` | `controller/executor.py` | package paths; each plan reports its control-step cost by kind (`plan_step_cost`); widening gripper commands ramp twice as fast as narrowing ones; the convergence hold after a motion stops as soon as the measured pose stops approaching the goal; each gripper event reports the finger gap and possession measured from the wrist image; reflexes that need no planning round: a guarded arm (`until_contact`) stops where contact holds it back and its after-motion gripper command still runs, a move stops when the hand carrying an object reads empty, a pending second group is dropped when the first group's grasp closed empty; `dry_run` plans a group without moving; the arms present, the tracking lag and the arrival tolerance are the robot body's (unchanged on the ARX X5) |
| `innerloop/base/controller/motion.py` | `controller/motion.py` | package paths; a guarded arm (`until_contact`) travels at a capped grasp-point speed over a bounded distance; a pose target is first reached along the straight line with the shortest turn, each knot's joints solved from the one before, and the planner's joint path is the fallback; the joint speed cap is 4 rad/s (Q0-Preview: 2 rad/s) and can be set by `INNERLOOP_JOINT_SPEED_RAD_S`; every sampled configuration of a path is also checked against the registered scene; the arms are the robot body's |
| `innerloop/base/controller/collision.py` | `controller/collision.py` | the description (URDF, spheres), the arm's joint names and the finger slides may be another arm's (`innerloop.base.body.ArmModel`), the ARX X5's stay the default; the inter-arm clearance of 2 mm became a named constant, and `required_clearance` lets arms that already stand inside it part |
| `innerloop/base/controller/joint_limits.py` | `controller/joint_limits.py` | `validate()` takes a slack for measured positions; `inside()` gives the start of a plan; the description may be another arm's URDF |
| `innerloop/base/controller/robot_geometry.py` | `controller/robot_geometry.py` | the gripper command scale is the platform's (`configure_gripper`), RoboDojo's stays the default; the grasp point offset, the fingertip reach and the finger links are the arm model's (`configure_arm`), the ARX X5's stay the default |
| `innerloop/base/controller/curobo_planner.py` | `controller/curobo_planner.py` | the robot description may be another arm's (`urdf_path`; the bundled ARX X5 URDF stays the default). The file is RoboDojo's planner adapter as Q0-Preview vendored it (see "RoboDojo" below) |
| `innerloop/base/controller/ik_solutions.py`, `innerloop/base/controller/curobo_mount.py` | same names | verbatim |
| `innerloop/base/controller/calibration/*` | `controller/calibration/*` | `curobo.yml` and `collision_spheres.json` verbatim; `X5A.urdf` with the position limits of joint4 and joint5 set to the measured stops; `provenance.json` with that change recorded. Where Q0-Preview has these files from: see "Robot description files" below |
| `innerloop/base/workspace/observation_io.py` | `harness/helpers/observation_io.py` | images decoded from the published JPEG (no `.rgb.npy` copies); paths relative to the work directory |
| `innerloop/base/workspace/geom.py` | `harness/helpers/vlm_geom.py` | module renamed `geom`; observation paths relative to the work directory; targets may carry `until_contact`; the table height and the finger-region offsets may be another platform's (the observation's `platform` block); own additions: `draw()` saves a camera image with world points and planned gripper poses projected onto it, `offset_on_plane()` and `hand_shift_to()` turn measured pixels into the move that brings two things together, `locate()` is the world point seen in two cameras |
| `innerloop/base/workspace/geometry_reference.md` | `assets/geometry/calibration_notes.md` | Q0-Preview's text with the workspace paths changed (two lines) |
| `innerloop/base/workspace/geometry_interfaces.md` | `assets/geometry/geometry_interfaces.md` | workspace paths; sections added for `look`, the added `geom` helpers and `scene` |
| `innerloop/base/workspace/geometry_evidence.md` | `assets/geometry/geometry_evidence.md` | rewritten without the probes that named objects of single tasks |
| `innerloop/base/assets/prompt.md` | `assets/prompts/prompt.md` | Q0-Preview's prompt with its seven sections kept; 47.4 % of its lines are identical to Q0-Preview's. Changed: the round context (the instruction and the official task description), the codex tools, workspace paths. Added inside the sections: the registered scene and `touch`, measuring in the images (`look`, `geom.locate`, `geom.hand_shift_to`, `geom.draw`), the measured grip, moves that stop at contact, dry runs, general practices |
| `innerloop/base/assets/geometry_context.md` | `assets/prompts/geometry_context.md` | Q0-Preview's text with the workspace paths changed (two lines) |
| `innerloop/base/assets/checkpoint_prompt.md` | `assets/prompts/checkpoint_prompt.md` | verbatim |
| `robovolo/assets/geometry_context.md` | `assets/prompts/geometry_context.md` | the structure and several sentences are Q0-Preview's; the numbers are those of the Franka arm with the Robotiq gripper; paragraphs added on the single arm, the gripper and the cameras |
| `robovolo/assets/geometry_reference.md` | `assets/geometry/calibration_notes.md` | about half of its lines are Q0-Preview's (units, common calculations); the robot dimensions are those of the Franka arm with the Robotiq gripper |
| `innerloop/planner/agent.py` | `harness/runner.py` | the model is reached through codex (`innerloop.planner.codex`) instead of an HTTP API: one planning round is one codex turn, on the episode's conversation for up to `conversation_rounds` rounds; the four tools are served by an MCP server in this process; with motion from code on, a bridge forwards the workspace's `robot.execute` and `robot.check` to the episode while `run_python` runs; the round context is assembled here (the instruction and the official task description, memory, round summaries, current observation and images); the checkpoint reviewer is the local vision judge with a low-effort codex fallback; every round is recorded; every plan carries the scene the planner registered; a turn ends the moment its `submit_trajectory` or `end_attempt` is accepted |
| `innerloop/planner/sandbox.py` | `harness/sandbox.py` | a persistent subprocess with a user and network namespace, resource limits and an audit hook instead of Docker; paths shown to the planner are relative to the work directory; a call's time limit grows by the time spent serving its robot requests. Execution, recovery and rendering are Q0-Preview's |
| `innerloop/planner/history.py` | `harness/history.py` | the window selects round summaries instead of raw messages; the selection rule is Q0-Preview's (always the first round; completed rounds accumulate to ten, then the latest five are kept) |
| `innerloop/planner/observations.py` | `harness/observations.py`, `harness/model_context.py` | staging copies only the published JPEGs and `observation.json`; workspace paths relative to the work directory; calibration provenance stays visible to the planner |
| `innerloop/planner/smoke.py` | `harness/smoke_agent.py` | a longer scripted sequence for the base's integration check (raise, wait, a move that shifts the wrist camera, a two-group plan through the checkpoint, an unreachable pose, gripper events); calibration checks and execution feedback are collected in `smoke_report.json` |
| `innerloop/planner/gap_probe.py`, `innerloop/planner/contact_probe.py` | `harness/smoke_agent.py` | the main loop is that file's (wait for `READY.json`, answer each request in `reply.json`, end with `harness_stop`); the scripted sequences are InnerLoop's: gripper widths at the start pose for the wrist-camera gap table, and guarded moves, a grasp and a lift that exercise the executor's reflexes |

### Files that take a helper from Q0-Preview

| InnerLoop file | Q0-Preview source | What is taken |
|---|---|---|
| `innerloop/base/calibration.py` | `controller/robot_geometry.py` | `quat_wxyz_to_matrix`. The rest of the file (camera constants, policy-side calibration) is not from Q0-Preview; for the constants see "RPent" below |
| `robovolo/env/convert.py` | `controller/robot_geometry.py` | `quat_matrix` and `matrix_quat` are `quat_wxyz_to_matrix` and `matrix_to_quat_wxyz` without the reference argument |
| `innerloop/base/workspace/look.py` | `harness/helpers/observation_io.py` | the box check (`_box`) and the check of the save path (`_save_overlay`) follow `save_crop` |

The files of those directories that the two tables do not list are not derived from Q0-Preview, in particular
`innerloop/planner/codex.py` (it replaces Q0-Preview's API provider and follows RPent's codex planner, see "RPent"
below), `innerloop/planner/mcp_server.py`, `innerloop/planner/checkpoint.py`, `innerloop/base/task_text.py` and
`innerloop/base/records.py`. Q0-Preview's API provider (`harness/api.py`, `api_worker.py`) and supervisor
(`tools/policy_service.py`) are not used. The lab's runner `innerloop/lab/episode.py` says in its docstring that its
sequence of server and client follows Q0-Preview's launch scripts; the lines it shares with Q0-Preview are generic
ones (imports and the like).

No task text is carried over or stored: Q0-Preview's task cards (`assets/tasks/task_cards.json`) and its
`task_reference.json` are not used, and the task rules and task pages of the earlier Ferryman versions (see
`docs/history/`) were removed when the project became InnerLoop. The planner reads only the instruction and the
official task description that the evaluator sends with the observation.

### Measured overlap (2026-11-26, identical lines)

Measured on commit 1652d3d; the comments and docstring lines edited together with this notice do not change the
numbers. Counted are the lines of a file that have at least 12 characters after stripping and are neither a comment
nor punctuation only; a line is identical when the same line occurs anywhere in Q0-Preview.

- Python of the four code directories (`innerloop`, `robodojo`, `robotwin`, `robovolo`): 11,397 lines, 24.4 %
  identical to a Q0-Preview line; `innerloop/base` alone: 48.0 %.
- The seven texts the planner reads (`prompt.md`, `prompt_code_motion.md`, `geometry_context.md`,
  `checkpoint_prompt.md` and the three workspace `geometry_*.md`): 53.5 %; `prompt.md`: 47.4 %.
  `checkpoint_prompt.md` is Q0-Preview's text unchanged; `geometry_context.md` and `workspace/geometry_reference.md`
  are Q0-Preview's text with the paths changed.
- In the other direction, about half of Q0-Preview's code is found in this repository (51.7 % of the tokens of its
  66 text files, counted in runs of ten tokens).
- No sentence of Q0-Preview's task cards or task reference is carried over (none of their 375 sentences of 30
  characters or more occurs in a tracked file).

## RoboDojo

MIT License, Copyright (c) 2026 RoboDojo Contributors (`LICENSE.RoboDojo.MIT`, a copy of its `LICENSE`).
Upstream: https://github.com/RoboDojo-Benchmark/RoboDojo, checked against commit c3af1ac (2026-11-20).

| InnerLoop file | RoboDojo source | What is taken |
|---|---|---|
| `innerloop/base/controller/curobo_planner.py` | `env/planner_manager/curobo_planner.py` | the file is RoboDojo's planner adapter. Q0-Preview vendored it from RoboDojo 09bd5f5 (with a local frame transform, a one-environment batch size and bundled robot paths, as its docstring says), and it was taken from Q0-Preview. 93.7 % of its lines are identical to a line of RoboDojo's file at c3af1ac |
| `innerloop/lab/cells.py` | `scripts/internal/summarize_result.py` | the dimension table (`DIMENSIONS`: the five capability dimensions and their tasks, in the same order) |
| `innerloop/lab/report.py` | `scripts/internal/summarize_result.py` | the board formula (a task's value per seed; the base and `_random` configurations of a Generalization task weighted equally; a dimension is the mean of its tasks; the overall is the mean of the dimensions; mean and population standard deviation over the seeds), written anew here |
| `tests/fixtures/wrist/*.jpg`, `tests/fixtures/look/eggs_in_basket.jpg` | (simulator output) | frames rendered by the RoboDojo simulator in this project's own episodes; they show RoboDojo's robot and scene assets. `tests/fixtures/sim_calibration.json` and `tests/fixtures/look/eggs_in_basket.observation.json` hold values recorded from the same simulator |

`tests/fixtures/robotwin_calibration.json` holds robot and camera values recorded from RoboTwin 2.0, not from
RoboDojo.

## Robot description files

### ARX X5 (`innerloop/base/controller/calibration/`)

Taken from Q0-Preview's `controller/calibration/`, whose `provenance.json` names RoboDojo's cuRobo fork as the
source: the submodule `third_party/curobo` of RoboDojo (https://github.com/yuechen0614/curobo, commit d17b54c in
RoboDojo c3af1ac).

- `X5A.urdf`: `robot/x5_v2/X5A.urdf` of the fork (the recorded sha256 matches the local file). Q0-Preview normalized
  line endings and whitespace and removed the exporter's comment; InnerLoop set the limits of joint4 and joint5.
- `collision_spheres.json`: `kinematics.collision_spheres` of `robot/x5_v2/x5.yml` of the fork (equal to it).
- `curobo.yml`: `provenance.json` has no entry for this file. It is byte-identical to Q0-Preview's
  `controller/calibration/curobo.yml`. Apart from two path lines (`asset_root_path`, `urdf_path`) it equals
  `Assets/Robots/x5/curobo_tmp.yml` of RoboDojo's robot assets, which come with RoboDojo's asset download, not
  with its git repository. It is not the fork's `robot/x5_v2/curobo.yml`, which has another layout.
- Licence: the fork is cuRobo with further robot folders added (`robot/x5_v2` among them). Its `LICENSE` is the
  Apache License, Version 2.0, Copyright 2023-2026 NVIDIA CORPORATION & AFFILIATES (`LICENSE.cuRobo.Apache-2.0`).
  Its `LICENSE_ASSETS` (`LICENSE.cuRobo.assets`) lists the licences of cuRobo's bundled example robots and has no
  entry for the ARX X5 files; RoboDojo's asset download carries no licence file on this machine. A licence
  statement that names the ARX X5 description itself was not found.

### Franka arm with Robotiq 2F-85 (`robovolo/robot/`)

Written for this repository; the sources are those `robovolo/robot/provenance.json` names.

- `franka_robotiq.urdf`: the arm's kinematics (joints `panda_joint1` to `panda_joint8`) from
  `curobo/content/assets/robot/franka_description/franka_panda.urdf` of the same fork (the recorded sha256 matches).
  The joint limits and the Robotiq part were measured on the simulated robot of RoboLab's DROID setup; no file was
  taken for them.
- `collision_spheres.json`: the arm's spheres from `kinematics.collision_spheres` of cuRobo's
  `curobo/content/configs/robot/franka.yml` (the recorded sha256 matches); the gripper's spheres were fitted by hand.
- `curobo.yml`: the self-collision rules and buffers of the arm links from the same `franka.yml`.
- Licence: `franka.yml` is cuRobo's own file (Apache-2.0, Copyright 2023-2026 NVIDIA CORPORATION & AFFILIATES,
  `LICENSE.cuRobo.Apache-2.0`). The Franka description comes from franka_ros 0.7.0 (Apache-2.0, Copyright 2017
  Franka Emika GmbH), as cuRobo's `LICENSE_ASSETS` states (`LICENSE.cuRobo.assets`).

## PyRUA-Lean

Apache License, Version 2.0. Upstream: https://github.com/DAGroup-PKU/PyRUA-Lean, checked against
commit ffad6d4 (2026-10-24). Its `NOTICE` begins:

    PyRUA-Lean
    Copyright 2026 PyRUA-Lean Contributors

    Licensed under the Apache License, Version 2.0 (see LICENSE).

The licence text is the one in `LICENSE.Q0-Preview.Apache-2.0`; PyRUA-Lean's copy differs from it only in the line
breaks of one paragraph.

Two parts of `robodojo/policy/deploy.py` follow PyRUA-Lean's XPolicyLab adapter,
`integrations/xpolicylab/PyRUA_Lean/deploy.py`:

- the re-ask loop: `get_action` is asked again while the answer is the one-element wait marker (`_waiting` and the
  inner `while` of `eval_one_episode`), so that no request is held longer than the client's timeout and no simulator
  step is taken while the planner thinks;
- the step status block: `_status` reads the step count (`take_action_cnt`, or `episode_step`) and the step limit
  (`step_lim`, or `episode_step_limit`) from the environment and puts them into `additional_info` of every
  observation. PyRUA-Lean's block also carries the task name, the seed, the layout and a picture-delay flag, and
  its loop reports the verdict at `trial_end`; none of that is taken.

This project's earlier adapter (`integrations/xpolicylab/RPent_RSI/deploy.py` of the RPent-RSI tree) states this
lineage in its docstring. The same loop runs in `robotwin/env/driver.py` (`run_episode`) and
`robovolo/env/driver.py` (`run_loop`), with the same test of the wait marker in `robotwin/env/convert.py` and
`robovolo/env/convert.py` (`waiting`). The policy's side of it (`get_action` answers the wait marker while no
action is ready: `robodojo/policy/model.py`, reused by the other two shells) is its counterpart.

## XPolicyLab

Apache License, Version 2.0 (its `LICENSE` is byte-identical to `LICENSE.Q0-Preview.Apache-2.0`). Upstream:
https://github.com/XPolicyLab/XPolicyLab, checked against commit 30a057ce (2026-11-21).

- The shell scripts of `robodojo/policy/` and `innerloop/lab/stub_policy/` follow the `policy/demo_policy`
  templates (`eval.sh`, `setup_eval_policy_server.sh`, `setup_eval_env_client.sh`: the argument order, the directory
  variables, the call of `setup_policy_server.py` with `--config_path` and `--overrides`), through Q0-Preview's
  versions of them. The client scripts call the debug client and RoboDojo's `scripts/eval_policy.sh` the way
  XPolicyLab's `utils/setup_env_client.sh` and `utils/run_sim_env_client.sh` do.
- The standard fields of the four `deploy.yml` (`policy_name` to `eval_batch`) are those of
  `policy/demo_policy/deploy.yml`.
- `robotwin/policy/serve.py` and `robovolo/policy/serve.py` follow `setup_policy_server.py`: they start the same
  websocket server (`client_server.ws.model_server.PolicyServer`) with `key=value` overrides and give it the model
  class directly.

## RPent

Apache License, Version 2.0 (its `LICENSE` is byte-identical to `LICENSE.Q0-Preview.Apache-2.0`; its source files
carry the line "Copyright 2026 The RPent Authors"). Upstream: https://github.com/RLinf/RPent, checked against
commit a8c5311 (2026-10-11).

- `innerloop/planner/codex.py` follows RPent's codex planner, `rpent/planner/codex.py`: the `openai_codex` SDK
  drives the codex binary's app server, the tools reach the child through `mcp_servers.<name>.url`, and the child's
  own tools are switched off. The small helpers `_get`, `_unwrap` and `_jsonable` and the reading of the
  `thread/tokenUsage/updated` event are as there.
- `innerloop/lab/book.py` and `innerloop/lab/episode.py` say in their docstrings that they follow
  `rpent/lab/cellbook.py` and `rpent/lab/xpl_cell.py`. These two files are not in the RPent repository (none of
  its branches has an `rpent/lab` directory). They are found in the RPent-RSI development tree that preceded
  this repository and is built on RPent (that tree's commit 9bfa2f0).
- `innerloop/base/calibration.py`: its camera constants were measured for the RoboDojo integration of that tree
  (`robots/robodojo/perception.py`, likewise not in the RPent repository).
