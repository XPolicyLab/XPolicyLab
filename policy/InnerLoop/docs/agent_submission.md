# InnerLoop: notes for the Agent Track review

This file gives what Section 7 of the RoboDojo Agent Track Rules asks a submission to show: the fixed harness, tools, memory and context assembly; where task-conditioned text comes from; the inventory of the general skill library; the external model; and what has to be disclosed about the development history. File and line references are to this adapter. The rules read are those published on robodojo-benchmark.com on 2026-11-20 (the text was unchanged on 2026-11-29).

## 1. The system in one page

One episode runs three processes, all started by the policy server and ended with the episode.

```text
evaluator observation ──> policy server (model.py)
                           ├─ observation whitelist (innerloop/base/observation.py)
                           ├─ episode loop (innerloop/base/episode.py)
                           └─ motion layer: checks and executes every motion (innerloop/base/controller/, cuRobo)
                                 ▲ action groups, dry runs            │ joint actions
                                 │                                     ▼
                           planner process (innerloop/planner/agent.py)        evaluator
                           ├─ one planning round = one model turn (codex program -> model API)
                           ├─ four tools served to the model
                           └─ Python workspace: a subprocess without network, where the model's code runs
```

A planning round gives the model the round context and the three current camera images. The model measures the scene with its own Python code in the workspace, then either moves the arms from that code (`robot.execute`, one action group at a time, with the result and a new observation returned to the code) or ends the round by submitting one or two action groups. Every motion is checked against the robot's own model before it is executed: reachability, joint limits, the path, the other arm, the table plane, the things the model has registered and the things the hands hold. After each group the policy reports what happened: where the hand arrived and what the gripper measured.

The fixed parts are the same for every task and every episode: one prompt, four tools, one set of workspace modules, one motion layer, one set of budgets. Nothing in the adapter is chosen by task name, seed, layout or object. The task's name and the seed reach the policy server as XPolicyLab's standard settings and are written into the episode's record when the episode ends; they are not passed to the planner process, to the model or to any file the model's code can read while the episode runs.

## 2. Everything the model reads

| What | Where it comes from | The same for every task |
| --- | --- | --- |
| Planning instructions | `innerloop/base/assets/prompt.md`, `prompt_code_motion.md`, `geometry_context.md`, joined in this order (`Agent.instructions` in `innerloop/planner/agent.py`), followed by one line naming the workspace's Python packages | yes; `planner/instructions.json` in each episode's record holds the text and its hash |
| The codex program's own messages | fixed text of codex 0.170.0: the description of its `exec` tool through which the model calls our four tools, a list of codex's bundled skills (image generation and the like; none can be used, codex's own tools are switched off), its permission and collaboration notes, and an environment note with the working directory, the shell, the date and the time zone | yes |
| Round context | assembled per round by `Agent.round_context`: `## Instruction` and `## Official task description` (Section 3 below), the robot state of the current observation, the planner's own round/time/token budgets, the result of the last execution, the model's own memory and round summaries of this episode | the frame is fixed; the content is this episode's |
| Three camera images | the current observation: head camera, left wrist, right wrist | this episode's |
| Workspace documents | `innerloop/base/workspace/geometry_reference.md`, `geometry_interfaces.md`, `geometry_evidence.md`, copied into the workspace; the model may open them | yes |
| Workspace modules | `geom.py`, `look.py`, `scene.py`, `robot.py`, `observation_io.py` in the same folder; their source is in the workspace | yes |
| Tool results | the output of the model's own code, images it asks to view, the result of each executed group | this episode's |
| Checkpoint review | `innerloop/base/assets/checkpoint_prompt.md` with the sentence the model wrote for the checkpoint and the three current images, in a separate tool-free call | the prompt is fixed |

Each round's full context is kept as `rounds/NNN/context.md` in the episode's record, the model's code as `rounds/NNN/python/*/code.py` with its output, and the settings of the model access as `planner/codex_policy.json`.

## 3. Task-conditioned text

The model reads two texts about the task, both taken from the evaluator's observation of the current episode, word for word:

- `## Instruction`: `obs["instruction"]`;
- `## Official task description`: `obs["extra_info"]["detailed_instruction"]`, the official Detail Description. When an observation carries none, the model is told that the instruction alone defines the task.

`innerloop/base/task_text.py` does this and nothing else; `episode.json` records the source, the length and the hash of the description. The adapter stores no text about any task: no task rules, task pages, hints, examples, per-task step budgets, scoring notes or experience. No file of this adapter names any of the 42 tasks: a search of the folder for the task identifiers finds nothing outside `third_party/NOTICE.md`, which cites upstream files. The source repository's tests keep it so, and also check that the instructions, the workspace documents and the workspace modules name no thing that belongs to a single task. Official demonstration data is not used at all, neither before nor during an episode.

Everything else the model knows about an episode it works out inside that episode from the images and the robot state.

## 4. Tools and the general skill library

The model has four tools, served by the planner process (`TOOLS_SCHEMA` in `innerloop/planner/agent.py`):

| Tool | What it does |
| --- | --- |
| `run_python` | Runs the model's Python code in the episode's workspace and returns its printed output; variables persist within the episode |
| `view_image` | Shows up to four images of the workspace (camera images or crops the code saved) |
| `submit_trajectory` | Submits one action group, or two with a visual checkpoint between them; ends the round |
| `end_attempt` | Gives the episode up, for an unrecoverable physical state only |

The general skill library is the set of functions the model's code can call in the workspace. They are geometry, measurement and the motion interface; none contains a task procedure, a waypoint or a threshold of any task.

| Module | Functions | What they are |
| --- | --- | --- |
| `obs` (`observation_io.py`) | `state`, `image`, `image_path`, `save_crop`, `manifest` | Read the current observation and save image crops |
| `geom` (`geom.py`) | `camera_ray`, `project_camera`, `triangulate`, `locate`, `at_height`, `ray_at_z`, `at_xy`, `hull_3d`, `pixel_scale`, `plane_pixel_scale`, `offset_on_plane`, `visual_correction`, `hand_shift_to`, `fit_circle_px`, `target_from_state`, `pose_target`, `translate_points`, `rotate_points`, `move_feature`, `grasp_reference_for`, `projection_jacobian`, `draw` | Projective camera geometry and rigid kinematics: rays, plane and vertical-line intersection, two-view and motion-stereo triangulation, multi-silhouette 3D visual hull carving, image-Jacobian visual correction, signed 3D target construction and feature-point rigid transforms, and projected image overlays (poses, epipolar height rulers, pixel coordinate grids) |
| `look` (`look.py`) | `region`, `region_of`, `segment`, `segment_of`, `find`, `find_in` | Measure in an RGB image: connected colour region or GrabCut colour-distribution foreground mask (`centroid_uv`, `bbox_xyxy`, long axis, extents, boundary `extremes_uv`), and multi-scale template search across observations |
| `scene` (`scene.py`) | `add`, `remove`, `clear`, `things`, `hold`, `held`, `release`, `drop` | The model's own register of things it has measured and of what a hand holds; the motion layer checks motions against it |
| `robot` (`robot.py`) | `check`, `execute` | Dry-run an action group (when refused, a reachable alternative is returned), or execute one and get the result and a new observation |

An action group names, for each moving arm, three reference points that fix the gripper's pose and a gripper command. The motion layer (cuRobo inverse kinematics and path planning on the robot's own model) turns it into joint actions.

## 5. Memory

Memory is local to the episode. Each episode starts a new planner process with a new conversation, a new workspace and, with an API key, a new empty home directory for the codex program; all of them are removed or closed when the episode ends. Within an episode the model keeps a short memory text that it writes itself at the end of each round, and the harness keeps summaries of the earlier rounds. The codex program's own cross-session features are switched off (`memories`, `skill_search`, `plugins`, `apps` and the others in `DISABLED_FEATURES`, `innerloop/planner/codex.py`), its threads are ephemeral, and it reads no project document. No store, cache, file or service carries anything from one episode to another.

## 6. Observation and execution boundaries

- **Observation.** `innerloop/base/observation.py` keeps a whitelist: the three RGB images, the joint states and end-effector poses of the two arms, the instruction, the official task description, camera matrices when the evaluator sends them, and the control frequency. Everything else in the observation is dropped before the episode loop sees it.
- **From the environment object.** Nothing is read from the evaluator's environment object beyond its standard `get_obs()`, `take_action()` and `is_episode_end()` calls: no step limit, step counter, success flag, score, reward, layout, object pose or checker state. The source repository's tests check both the bridge and the policy side for simulator-internal sources (environment attributes, asset files, object poses, layout files, reward and success interfaces).
- **Actions.** Every action goes through the evaluator's `take_action` and consumes a control step. While the model is thinking, `get_action` answers "wait" and `deploy.py` asks again without stepping the simulator, so that the client's request timeout holds; no step is skipped, added or undone. When the planner's own budget is spent, the policy sends hold actions until the evaluator closes the episode. The policy never resets the environment and never sees the official result: `trial_end` carries no payload.
- **The model's code.** It runs in a process with no network, an environment built from nothing, and a file rule that keeps reads and writes inside the workspace folder. Section 8.6 says what this rule does and does not guarantee.

## 7. Models and services

| Part | What | Version |
| --- | --- | --- |
| Planning model | A hosted API model, reached as described under "Model API access" in the README: provider, endpoint, model identifier, request settings | see the README for the identifier and for what can be said about its version. Every request's settings are fixed by this adapter and the codex program, and `planner/codex_policy.json` of every episode records how the model was reached |
| Checkpoint reviewer | The same API model, one tool-free call at low effort; a local vision model instead when one is served at `judge_url` (none is part of this adapter; our own local runs used Qwen3-VL-8B-Instruct there) | as above |
| codex program | The client that sends the requests and carries tool calls; all of its own tools are switched off | 0.170.0, hash in the README |
| Motion planning | cuRobo, with the robot description in `innerloop/base/controller/calibration/` | the RoboDojo workspace's own cuRobo |

No VLA, no retrieval store, no other perception model and no human in the loop.

## 8. What we disclose

**8.1 Rollout-derived adjustments from earlier development were reverted.** The system builds on open-source code; `third_party/NOTICE.md` lists the origin of every file. Between 2026-11-09 and 2026-11-16, under the project's earlier name Ferryman, task-agnostic interfaces (motion from code, dry runs, the geometric obstacle register, camera-based finger-gap measurement, multi-view geometry helpers) were built alongside rollout-tuned controller changes and prompt advice informed by episodes on public RoboDojo layouts. Following pre-evaluation review under Section 3 of the rules (revised on 2026-11-20), version 1.4 removed all failure-derived and demonstration-derived adjustments: `joint_limits.py` and `collision.py` were restored to the open-source base and the side-collision special case in `scene_model.py` was removed; rollout-measured joint4/5 stops in `X5A.urdf` were replaced by static CAD convex-hull self-collision bounds computed offline from the robot's own link STL meshes, and the joint speed cap was derived directly as `80 %` of the arm actuator's `5.0 rad/s` velocity limit in `env/robot_manager/robot_config/x5.py` with the speed override knob removed (Section 8.4); asymmetric/off-centre hold and slip heuristics in `gripper_gap.py` were removed (leaving only symmetric finger-silhouette gap and possession rendered from the robot's own CAD meshes and checked in free space), together with the rollout-calibrated contact, lost-object and missed-grasp reflexes in `executor.py` (retaining only non-contact outward gripper step sizing and stationary post-motion settle exit); and all failure-derived manipulation recipes in `prompt.md` and workspace reference notes were removed, leaving general instructions, static robot drive properties and pure tool/interface contracts. During this revision on 2026-12-03, three 54-cell local checks (`seed 0, layout 0`) were run: an initial blanket file revert (`14 / 54`) inadvertently replaced the `code_motion` tool documentation with the open-source base's single-step prompt line discouraging repeated tool calls and restored placeholder `-10..10 rad` wrist bounds; restoring the task-agnostic `code_motion` contracts and static STL convex-hull wrist bounds (`31 / 54`) and deriving the actuator-rated `4.0 rad/s` speed cap and position-controlled gripper drive description from `robot_config/x5.py` and `robot_config.yml` (`38 / 54`) introduces only static robot specifications and interface contracts. Version 1.5 (2026-12-04) added general projective-geometry, 3D visual-hull, GrabCut foreground segmentation and rigid-transform primitives in `geom.py` and `look.py`, removed a leftover incremental liquid-pouring recipe carried from the open-source base prompt, limited `GRIPPER_CLOSE_SETTLE_STEPS` in `executor.py` to clamping closes (`goal <= 0.05`), and raised the client's cached-inclusive `max_input_tokens` cap from `8,000,000` to `25,000,000`; experimental prompt guidance tested during `1.5` development was rejected and stripped in full so the submitted prompt contains zero rollout-derived advice or step-budget estimates. Every change and local run in this history is listed in `docs/development_log.md`.

**8.2 The planning model was changed after a local comparison.** Version 1.0 used `gpt-6-astra`. On 2026-11-24 the vendor's model list marked `gpt-6.2-astra` as its most capable model and `gpt-6-astra` as the previous generation, at a lower price. On the same day we ran 48 local episodes (24 configurations, two public layouts each) with the same code and the two models: 43 of 48 with `gpt-6.2-astra`, 32 of 48 twice with `gpt-6-astra`. On 2026-11-25 we made `gpt-6.2-astra` the default. Section 3 does not accept rollout results as a ground for choosing a model, and we cannot say the choice was independent of that comparison. Nothing else was changed with it: the prompt, tools, workspace and motion layer of versions 1.0 and 1.1 are identical.

**8.3 Versions 1.0 and 1.1 carried a checker tolerance in the observation.** Their observations had two fields that came with the base code, `home_check` (0.15 m per axis, 20 degrees) and `near_home`, which are the benchmark's default tolerance for the return to the initial pose. Version 1.2 removed both (the distance and angle from the initial pose are still reported, without any criterion) and removed three words that named things of single tasks from text the model reads. Any result of versions 1.0 or 1.1 was obtained with that deviation.

**8.4 Built-in constants of the robot and the scene.** Camera matrices are computed on the policy side when the observation carries none: the head camera's pose and the image size are those of the benchmark's public camera configuration, and the wrist cameras' mounts were measured once against the simulator's own matrices (`innerloop/base/calibration.py`). The motion layer and the workspace use the table plane `z = 0.765 m` of the default scene configuration. The robot description and collision spheres in `innerloop/base/controller/calibration/` come from the open-source base (`RoboDojo/third_party/curobo/robot/x5_v2`), with `joint4` (`-1.93..1.73 rad`) and `joint5` (`-1.52..1.55 rad`) in `X5A.urdf` set to the `0.01 rad` static convex-hull non-self-intersection ranges of the robot's own link STL meshes (`link3` vs `link5` and `link4` vs `link6`; the source URDF declares placeholder `-10..10 rad` while `x5.yml` sets `self_collision_buffer: -0.01 m`), as recorded in `provenance.json`. The motion layer's joint speed cap (`4.0 rad/s`) is `80 %` of the arm actuator's `velocity_limit_sim = 5.0 rad/s` in `env/robot_manager/robot_config/x5.py`, and the prompt states how gripper clamping force scales with overtravel from the position-driven gripper configuration (`stiffness = 2300` in `env/robot_manager/robot_config/x5.py` and `gripper_scale = [-0.01, 0.044]` in `robot/x5_v2/robot_config.yml`). The wrist-camera finger silhouette table (`innerloop/base/assets/wrist_finger_silhouettes.npz`) is rendered offline from the robot's own finger meshes, joint origins and wrist camera calibration. These are properties of the robot and of the fixed scene, identical for every task; no object, asset or layout is involved.

**8.5 Statements in the prompt about the interface.** The prompt tells the model that executed control steps advance the scene while planning does not, that the evaluator ends the episode when the task is complete, and that the model is not told the official result, and states the contracts of the four tools, workspace modules and static controller timing (`4.0 rad/s` joint-speed cap, `0.12 s` endpoint ramps, `plan_step_cost`). Rollout-derived manipulation advice carried in versions 1.0 to 1.3 was removed in version 1.4, and the open-source base's incremental pouring recipe was removed in version 1.5 (Section 8.1). All of it is identical for every task and names no task.

**8.6 The workspace's file rule is a guard, not a hard boundary.** The model's code runs under a Python audit hook that refuses files outside the workspace, subprocesses and sockets; OpenCV's file functions are bound by the same rule; where the kernel allows it the process has no network device. There is no mount namespace, so native code that opens files by itself is not covered. The prompt tells the model to calculate only from the workspace, and every line of code the model runs is kept in the episode's record.

**8.7 Self-tests and re-runs.** Local self-tests run each episode through the official client, one episode per client run, and take the client's verdict. An episode that ends for a reason outside the task (the simulator did not start, the model service stalled) is not counted and its cell is run again, with the attempt kept aside; an episode that the agent played to its end is never run again. The runs, their numbers and the episodes this applied to are listed in `docs/development_log.md`.
