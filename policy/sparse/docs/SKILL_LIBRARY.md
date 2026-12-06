# sparse — General Skill Library: Description and Inventory

sparse has no per-task skills. The "skill library" is a fixed set of prompts, measurement tools and a motion
controller that is the same for every task. Nothing in it is selected by task name, and nothing is added to it at
run time. File paths are relative to `policy/sparse/`.

## 1. Prompts and reference documents (`assets/`)

| File | Role |
| --- | --- |
| `prompts/prompt.md` | General operating procedure and action interface |
| `prompts/geometry_context.md` | Describes the fixed dimensions of the gripper and the table |
| `prompts/task_tools.md` | Tool list: the tools the model can call. They are described in detail in Section 2 |
| `prompts/demo_study_skill.md` | The general skill document. It is the skill summarised from reading third-person manipulation video data (see `APPROACH.md`). It is one document for all tasks and it does two things: it tells the model how to study the demonstrations of a task and write the episode summary (which stages to separate, what to look for in grasping, alignment, contact and release, how to tell that a stage is complete), and it gives the general rules the planner follows while executing |
| `prompts/checkpoint_prompt.md` | Checkpoint review. To save planning rounds the model may output two action groups in one plan; this prompt is used between them to decide whether the second group is executed or the plan is made again |
| `geometry/calibration_notes.md`, `geometry_interfaces.md`, `geometry_evidence.md` | Reference documents on robot geometry and the helper interfaces |

All of these are written for all tasks. They contain no task names, object identities, coordinates or procedures
for a particular task.

## 2. Tools the model can call

| Tool | Purpose |
| --- | --- |
| `submit_trajectory` | Submit one or two action groups: gripper pose targets given as three world-frame points per arm, plus gripper open/close commands |
| `run_python` | Helper-function module. See Section 3 for details |
| `view_image` | Image-viewing module: looks at images saved earlier in the same episode |
| `end_attempt` | Early-termination module: when the agent calls it (it has judged the task failed), the episode is ended early |
| `checkpoint_decision` | Action-reflection module: when the agent has submitted two action groups at once, it checks after the first group has been executed whether the second group is carried out as planned or the plan is made again |
| `submit_episode_demo_summary` | Demonstration-summary module: called at the start of every episode, before the robot executes any action; the agent writes a summary from the demonstrations |

## 3. Python helpers available inside `run_python` (`harness/helpers/`)

All helpers work from RGB images, camera intrinsics/extrinsics, robot state and estimated depth. None reads
simulator state.

| Module | What it provides |
| --- | --- |
| `observation_io.py` (`obs`) | Read-only access to the episode's observations: state, images, estimated depth, crops |
| `vlm_geom.py` (`geom`) | Camera rays, projection, triangulation, pixel scale on a plane, circle fitting, moving and rotating point sets, gripper reference points |
| `task_api.py` (`task`) | Scene measurement: segmenting a named part (SAM3), measuring parts and openings, 3-D points and gaps with uncertainty, locating objects on the table, depth status. Grasping: grasp pose, finger clearance, grasp proposals. Held objects: pose, outline, shift, hold verification, lift test. Plan checks: `check_plan`, `check_group` |
| `task_geom.py` | Geometry under the measurement tools: back-projection, mask clean-up, depth edges, robust fitting, support height, part extents, opening detection |
| `task_ops.py` | Operations under the tools: grasp frames, gripper boxes and clearance, grasp candidates, alignment above a target, guarded insertion step, placing on a support, rotating about an axis |
| `task_flow.py` | Composition of the above: measuring the relation between a held part and a work target, proposing a work target, shared stage methods (two-face grasp, thin-object top grasp, lift test, align above, guarded insert, place on support, rotate about axis) |

The object a tool acts on is given by the model at call time as a text prompt (for example the name of a part it
sees). No task specification file and no task method table are installed.

## 4. Perception services (`perception/`, `runtime/stereo_depth.py`)

We use two services: a segmentation service, which returns the mask of a part named in text, and a stereo depth
service, which estimates depth from RGB images. Both use open-source perception models as their authors released
them: we did not train, fine-tune or change their weights. To keep track of the scene while the robot is waiting,
we also provide an active monitoring module, which on request captures the scene every 5 to 75 control steps.

| Component | What it is | What it does here |
| --- | --- | --- |
| Segmentation service (`sam3_server.py`, `broker.py`) | SAM 3, the open-source segmentation model of Meta [1]. Code: `facebookresearch/sam3` at commit `f92a5ef`. Weights: the released `sam3.pt` from `facebook/sam3` | Given an image and a short text prompt written by the model at run time (for example the name of a part it sees), returns the mask of that part. The measurement tools of Section 3 turn masks into positions and sizes |
| Stereo depth service (`stereo_server.py`, `stereo_core.py`, `runtime/stereo_depth.py`) | FoundationStereo, the open-source stereo matching model of NVIDIA [2]. Code: `NVlabs/FoundationStereo` at commit `6e88068`. Weights: the released checkpoint `23-51-11` (ViT-L), `model_best_bp2.pth` | Estimates depth from RGB only: frames of the same wrist camera taken from different positions, together with the camera intrinsics and extrinsics, are matched as stereo pairs. The simulator's depth is never requested |
| Active monitoring module (`runtime/watch.py`) | A small image utility of the harness, no model | When the planner tells the robot to wait (for example for something that keeps moving by itself) it can ask for the wait to be recorded (`watch_every_steps`, every 5 to 75 control steps). The harness then saves a head-camera frame at that interval and puts the frames side by side in one image, each labelled with its control step. The image is given to the planner with the next observation, so it can see what happened while it was not acting |

The only change to third-party code is two one-line edits in FoundationStereo so that its backbones are built
without downloading pretrained weights again (the released checkpoint already contains them); see the README.

[1] N. Carion et al., "SAM 3: Segment Anything with Concepts", arXiv:2511.16719, 2025. https://github.com/facebookresearch/sam3
[2] B. Wen, M. Trepte, J. Aribido, J. Kautz, O. Gallo and S. Birchfield, "FoundationStereo: Zero-Shot Stereo Matching", CVPR 2025. https://github.com/NVlabs/FoundationStereo

## 5. Motion controller (`controller/`)

Knowing only the robot and the table plane (no object models, no scene access, no task logic), the agent outputs
the position of the gripper and its opening and closing; it does not output joint angles. The controller, in the
same way for all tasks, turns these into the joint commands sent to the evaluator at 25 Hz.

| File | What it is | What it does |
| --- | --- | --- |
| `robot_geometry.py` | Fixed geometry of the ARX X5 arm and gripper | Gripper reference points and jaw opening used by the planner's poses and by the tools |
| `curobo_planner.py`, `curobo_mount.py` | Adapter around CuRobo, the open-source GPU motion-planning library of NVIDIA [3] | Inverse kinematics and collision-aware trajectories from the current joints to the requested gripper pose; the fixed contact between the robot base and the table is allowed |
| `ik_solutions.py` | Helper for the planner | Collects all successful inverse-kinematics solutions returned by the planner, each with the joints it applies to |
| `collision.py` | Kinematics of the robot from its URDF model, with the arms approximated by spheres | Checks that the two arms do not hit each other; it has no access to scene objects |
| `joint_limits.py` | Joint-limit handling | Rejects a target outside the limits instead of silently clamping it to a different pose |
| `motion.py` | Trajectory playback | Plays a planned motion with one speed cap and short ramps at both ends |
| `executor.py` | Two-arm executor | Runs both arms in step and applies the gripper commands of an action group at the requested moments |
| `backend.py` | Link to the evaluator | Receives the standard observations, sends joint actions and counts the control steps used |
| `runtime/feasibility.py` | Dry-run check | Lets the model ask, before submitting, whether the controller would accept a plan and how many control steps it would take |

[3] B. Sundaralingam, A. Murali and S. Birchfield, "cuRoboV2: Dynamics-Aware Motion Generation with Depth-Fused Distance Fields for High-DoF Robots", arXiv:2603.05493, 2026. https://github.com/NVlabs/curobo
