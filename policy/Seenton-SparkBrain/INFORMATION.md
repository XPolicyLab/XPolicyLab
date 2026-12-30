# Runtime inputs

## Episode instruction

The adapter in `model.py` keeps the official instruction and public detailed
instruction for this episode, including independent visual review. It accepts
plain text and retains all supplied sections, including the official Scoring
table and intermediate conditions. It reads only `detailed_instruction` from
`extra_info` and drops the container before forwarding observations. Reset
clears the instruction. The adapter contains no task cards.

The optional task name is used for trial bookkeeping and is not forwarded to the agent.
The agent uses one prompt, direct manipulation tools and passive diagnostics.
There are no skill graphs, skill indexes or external demonstrations.
Action summaries surface gripper width,
motion errors and observed contact or placement evidence where available.

## Observations from the evaluator

| Input | Source | Used for |
| --- | --- | --- |
| RGB of cam_head, cam_left_wrist, cam_right_wrist | Official observation `vision.<camera>.color` | Shown to the model; segmentation and measurement |
| Arm joint state, end-effector pose | Official observation `state` | Grasp point, planning, tracking feedback |
| Gripper reading | Official observation `state.<arm>_ee_joint_state` | Hold check and width, which follow from the published gripper rule |
| Instruction | Official `instruction` and optional `extra_info.detailed_instruction` | Shown to the main model and independent visual review |
| Local action count | `bridge.py` counts a pending action when its following observation arrives, including keepalive holds | Tracking this episode's action history and motion cost; repeated observations without a pending action do not increment it |
| Results of the agent's own actions | Joint state after each action | Arrival, blocked, interrupted |

The contract in `harness/contracts.py` forwards the instruction, public robot
state and color views to the agent bridge. Scoring results, layout identity,
reward, depth and simulator object poses are outside that observation contract.
The controller also counts actions acknowledged by subsequent observations.
Within an episode, `scene.py` tracks estimates from image measurements and
manipulation. Reset starts a new conversation and a new scene.

## Agent context and tools

The system prompt includes the robot API generated from the signatures and
docstrings in `robo.py`. The first user message contains the episode instruction,
a JSON summary of robot state and the available camera views. Later decisions
receive cell results and updated observations. The visual review is a separate
request with no access to the main conversation. There is no cross-episode
reflection or policy update in this adapter.

| Purpose | Methods on `robo` |
| --- | --- |
| State and images | `state`, `image`, `show`, `watch`, `second_look` |
| Perception | `segment`, `mask`, `locate`, `locate_at`, `footprint`, `register`, `spatial_relation` |
| Geometry and planning | `point`, `triangulate`, `project`, `reach`, `estimate`, `hold_point`, `opening_for`, `hand`, `turned` |
| Motion and manipulation | `move`, `look`, `shift`, `grip`, `pick`, `place`, `stroke`, `tap`, `turn`, `both`, `home`, `wait` |

## Model calls

The agent uses `gpt-6.3-astra` with reasoning effort `high` for both the main
planning call and `robo.second_look`. The second call has a separate prompt
and receives the current instruction, camera views and a question. These
requests send the corresponding text and images to the configured provider.
`SPARKBRAIN_API_BASE` and `SPARKBRAIN_API_KEY` select the endpoint and credentials.
Optional gateway settings are `SPARKBRAIN_ACTOR_AUTHORIZATION` and
`SPARKBRAIN_SESSION_RELEASE_PATH`. Set `SPARKBRAIN_CAMPAIGN_ACTOR_API_BUDGET`
to a positive integer to limit request attempts per episode.
`SPARKBRAIN_TRACE_DIR` enables local episode logs. Main and visual review responses
record the requested model and the provider's returned model, response ID and
service tier when available. These fields do not guarantee a pinned model version.
The configured endpoint must implement the Responses API. Its operator is
deployment-specific. The repository does not pin a dated model snapshot.
Record the operator, evaluation dates and reported model IDs with the run.
Compare both call types across workers and episodes before aggregating scores.
Keep missing or changed identifiers separate for provider and committee review;
an unchanged alias is not evidence that the underlying weights stayed fixed.

Both requests set `store=false`, `stream=false` and a prompt cache key.
The main call requires an allowed function tool, disables parallel tool calls
and requests `reasoning.encrypted_content`; visual review has no tools.
Sampling temperature, top-p and output limit are not set by the client.
The default request timeout is 180 s and the keepalive interval is 90 s.
The HTTP client uses system proxy settings, including `HTTPS_PROXY` and `NO_PROXY`.
SAM 3 runs locally on RGB images with text or pixel prompts. Its weights
and the model service are not bundled with the adapter.
The download script checks the SHA-256 of `facebook/sam3` file `sam3.pt`:
`9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`.
Verify a manually supplied file against this value before evaluation.

## Public robot and camera files

The root of these public files is configured by `ROBODOJO_ROOT`, falling back to the parent workspace of XPolicyLab. `SPARKBRAIN_SEGMENTER_CHECKPOINT` overrides the local SAM 3 path.

| Constant | File | Used for |
| --- | --- | --- |
| Kinematic chain, joint limits | `Assets/Robots/x5/X5A.urdf` | Forward kinematics, straight-line IK; no command goes past the limits |
| Link meshes | `Assets/Robots/x5/meshes/*.STL` | Robot outline in images |
| Collision spheres, self-collision settings, joint-space settings, acceleration limit, frame bias | `Assets/Robots/x5/curobo.yml` | The robot-only planner; the spheres also give arm clearance |
| Head camera pose | `env_cfg/camera/camera_config.yml` | Measurement; where its stand may be |
| Intrinsics | `env_cfg/camera/template.py` | Measurement |
| Wrist camera mount | `Assets/Robots/x5/robot_config.yml`, URDF | Measurement; `robo.look` |

## Constants in the code

| Constant | Where | Basis |
| --- | --- | --- |
| Table height 0.765 | `frames.TABLE_Z` | The surface the arms are mounted on. It is the default support and the lowest descent |
| Where the head camera's stand may be | `cameras.Rig.head_stand`, `cameras.STAND_BEHIND_M`, `cameras.STAND_HALF_WIDTH_M` | What carries the camera stands below it and behind it, out of its view. The box follows from the camera's public pose and a control clearance. Motions do not run into it |
| Arm base origins | `frames.BASE_ORIGIN` | Rig mounting, also follows from joints and poses |
| Joint range the planner works in | `robot.WORK_LOW`, `robot.WORK_HIGH` | The description allows +-10 rad on five joints, but the links meet long before that. Joint 1: about half a turn either way, so that the way back never goes around. Joint 2: lower end inside where the upper arm meets the base, measured at about -0.23. Joint 3: from folded to straight. Joints 4 and 5: a little inside their stops, measured at about -2.22 and 1.78, and 1.58 either way. Joint 6: the description's limits. Measured by driving the arm against its stops in the simulator |
| How far the wrist folds back | `robot.WRIST_FOLD` | The same measurement: joint 4's stop as joint 5 turns, a little inside |
| `frames.ARM_REACH_M`, `frames.ARM_TOP_M` | `frames.py` | Forward kinematics of the robot description inside the joint range above; they hold in any direction around the arm's base |
| Grasp point offset, pad depth, fingertip reach, jaw span | `frames.py` | Robot description: the fingertip ends 0.1576 m ahead of the flange (`joint7` origin in the URDF plus the extent of `meshes/link7.STL`) |
| Finger joint origin and travel, spheres along the fingers | `kinematics.py` | Values of the URDF and its meshes written as constants; the spheres are a conservative model of the fingers |
| Jaw width from reading and command | `control.py` | `gripper_scale` and the gripper rule in the robot configuration |
| Joint steps per native step, gripper step | `robot.py` | Control constants, inside the drive limit of 0.2 rad per step in `env/robot_manager/robot_config/x5.py` and the gripper rule in `env/robot_manager/control_manager.py` |
| Model, reasoning effort, request limit, hold time, SAM 3 weights | `Seenton-SparkBrain.yml` | Policy settings |
| Advisory thresholds | `passive_diagnostics.py` | Flag a measured dimension at most 15 mm, release more than 12 mm above target, or height below 72% of an initial height of at least 30 mm. These heuristics do not change action success. |
| Stage distances, retries, thresholds | `actions.py`, `agent.py`, `cameras.py`, `client.py`, `control.py`, `kinematics.py`, `monitor.py`, `objects.py`, `observe.py`, `planning.py`, `sandbox.py`, `scene.py`, `segmenter.py`, `tools.py` | Control algorithm parameters |
| Bounds of a measurement | `scene.MAX_SIDE_M`, `scene.MIN_HEIGHT_M`, `objects.MAX_HEIGHT_M`, `objects.LIFTED_MAX_M`, `objects.WORK_RADIUS_M` follow from the arm's reach and the pads; `objects.MAX_MASK_SHARE` is a share of the image; `tools.RAY_HEIGHTS_M` are sampling heights along a viewing ray | What the arms could work on at all |
| Shape heuristics | `tools.GRASP_SHARE`, `tools.GRASP_DEPTH_MIN_M`, `tools.GRASP_DEPTH_MAX_M`, `tools.SIDE_GRASP_SHARE`, `tools.ROUND_ASPECT`, `objects.ELONGATED_ASPECT`, `actions.REFINE_MIN_ASPECT`, `tools.LOOK_NEAR_M`, `tools.PLACED_NEAR_M`, `objects.SAME_OBJECT_M`, `objects.SAME_OBJECT_HEIGHT_M`, `scene.LIKE_SIZE`, `scene.AROUND_M` | Control algorithm: how a measured shape turns into a grasp or a match. Applied to whatever is measured |
