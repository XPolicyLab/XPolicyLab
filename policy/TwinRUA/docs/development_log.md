# TwinRUA development and evaluation log

TwinRUA embeds `twin-rua 0.2.0` in [policy/TwinRUA/runtime/](../runtime/). All tasks use the
same prompts, controller and general skills, including guidance on push direction. The planner
receives RoboDojo's short and detailed instructions without task-specific supplements.

## Engineering history

| Stage | Engineering work | Behavior |
| --- | --- | --- |
| v0.1 | Split the Operator and Maintainer roles | The Operator selects actions. The Maintainer updates the object inventory for the current episode. |
| v0.2 | Added ARX-X5 kinematics, FCL collision checks and gripper primitives | The controller checks motion against robot geometry and supports grasp, release, hold and press actions. |
| v0.3 | Added multi-view fitting with SAM3, object tracking and wrist alignment | The agent fits objects to segmentation masks from calibrated head and wrist cameras and tracks them across observations. |
| v0.4 | Added a stateless Visual Critic | Each review uses the supplied visual evidence without conversation history. The Critic checks scene state or assesses task completion against the instruction. |
| v0.5 | Integrated the native RoboDojo `EvalEnv` | The adapter uses GPU cuRobo v2, calibrated RGB and measured arm and gripper proprioception. The supervised planner receives the API key through stdin and keeps it only in memory. Separate Landlock policies isolate the Operator and Maintainer on supported kernels. |

[deploy.py](../deploy.py) starts the native service in the evaluation client.
[submission.py](../submission.py) applies 39 `RD_` settings, enables calibrated RGB and guard
logging, then attaches to each prepared layout with `Adapter.start(reset=False)`. The adapter
releases borrowed solvers on the simulator thread. RoboDojo retains the environment across
layouts, calculates the final reward and saves video. See [submission details](submission_compliance.md)
for the observation and process boundaries.

## Official evaluation record

No official success rate is recorded here. The [RoboDojo leaderboard](https://robodojo-benchmark.com/LeaderBoard)
is the source for published results. The evaluation record will include the run dates, provider
metadata, evaluator summary and rollout archive. CPU parity and WebSocket debug checks verify
integration only.
