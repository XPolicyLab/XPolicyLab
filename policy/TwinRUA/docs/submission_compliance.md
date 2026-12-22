# TwinRUA submission compliance

TwinRUA embeds [`twin-rua 0.2.0`](../runtime/) and uses one policy for all RoboDojo tasks with
`arx_x5`, `joint` and `eval_batch: false`.

## Observation and control

The agent receives the official task name and the exact short and detailed instructions separated
by a blank line. The [prompt audit](../runtime/twin_rua/integrations/robodojo/official_prompt.py)
checks the instruction and public robot description before the Operator starts.

[deploy.py](../deploy.py) starts the native service in the evaluator process. The embedded
`Adapter` calls `capture_geometry` with calibration enabled and `depth_enabled=False`. It uses
measured joint and finger positions and computes the physical pad gap in metres from link6,
link7 and link8. Motion uses native `DualKinematics`, FCL `InterArm` checks and the simulator's
32-seed GPU cuRobo v2 solver with a lazy 128-seed fallback.

The adapter uses the live step count and end flag. It reads no simulator scores, success flag,
step limit or scene-object poses. The adapter supplies a fixed protocol horizon of 10,000 steps.
The prompt excludes this field. Layout files are hashed for episode identity only.

## Planner and agent roles

The evaluator runs the HTTP service on loopback and executes native requests on the Isaac thread.
The planner runs in a separate process group with CUDA hidden. The host strips credential variables
and passes the upstream key through stdin. [supervised_planner.py](../supervised_planner.py)
places it in the in-memory gateway and private CLI configuration, enables metrics-only mode
and generates a fresh local session token. DeepSeek Files supports direct uploads and an optional broker.

The Operator and Maintainer each use `Sandbox.full_access` inside a separate
[Landlock launcher](../runtime/twin_rua/agents/codex/landlock_exec.py). The Operator writes to its
work, home and session scratch directories. The Maintainer uses a separate home with shell and web
search disabled. See [kernel requirements](../INSTALLATION.md#landlock). The launcher passes
`RD_MAINTAINER_REASONING_EFFORT=medium`. The embedded Maintainer explicitly sets its Codex
`model_reasoning_effort` to `none`.

## Episode lifecycle

The evaluator selects the planner Python from `TWIN_RUA_PLANNER_PYTHON`, then `planner_python`,
then the policy server's `planner_runtime` response. It falls back to its own Python if it can
import `openai_codex`. In RoboDojo, a failed interpreter, API key or FCL check prints the error
and exits the evaluator with status 1 before the episode starts.

Each layout gets a fresh adapter and planner. The policy leaves scoring, termination flags, video
and environment shutdown to RoboDojo. This includes the evaluator's final check after a zero-step
return. PhysX exceptions propagate to RoboDojo's recovery loop after cleanup.

The owner thread keeps servicing requests during end grace and shutdown, including solver release.
Default cleanup preserves `agent.log` and session records such as `result.json`, `trajectory.jsonl`,
`telemetry/` and `twin/`. The evaluator's results are authoritative.

With `EVAL_ENV_TYPE=debug`, the WebSocket server validates decoded RGB and echoes observed joint
state without starting the native service or planner.
