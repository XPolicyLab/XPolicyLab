# TwinRUA submission compliance

TwinRUA embeds [`twin-rua 0.2.0`](../runtime/) and uses one policy for all RoboDojo tasks with
`arx_x5`, `joint` and `eval_batch: false`.

## Observation and control

The single-environment [evaluation client](../deploy.py) uses `TASK_ENV.is_episode_end()`,
`TASK_ENV.get_obs()` and `TASK_ENV.take_action(action)`. Shared validators check complete
action chunks against the environment schema. The standard batch loop supports validation
tests. The runtime accepts one environment. The client does not query
`TASK_ENV.task_name`, `seed_manager`, `robot_manager`, `camera_manager` or other simulator managers.

```text
RoboDojo ↔ deploy.py ↔ WebSocket ↔ Model ↔ episode bridge ↔ Adapter
                                                           ├─ X5 FK, FCL and GPU cuRobo v2
                                                           └─ EnvironmentService ↔ planner (loopback HTTP)
```

From `TASK_ENV.get_obs()`, the server uses both public instruction fields,
`obs["instruction"]` and `obs["extra_info"]["detailed_instruction"]` when present. It keeps each arm’s
joint vector, link6 pose and applied gripper reading, and three RGB arrays. It discards other
fields, including depth and scoring data. The instructions are joined by one blank line when
the detailed instruction is nonempty and distinct. The [prompt audit](../runtime/twin_rua/integrations/robodojo/official_prompt.py)
verifies the instruction digest, initial state metadata, public environment description and
tool profile. The protocol uses a neutral episode label and a fixed 10,000-step horizon.
Neither the label nor the horizon is supplied as a task hint. No layout file or seed is needed.

Head calibration uses the fixed 30° mount. Wrist poses combine public link6 transforms with
two fixed URDF joints and the configured X5 optical mount. Pinhole principal points use integer
pixel centers. The server estimates each fixed arm base from the public link6 pose and inverse
joint FK at reset, then checks each observation against the nominal base location.

The applied gripper command can lag the requested drive command. The estimator inverts the
0.2 clamp when active and limits unobserved pad travel to 19 mm per step. The closed reading
covers roughly 0.81–2.41 mm. A settled closure in this range prompts a wrist RGB co-motion
check before transport. A prior opening more than 1 mm above the deadband still triggers a
drop warning on collapse. A thin-contact hypothesis requires visual evidence for confirmation.

`visual_audit` magnifies the wrist pads for closed jaws and treats deadband readings as
ambiguous. After a plausible thin or compliant grasp, the first move within two attempts
that raises the hand at least 12 mm or displaces it at least 18 mm triggers one RGB review.
The Critic compares the saved wrist and fixed head views before and after motion. It reports
advisory evidence in `thin_grasp_critic` and a short verdict in
`feedback.thin_grasp_critic_summary`. It cannot change Twin attachment or veto a move.
`RD_THIN_GRASP_CRITIC` enables this check by default. Each request has a 30-second maximum
and uses a separate allowance of six reviews per episode (`RD_THIN_CRITIC_LIMIT`).

## Planner and agent roles

The runtime switches in [submission.py](../submission.py) are task-agnostic engineering
defaults fixed identically across all tasks and episodes. The planner environment excludes
external task, seed, skill-directory and harness overrides.

The policy server resolves the API key, removes variables containing
`KEY`, `TOKEN` or `SECRET` from the child environment and pipes the key to
[supervised_planner.py](../supervised_planner.py) through stdin. The planner runs with CUDA
hidden in its own process group. It uses an in-memory gateway, metrics-only mode and a fresh
session token. With `TWIN_RUA_METRICS_ONLY=1`, the gateway records the provider’s returned
`model` as `upstream_model` and its `system_fingerprint` when available from JSON or streamed
responses. Session files under `telemetry/exchange_*.json` retain these fields and token usage
after exchange cleanup. DeepSeek Files supports direct uploads and an optional broker.

The Operator and Maintainer each use `Sandbox.full_access` inside a separate
[Landlock launcher](../runtime/twin_rua/agents/codex/landlock_exec.py). The Operator writes to its
work, home and session scratch directories. The Maintainer uses a separate home with shell and web
search disabled. See [kernel requirements](../INSTALLATION.md#landlock). The launcher passes
`RD_MAINTAINER_REASONING_EFFORT=medium`. The embedded Maintainer explicitly sets its Codex
`model_reasoning_effort` to `none`.

## Episode lifecycle

The policy server warms a shared GPU cuRobo v2 `InverseKinematics` solver with 32 seeds and
creates the 128-seed solver on demand. Fixed-joint and connection checks use `metrics_rollout`.
A local worker can serve the same solver over a private pipe when the policy Python lacks
dependencies. Both modes require CUDA. A reset closes the preceding episode and retains the solver.

The first observation starts a supervisor thread. With `perception_mode: twin`, a missing or
unreachable SAM3 URL fails before planner launch. The three-second GET probe accepts any
HTTP response, including 404 and 405. The episode service listens on loopback.

Each step waits for a post-action observation or episode closure. A short poll returns
`[{"twin_rua": "wait"}]` while planning. A deliberate `finish` or evaluator termination permits
`[{"twin_rua": "hold"}]`. The client repeats the last dispatched action, preserving any zero
squeeze preload, or the validated observed joints if no action was sent. An empty chunk
raises `ValueError`. A crash, timeout, stall or exit without `finish` during an active episode
propagates through `get_action` as `RuntimeError`. Cleanup sends `trial_end` with an empty
dictionary, wakes pending steps and preserves the original failure.

Shutdown stops the planner group, closes the service and optionally prunes episode scratch.
Default cleanup preserves `agent.log` and session records such as `result.json`, `trajectory.jsonl`,
`telemetry/` and `twin/`. The evaluator owns termination, scoring and video.

In `EVAL_ENV_TYPE=debug`, the server validates decoded RGB and echoes observed joints without
starting GPU IK, SAM3 or the planner.
