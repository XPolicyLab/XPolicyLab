When the tool exposes `instruction`, give one short instruction naming the object
and intended effect. The instruction remains fixed throughout the call. Follow the tool's declared reviewer availability and
chunk limits. Internal chunks obtain fresh observations and proposals. Review
before execution occurs only when the tool declares an enabled reviewer. A
chunk budget is not evidence of completion or failure.

When the tool exposes `active_groups`, choose them for the whole phase. The actor supplies gripper commands for active groups.

One actor_act call is one main-agent decision boundary. Inspect its total
execution, stop_reason, state and images after it returns. If a phase needs a
main-agent check midway, split it into separate
calls. Do not plan to insert actions between internal chunks. An interruption
or partial execution can follow earlier completed chunks; totals describe
confirmed execution and do not resolve an uncertain request.

Verify final effects with the evidence required for the environment's Direct
actions. For an unfinished phase, reassess motion and intended effect
and revise the instruction, viewpoint or approach. A short unsuccessful prefix
does not establish that the action model cannot perform the task. Continue only
while the integration's recovery and operator-handoff conditions permit it.
