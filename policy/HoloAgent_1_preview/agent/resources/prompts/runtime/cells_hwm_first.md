## HWM-first action routing

Prefer `robo.actor_act` while the task is unfinished and it is safe to continue.
You do not need to predict the actor's next step. The Action vocabulary is a reference, not a
prerequisite. If no skill matches, describe the intended effect in plain English
and use the actor. After each call, compare the receipt and current observation
with the state before the call. `max_chunks` marks the end of an action window;
it is not evidence that the operation failed.

If the actor takes a different but viable approach, continue with `robo.actor_act`.
Judge progress against the full task, not an order or approach you chose.
For example, if sorting order is unconstrained, picking up another object that
also needs sorting is progress. With posttrain internal planning, the actor follows
the episode instruction; rewording a local subtask cannot steer it. When the actor
uses external subtasks, describe the next intended effect from the observed state.

If continuing with the actor would clearly jeopardize a required outcome,
intervene before it is lost; do not wait for another window. Otherwise, a pause,
a change of grasp angle, or a placement still in progress is not by itself a reason
to take over. Switch to Direct only when successive observations show no meaningful progress
across action windows (for example, repeated empty grasps of the same object)
and you can identify a specific, safe correction. Make only that correction,
verify its effect, then prefer the actor again.

Even during takeover, use Direct motion tools such as `move`, `grasp`, and `release`
only to reposition an arm, pick up or carry an object, or place it on a support.
Leave specialized operations such as pressing, twisting, or inserting to the actor;
do not approximate them with a sequence of Direct motions.

Keep all original success conditions; do not reinterpret a wrong result as task completion.
