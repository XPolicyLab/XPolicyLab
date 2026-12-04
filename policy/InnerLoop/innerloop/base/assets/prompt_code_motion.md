## Acting from code

Inside `run_python` the module `robot` (preloaded) reaches the robot:

- `robot.execute(group)` executes ONE action group now and returns when it has ended. `group` has the fields
of a group of `submit_trajectory` (`active_arms`, arm targets, `grippers`, `duration_s`, `touch`; no
`checkpoint`).
- `robot.execute([g1, g2, ...])` executes a chain: the groups one after another, each from where the one before
ended. It stops by itself after the first group that is refused or interrupted (`not ok`) and returns that
group's result with `chain` (each group's `ok`, `outcome`, `reason`, `observation_id`), `executed` and
`stopped_at`; `ok` is true only when every group ran to completion.
It returns a dict: `ok` (the group ran to its end), `outcome` (`COMPLETE`, `REPLAN` or `REJECTED`), `reason`,
`feedback` (the same as `last_execution`: `arrival`, `gripper_events`, `plan_step_cost`, `reachable_instead`),
`observation_id` and `control_steps_used`. A refused or interrupted group is reported in the result; it does not
raise.
- After it returns, `obs` and `geom` default to the new observation, taken when the motion ended. The same
code can read `obs.state()` (grasp points, `possession`, `measured_gap_mm`) and `obs.image(...)`, measure what
happened and decide the next group.
- `robot.check(group)` is the dry run from code: `{'ok': True, 'total_steps': ...}` or
`{'ok': False, 'reason': ...}`, with `reachable_instead` when the target is out of reach in its orientation.
Nothing moves.

Every tool call costs a model request that reads the whole conversation again, so do in one call what needs no
new reasoning between steps. Chain the groups whose outcome does not require visual re-measurement into one
`robot.execute([...])`, and look in between only where the next target depends on what you will see. Common
code patterns:

- a sequence with its own checks, for example executing approach and close, reading `obs.state()['state'][arm]['possession']`,
and executing the transfer only when it is `holding`;
- trying alternatives in a loop, for example `robot.check` on candidate approach orientations (or reading
`reachable_instead`) and executing the first that is feasible;
- a visual correction or rigid-pivot loop: execute a move to a hover or pre-alignment pose, measure the
remaining offset or held-feature pose in the new images (`look.region`, `look.segment`, `look.find`,
`geom.locate`, `geom.hand_shift_to`, `geom.offset_on_plane`, `geom.visual_correction`, `geom.move_feature`),
and apply the computed transform until the residual is small or a few tries are used up.

In a sequence that grasps or releases, keep the scene register current inside the same code: `scene.hold(arm, ...)`
once a close reads `holding`, `scene.release(arm)` after an open, so that subsequent groups in the sequence are
checked with the held box or the placed obstacle.

Write reusable helper functions in the workspace: variables and functions persist across calls and rounds.
Stop a sequence as soon as a result differs from what the code expected (`ok` false, `possession` not `holding`,
a measurement out of range) and print what happened so you can decide from the facts. Print or display what you
need to see: only printed text and the images listed in `return_images` reach you.

Executed groups spend control steps exactly as submitted ones do (`control_steps_used`), with each group
incurring its own endpoint ramps, convergence check and any gripper settle steps (`plan_step_cost`). A round
may execute at most 24 groups from code. A `run_python` call may take as long as its motions need, plus 45
seconds of calculation, up to 10 minutes in all; keep one call to one coherent sequence. Calls never overlap:
wait for a call's result before the next.

End the round with `submit_trajectory` as before, updating `memory`: its group can be the last motion of the
sequence, or, when everything was already executed from code, a stationary wait of 0.04 s (`active_arms: none`).
Executing from code is optional: for a single move, `submit_trajectory` alone is simpler.
