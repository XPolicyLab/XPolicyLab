## Acting from code

Inside `run_python` the module `robot` (preloaded) reaches the robot:

- `robot.execute(group)` executes ONE action group now and returns when it has ended. `group` has the fields
of a group of `submit_trajectory` (`active_arms`, arm targets, `grippers`, `duration_s`, `touch`; no
`checkpoint`).
- `robot.execute([g1, g2, ...])` executes a chain: the groups one after another, each from where the one before
ended. It stops by itself after the first group that does not end as planned (refused, interrupted, a close
that missed, a held thing lost) and returns that group's result with `chain` (each group's `ok`, `outcome`,
`reason`), `executed` and `stopped_at`; `ok` is true only when every group ran as planned.
It returns a dict: `ok` (the group ran to its end), `outcome` (`COMPLETE`, `REPLAN` or `REJECTED`), `reason`,
`feedback` (the same as `last_execution`: `arrival`, `gripper_events`, `contact`, `lost`, `grasp_missed`,
`plan_step_cost`), `observation_id` and `control_steps_remaining`. A refused or interrupted group is reported
in the result; it does not raise.
- After it returns, `obs` and `geom` default to the new observation, taken when the motion ended. The same
code can read `obs.state()` (grasp points, `possession`, `measured_gap_mm`) and `obs.image(...)`, measure what
happened and decide the next group.
- `robot.check(group)` is the dry run from code: `{'ok': True, 'total_steps': ...}` or
`{'ok': False, 'reason': ...}`, with `reachable_instead` when the target is out of reach in its orientation.
Nothing moves.

Every tool call costs a model request that reads the whole conversation again, so do in one call what needs no
new reasoning between steps. Chain the groups whose outcome you can foresee into one `robot.execute([...])`:
approach, descend, close and lift are one chain; the chain stops itself when something does not go as planned.
Look in between only where the next target depends on what you will see. Also:

- a short sequence with its own checks, for example approach, guarded descent (`until_contact`), close, read
`possession`, and lift only if it is `holding`;
- trying alternatives in a loop, for example `robot.check` on several approach orientations and executing the
first that is feasible;
- a correction loop: execute a small move, measure the remaining offset in the new images (`look.region`,
`look.find`, `geom.hand_shift_to`, `geom.offset_on_plane`), and repeat until it is small enough or a few tries
are used up.

In a sequence that grasps or releases, keep the scene true inside the same code: `scene.hold(arm, ...)` once a
close reads `holding`, `scene.release(arm)` after an open, so that the next group of the sequence is checked
with the thing in the hand or back on the table.

Write such sequences as functions and keep them: the workspace persists, so later rounds can call them again.
Stop a sequence as soon as a result is not what the code expected (`ok` false, `possession` not `holding`, a
measurement out of range) and print what happened, so that you can decide with the facts. Print or display
what you need to see: only printed text and the images you list in `return_images` reach you.

Executed groups spend control steps exactly as submitted ones do; watch `control_steps_remaining`. A round may
execute at most 24 groups from code. A `run_python` call may take as long as its motions need, plus 45 seconds
of calculation, up to 10 minutes in all; keep one call to one coherent sequence. Calls never overlap: wait for
a call's result before the next.

End the round with `submit_trajectory` as before, updating `memory`: its group can be the last motion of the
sequence, or, when everything was already executed from code, a stationary wait of 0.04 s (`active_arms: none`).
Executing from code is optional: for a single move, `submit_trajectory` alone is simpler.
