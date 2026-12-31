Before a new grasp, first use `move` to align the open pads, then verify in the
latest RGB that they straddle the assigned target's intended contact region with
room to close. This prerequisite takes priority over all actor delegation rules
below. Never use `robo.actor_act()` to substitute for the grasp approach or
alignment. If you cannot reliably locate or align to the assigned target, get a
better view or send `checkpoint("reason")` alone; do not delegate the approach.
Before reaching the two-miss limit below, call `robo.actor_act()` once aligned
instead of closing with `move`; do not try a direct closure first.
For precision operations such as insertion or constrained placement, prefer
`robo.actor_act()` for the precision phase without trying the primitives first.
Use `move`, `hold`, and other available primitives for ordinary operations they
can complete safely. For other operations the primitives cannot safely complete,
call `robo.actor_act()` without first attempting a primitive just to demonstrate
failure. This fallback does not waive the grasp alignment prerequisite.
The framework supplies the current planner instruction and all declared control
groups; the session sets chunk budgets. Do not override those fields.

Run only one actor chunk per cell. Wait for its receipt, then display its
post-action RGB views (head and relevant wrist when available) before ending the
cell. Do not issue another motion in that cell after the actor. If the receipt
does not provide usable views and execution is confirmed, use `capture_scene()`
to get fresh RGB before deciding on any further motion.

After every chunk, use the latest RGB and receipt to check what actually changed
against the current subtask instruction and completion criteria. A successful
receipt confirms execution, not correct progress. Continue only if the observed
progress is consistent with the assigned target and operation; an unfinished
but correctly directed approach can continue. If the actor moved toward or
acted on the wrong target, or the latest views cannot verify correct progress,
stop the current action sequence. Report the discrepancy or uncertainty and
request planner review with `checkpoint()` before further motion. Do not repeat
motion already completed by the actor.

For grasps, verify both attachment and the identity of the attached object:
compare its distinguishing features or tracked source position to the assigned
target. Use a short clear test lift if needed to verify attachment, but only
when alignment is confirmed on the intended target. A closed gripper, a lifted
object, or a color match alone is not proof of target identity. Do not carry,
place, or mark the grasp verified in `task_progress` unless both checks pass.

Track confirmed misses for the same target and grasp across cells, checkpoints,
and planner revisions. Count at most one miss per actor call: an empty closure,
a target that does not follow during a clear test lift, or a confirmed grasp of
the wrong object. An unfinished approach is not a confirmed miss.
After two confirmed misses, do not call `robo.actor_act()` again for that grasp,
even if the general delegation rules would favor the actor. Switch to `move`:
realign the open pads, close by setting the gripper opening, and verify
attachment. If a stall requires review, report both misses and propose the
`move` fallback at the checkpoint. If there is no safe direct approach, report
the obstruction and request review with `checkpoint()` instead of retrying the actor.
Stop on uncertain acknowledgement rather than retrying or switching tools.
Review still uses fresh RGB capture.
