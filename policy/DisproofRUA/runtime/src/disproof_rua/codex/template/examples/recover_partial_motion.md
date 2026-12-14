# Continue from a partial motion

An option when a failed Result still leaves useful physical progress.

stop_on_stall=True offers an inspection point; False retains native execution.
Neither setting establishes contact, task completion or global reachability.
After seeing a clear route and a suitable remaining target, one option is:

```python
print(robot.move_to(target, effector=effector, stop_on_stall=False))
```

A blocked wrist or object can instead motivate a different approach or retreat.
After a partial open-hand grasp, grasp(..., resume=True) can reuse a completed
opening and approach when the measured hand is open, empty and on that approach.
If the image already shows the intended material between the fingers, explicit
closure followed by observation is another possible choice.

When a lift stops with the object still held, the next operation may be only
the remaining lift. For a freshly inspected clear corridor:

```python
gripper = robot.actions.read_gripper(effector=effector)
if gripper.holding is True and lift_corridor_is_clear:
    print(robot.lift(remaining_height, effector=effector,
                     stop_on_stall=yield_for_inspection))
else:
    print(camera.observe(save_path="snapshots/check_grasp"))
```

This illustrates one response, not a ban on regrasping. Slip, an unsuitable
contact or a changed destination can justify another grip. A changed station
or path also offers a fresh feasibility question; the earlier failure described
that attempt, not every possible approach to the region.

Use the failure's phase and measured motion to choose the next step. A planner
or execution-path rejection before motion is different from tracking a route
partly, losing contact, or reaching a pose with residual error. Repeating the
same rejected inputs without a physical or geometric change adds no new route.
If a planned path needs more time than the requested action timeout, either
choose an observed intermediate target or allow sufficient time within the
remaining task budget. Reducing the timeout does not make that path faster.

For small corrections or narrow contact, choose `position_tolerance_m` and
`rotation_tolerance_rad` on `move_to()` or `return_home()` from the observed
geometry. A target already within tolerance may succeed without moving. If
`check_motion()` is available, use fresh RGB-D to compare candidate poses and
pass the whole observed load as `carried`.

Keep an allowance for release and the required terminal state before spending
the last steps on another correction. If the object relation is already met,
continue from that completed subgoal rather than starting pick/place again.
Necessary task waits still consume physical steps; use the actual turn or
mechanism feedback when deciding their duration.
