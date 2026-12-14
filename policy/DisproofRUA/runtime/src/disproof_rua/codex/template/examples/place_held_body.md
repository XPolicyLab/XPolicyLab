# Place an observed held body

An option when the object's pose and the destination geometry affect placement.

If check_motion is available, another option is to inspect a proposed placement
before moving: robot.check_motion(goal, via=[outside], frames=[camera.frame],
carried=held_body). held_body is a fresh estimate of the whole object's current
pose and extent, not just its contact patch. This can expose an arm or load
collision. A visible box is incomplete, and a clear numerical branch does not
certify the native controller's path; the result is advice for choosing a route.

Observe the body's pose relative to the destination. If that relation needs a
correction and there is visible clearance, an explicit alignment move can be useful:

```python
result = robot.move_to(
    alignment_pose, effector=effector,
    position_tolerance_m=position_tolerance,
    rotation_tolerance_rad=angular_tolerance,
    stop_on_stall=yield_for_inspection,
)
print(result)
print(camera.observe(save_path="snapshots/alignment_check"))
```

Select tolerances from the observed clearance and dimensions. Reassess the
body, the grip and the available retreat if contact blocks progress.
Choose a tolerance smaller than an intended fine correction. If the measured
pose already lies inside the requested tolerance, success may involve no motion.
Neither that success nor a reached TCP pose establishes the object's alignment.

For placement on a horizontal support, another available calculation accounts
for the observed TCP/body offset and body-bottom height:

```python
print(robot.place(support, carried=body, clearance=release_clearance,
                  effector=effector, stop_on_stall=yield_for_inspection,
                  position_tolerance_m=position_tolerance,
                  rotation_tolerance_rad=angular_tolerance))
```

Its inputs describe visible geometry. A changed grip or orientation can change
that geometry; hidden cavity walls and arm clearance remain uncertain. For a
beside relation, place_beside also accepts an observed reference and direction.
If placement has already succeeded and only retreat stopped, the remaining
operation may simply be a suitable retreat.
The placement precision applies to the final lowering pose; transit and retreat
retain device defaults. Releasing can shift an item, so compare its observed
support, position and orientation after opening. For a long tool, plan around its
working end as well as its grasped body; rotating the TCP also moves that end.
