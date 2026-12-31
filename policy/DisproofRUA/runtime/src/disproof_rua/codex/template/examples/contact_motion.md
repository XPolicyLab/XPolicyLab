# Move a sliding or hinged mechanism

An option when the object follows a constraint rather than a free lifting path.

For an observed sliding constraint, one way to express a pull is:

```python
result = robot.pull(direction, distance=distance, axis=None,
                    rotate_tool=False, effector=effector)
print(result)
print(camera.observe(save_path="snapshots/contact_progress"))
```

The direction and distance here came from the visible mechanism. For a hinged
grip, an observed axis can help pull adjust its tangent as the TCP path changes.
When the pivot is sufficiently clear, turn_about is another available option:

```python
print(robot.turn_about(pivot.pose.position, axis=world_axis,
                        angle=angle, effector=effector))
```

Uncertain pivots can make a short observed pull more informative than a guessed
large turn. Partial TCP travel may still change the mechanism, so a new image
can help distinguish remaining work from an unsuitable contact. An ungripped
panel might instead admit a push. These options do not provide force sensing
or full-arm collision planning.
The result now reports measured TCP travel, grip readings and the specific
progress/axis/wrist check that stopped it. These are not measured mechanism
joint angles. If a pull advances at first and then stalls, reobserving the
remaining opening and comparing another grip, wrist or station may help more
than repeating the same motion. The appropriate recovery depends on the scene.
