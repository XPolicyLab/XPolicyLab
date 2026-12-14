# Adjust support height for a constrained approach

An option when the robot exposes Elevation and a chosen station or wrist pose
leaves the arm stretched, folded against itself or unable to approach a target.

One possible response is to inspect the whole arm and load, choose another
allowed support height, then reassess the original target:

```python
print(robot.state.elevation)  # Measured extension and hardware limits, in metres.
adjustment = robot.adjust_height(chosen_extension_m)
print(adjustment)  # Includes actual support travel, world TCP displacement and grip.
print(camera.observe(save_path="snapshots/after_height_adjustment"))
# Reconsider the unchanged world target using current arm/load observations.
```

Extension is measured from the mechanism's zero, not from the floor or table.
The arm and attached cameras may move with the support. Targets fixed in the
room retain their world coordinates; a home posture instead follows the support.
New images carry current camera calibration, while old observations remain old.

Height adjustment is one alternative alongside a new wrist pose, route or base
station. Its Result reports actual extension, TCP poses and grip contact; it does
not establish a clear grasp path, held-object identity or completed task success.

Choose the order of arm and support motion from the observed clearance of both
the arm and the load. After moving either, use the measured TCP and current
observations to reassess clearance.

If a carried object is inside a compartment, consider withdrawing it at its
current height before moving the support. For a fixed tool, account for its
contact point relative to the TCP, which may be the attachment frame. A fixed
tool has no jaw range and its effector state has `gripper is None`.

If the robot exposes a mobile base, use `approach()` or navigation to choose
another station. Navigation uses XY and yaw. Set standoff and clearance from
the base centre and visible body footprints, not the TCP or a tiny contact
patch. Allow space for the arm and load. Use the measured base position after
a turn or stall to choose a clear route or retreat. `return_home()` follows
the measured support or chassis motion from `base_pose`, not the original world
location of the TCP.
