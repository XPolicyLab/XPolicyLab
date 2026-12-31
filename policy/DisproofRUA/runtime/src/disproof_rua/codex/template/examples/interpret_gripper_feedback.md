# Interpret a narrow or changing grip

An option when jaw width, contact feedback and the image seem inconsistent.

Use contact feedback and a current view to distinguish a narrow grip from an
empty closure. Jaw gap is one measurement in that check:

```python
print(robot.actions.read_gripper(effector=effector))
print(camera.observe(save_path="snapshots/gripper_feedback"))
```

A holding signal describes contact, not the identity or stability of the object.
The image can reveal a wrong contact or a body resting on its original support.
A changing jaw gap might indicate shifting contact or slip; loss of contact and
visible separation support a different conclusion. Release normally removes
contact, so a later small empty-hand gap is not evidence of a retained load.

Depending on those observations, continuing transport, adjusting the grip,
regrasping or gathering another view may each be useful. This example does not
require an extra lift or test motion after every closure.

Feedback without `holding` means the device has no holding measurement, not
that the hand is empty. Some devices do not measure holding at all.
Keep that uncertainty explicit. Existing images and observed material movement
may help choose the next stage, but do not turn a visual guess into a positive
sensor reading. A rigid-object Skill that requires confirmed holding may return
unknown; inspect the material before selecting explicit control stages instead.
