# Measure geometry from camera views

Measure a visible contact patch or remember landmarks for later in the task.

Use a distinct save path for each view you want to retain. `observe()` returns
the paths to `raw.jpg`, `annotated.jpg`, and `observation.json`, plus the frame
`sequence` and detected `objects`. A relative save path starts in the script's
working directory. Reusing a save path overwrites its files.

## With RGB-D

Use `obj.pose.position` and the three values in `obj.extent` to inspect a detected
Object. It has `id`, `pose`, `extent`, `region`, `camera_id`, and `bbox`, not a
semantic `label`. A detection may contain a robot or background fragment.

If `segment_region()` is available, select a visible contact patch with
`camera.segment_region(box, seed=(x, y), save_path="snapshots/part")`. Inspect
`foreground.png` and the returned extent before passing the Object to `pick()`
or `grasp()`. If segmentation is unavailable or a visible rim, handle or support
has no ID, `camera.measure_region(box, seed=(x, y))` can return an anonymous
Object. Neither call recaptures the scene. Boxes (`xyxy`) and seeds use 0..1000
coordinates, with top-left origin, x right and y down. Put the seed on the visible
material, narrow mixed-depth selections, or choose another view if the result is
missing or implausible. These methods measure visible patches, not identity,
graspability, hidden geometry or container interiors.

## With calibrated RGB and no depth

When RGB reconstruction is available, `segment_region()` estimates a visible
surface from the current synchronized views. If the patch has too little support
in another view, inspect it from a better viewpoint.

## Remember landmarks across views

Record a stationary landmark when you can see it so that you can use its world
position later, even if the gripper blocks the view. Mark the same point in
`raw.jpg` from different calibrated viewpoints. Use original image pixels, not
0..1000 coordinates. Convert normalized x/y by multiplying by the image
width/height and dividing by 1000. Use the observation path and sequence from
the same successful capture.

```python
from disproof_rua.camera import SceneMemory

view = result.value  # From this view's successful camera.observe()
memory = SceneMemory("scene_memory")
memory.label(view["observation"], {"fixture": {"hole": (x, y)}}, expected_sequence=view["sequence"])
```

Label the hole from another view with the same names. Later, reopen the same
journal and retrieve the estimate, provided the fixture has not moved:

```python
fixture = SceneMemory("scene_memory").get("fixture")
hole = fixture["landmarks"].get("hole") if fixture else None
if hole and hole["estimate"] is not None:
    hole_position_m = hole["estimate"]["position_m"]
```

For alignment, combine the remembered hole position with fresh evidence about
the held part. A measured `gripper.width_m` can constrain the part's width between
the jaws when they contact opposing faces. `gripper.commanded_opening` cannot
substitute for that measurement. `memory.measure(id, start, end)` returns the
distance between two estimated landmarks in metres, or `None` if either is
unresolved. If an object moves, call `memory.mark_moved(id, after_sequence=sequence)`
with the last pre-move sequence and reobserve its landmarks.
