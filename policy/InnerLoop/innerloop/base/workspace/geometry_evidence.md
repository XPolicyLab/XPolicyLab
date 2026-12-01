# Geometry reference measurements

Fixed robot dimensions and current units are in `geometry_reference.md`.

The records below are reference measurements of the robot, its cameras and its gripper, some of them taken
with a thing in the hand. They name no task and no object of any task. Preserve their numbers as evidence, not universal accuracy
bounds, fixed pixel scales, settling durations or extra steps required for every action.

### Held or left behind

After a small verified lift, a thing that is held moves with the hand: in the wrist view it stays within a few
pixels of where co-motion predicts it, while a thing left on the table appears tens of pixels away. Compare the
"held" and "left behind" predictions after a small motion using fresh pixels. Closed fingers alone are
insufficient evidence of a hold, and a short lift or a small yaw does not establish that a hold survives a long
transport.

### Tracking and image scale

Across the tested poses, measured grasp-reference z differed from requested z by up to
about 3 mm; a small yaw command differed by about 1 degree. These are observed examples,
not universal bounds. Unknown object height can dominate single-view depth
error; these probes used matching features and reprojection checks to assess it.
A small ray-to-ray residual alone is not a guarantee that the pixel correspondence is
correct. In the near wrist views used here, scale was about 0.4 mm/pixel; this is not a fixed
scale for other camera poses or depths.

### Gripper settling probes

Bilateral robot-only probes confirmed empty stops near normalized gripper 0.185
(approximately 0.8 mm inner gap), despite command zero. A 20 mm width measured about
20.48 mm at the first post-command sample and 20.01 mm after a 0.4 s stationary wait;
reopening measured about 84.12 mm and then 88.78 mm. These are observations at tested
poses, not universal settling times. Settling occurred during executed simulation steps, not rendering or API waiting.
The empty-stop value did not distinguish an empty grasp from holding a thin object.

### Robot-only free-space checks

The robot-only probes used actual finger-link poses and robot meshes to check opening and offsets.
Reported tip/pad landmarks are derived from robot state and those fixed offsets; they are
not independent image measurements or contact sensors. Eight small free-space motions
had endpoint errors below 0.18 mm and 0.12 degrees in the tested poses; this does not
replace the larger task-pose errors above. Eight head-image edge patches agreed with
predicted displacement within about 1.1 pixels locally. Neither result bounds unseen
object localization, loaded motion, friction or grasp stability.

### Thin things and matching features

A thin thing can stay held at the same finger opening as an empty close, so the opening alone does not tell the
two apart. A thin edge covers only a few pixels in the head view, and mismatched features between the head view
and a wrist view produce millimetre-scale depth errors despite plausible geometry. An additional wrist view and a
comparison with the motion of the background help to identify ambiguous correspondences; weak template matches
stay unreliable. A projected-pixel agreement checks a correspondence locally; it does not establish metric
accuracy everywhere.

### Order of the jaw points

The ordered points encode a signed jaw axis: reversing the order of `p0` and `p1` commands a wrist roll of
nearly 180 degrees. Small translations and yaws reprojected within roughly 1-2 pixels in the tested wrist views.
One image does not establish that a released thing is seated and stable, and a sideways withdrawal beside a
narrow support can disturb it: withdraw along the approach line.
