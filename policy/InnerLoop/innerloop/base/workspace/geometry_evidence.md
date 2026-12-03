# Geometry reference measurements

Fixed robot dimensions and current units are in `geometry_reference.md`.

The records below are robot-only reference checks of kinematics, camera reprojection and empty gripper settling.
Preserve their numbers as observed examples, not universal accuracy bounds, fixed pixel scales, settling
durations or extra steps required for every action.

### Tracking and image scale

Across the tested poses, measured grasp-reference z differed from requested z by up to
about 3 mm; a small yaw command differed by about 1 degree. These are observed examples,
not universal bounds. Unknown object height can dominate single-view depth
error; matching features and reprojection checks help assess it.
A small ray-to-ray residual alone is not a guarantee that the pixel correspondence is
correct. In near wrist views, scale is around 0.4 mm/pixel; this is not a fixed
scale for other camera poses or depths.

### Gripper settling probes

Bilateral robot-only probes confirmed empty stops near normalized gripper 0.185
(approximately 0.8 mm inner gap), despite command zero. A 20 mm width measured about
20.48 mm at the first post-command sample and 20.01 mm after a 0.4 s stationary wait;
reopening measured about 84.12 mm and then 88.78 mm. These are observations at tested
poses, not universal settling times. Settling occurred during executed simulation steps, not rendering or API waiting.
The empty-stop value does not distinguish an empty grasp from holding a thin object.

### Robot-only free-space checks

The robot-only probes used actual finger-link poses and robot meshes to check opening and offsets.
Reported tip/pad landmarks are derived from robot state and those fixed offsets; they are
not independent image measurements or contact sensors. Eight small free-space motions
had endpoint errors below 0.18 mm and 0.12 degrees in the tested poses; this does not
bound loaded or extended-reach poses. Eight head-image edge patches agreed with
predicted displacement within about 1.1 pixels locally. Neither result bounds unseen
object localization, loaded motion, friction or grasp stability.

### Order of the jaw points

The ordered points encode a signed jaw axis: reversing the order of `p0` and `p1` commands a wrist roll of
nearly 180 degrees. Small translations and yaws reprojected within roughly 1–2 pixels in the tested wrist views.
