
## Task tools (`task`)

There is no depth sensor. Depth is estimated from the images of a wrist camera that has moved sideways by a few
centimetres, and whatever was measured that way is remembered: the head camera (which never moves) shows it in every
later observation, as long as the thing has not moved. Depth has gaps (smooth single-colour or glossy surfaces,
outlines) and never exists for a camera's own fingers, for the part its arm holds, or for the other arm.
You locate parts and decide grasps yourself, from the images and your own geometry; `task` gives you measured points
where you ask for them and checks a plan before you submit it. It never submits. Values are estimates. Every call is
logged in `/work/task_calls/`. Details: `help(task.<function>)`.

**How depth works.** `obs.depth` does not exist. Depth is a by-product of motion: whenever a wrist camera has moved a
few centimetres (any direction except straight along its viewing direction), what it sees is measured to about 1 mm.
All of it is remembered and drawn into the head camera (good to a few mm, valid while the thing has not moved). What a
gripper closes on and the place where a gripper opens are forgotten until a wrist camera measures them again.
`task.depth_status()` tells which camera has depth, for how much of its image and from where. Do NOT spend moves only
to obtain depth; steps are scarce. Precise depth is needed in few places (the final grasp position, an opening you
insert into, the working end of a held part just before a tight fit); everywhere else your own look at the images plus
coarse geometry is enough.

**check_plan(groups)**: before submitting a long move, a large rotation, two arms close together or the route
home, ask the controller (no motion, no steps used) whether it would accept these groups and how long they take:
per group `ok` / `rejection` (the exact refusal: not reachable, rotation detour, sweep, inter-arm clearance,
...), `motion_steps`, `gripper_steps`, `steps_upper_with_convergence`; for a group marked
`expect_contact` also `expect_contact_end_speed_m_s`, the commanded end speed of each moving arm. On a rejection
change the plan materially and check again. Contact, arrival mismatch and tracking deviation are not predicted.

**depth_status()**: which cameras have depth in this observation, for what share of the image and from where
(`measured now by this camera` / `remembered wrist-camera measurements`).
**point_3d(camera, pixels, mask=None)**: world position of image points you pick; each is `measured`, `interpolated`
(from reliable pixels nearby, inside your mask) or `None` with a `reason`; `sigma_mm`, `near_depth_edge`.
**region_points(camera, box_or_mask, fill=False)**: points of a region (your own colour mask works) and its
`known_fraction`; a centroid of a partly known region is biased.
**triangulate_points(camera_a, pixels_a, camera_b, pixels_b, observation_a=None, observation_b=None)**: the same
physical points in two views, no depth needed; check `ray_gap_mm` and `parallax_deg`.
**measure_gap(a, b, along=(0, 0, 1))**: the distance between two points you measured (results of `point_3d` or
`triangulate_points`, which carry `sigma_mm`), along the direction a condition is stated in: `along_mm`, `sigma_mm`,
`low_mm` / `high_mm` (-/+ 2 sigma). Use it for a completion condition that is a number: "more than T" holds only when
`low_mm > T`. Two wrist cameras that both already see the place give about 1 mm; a pair with the head camera gives several mm.
Use the views you already have: do not move an arm only to measure. When the range straddles T, the measurement
cannot decide: go further past the condition while steps remain.
**point_on_plane(camera, pixels, plane_z)**: viewing ray met with a horizontal plane (the table or a known top
surface); needs no depth, good for a coarse position from the head camera.
**segment_part(camera, prompt, box_hint=None)**: masks for a text prompt (segmentation on the host); a close-up may
need another wording than a far view.
**measure_openings(host)**: openings in the top surface of the part you name (`{"name": ..., "prompt": ...}`), each
with `center` on the rim plane, `long_axis`, `length_mm`, `width_mm`, `views`. Pick the one you mean visually; list
order is not identity. Prefer a value from a wrist camera that has just moved over the opening
(`cameras=["cam_<arm>_wrist"]`): remembered values are coarser.
**held_axis(arm, prompt)**: centre line of a straight elongated part in the gripper from its outline in two or three
cameras: no depth, no motion. `axis`, `point`, `low` / `high` ends, `plane_angle_deg`; `valid` only when the cameras
see it from different enough sides (both wrist cameras: about 1 deg and 2-3 mm).
**held_outline(arm, prompt=None, seed_px=None)** / **held_shift(arm, prompt, reference)**: outline of the held part in
the arm's own wrist camera (give a prompt, or `seed_px=[u, v]`, a pixel you pick well inside the part), and how it
changed since an earlier `held_outline` of the same hold: `held`, `moved`, `shift_mm`, `along_fingers_mm`
(+ = slipping out), `turn_deg`. No depth, no motion.
**look_at(arm, point, distance_mm=150)** / **side_view(arm, target, offset_mm=30)**: a pose whose wrist camera points
at `point` (the camera looks about 30 deg off the tool axis); a waypoint shifted sideways before `target`, which gives
that camera depth at `target`. Both cost steps: use them only where precise depth is needed and nothing else provides it.

Controller facts: "Cartesian segment is not reachable" = refused without moving (a top-down pose on the far half of
the table is often out of reach; take the final orientation at mid-table, then translate). "arrival mismatch" = the
arm stopped more than 5 mm short (contact); gripper commands planned for after arrival are cancelled.
