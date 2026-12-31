---
name: inventory-and-outlines
description: Use when the latest RGB shows new or changed material.
---

# Declare visible material

Prioritize task-relevant material, then bodies near the gripper. Exclude robot, workspace walls and platform. Declare individually actionable bodies separately; use a coarse aggregate for a dense group with deferred members. Give each a short distinguishing label.

Trace visible material in the supplied full native camera frames (`inspect_zoom` ticks also report native full-frame coordinates). A patch between pads or a visible endpoint may cover only part of the body. Keep cutouts distinct from material and mark uncertainty where a single polygon cannot express a hole.

Supply `ref`, `label` (appearance-only: color, shape, material, markings, and current place—never task role or intended action), and `boxes` or `views` (plus optional `marks`, `mode`; never send `task_target`). Under each named camera, coordinates are integer native `[u, v]` (`[column, row]`) on the full camera image (`0 <= u < width`, `0 <= v < height`, top-left `[0, 0]`): `boxes[camera]` is `[u0, v0, u1, v1]`, `views[camera]` is 3–128 `[u, v]` polygon vertices, and optional `marks[camera]` is ONE `[u, v]` integer pair (never a list of points).
