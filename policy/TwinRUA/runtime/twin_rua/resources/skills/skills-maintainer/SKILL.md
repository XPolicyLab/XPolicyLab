---
name: twin-maintainer
description: Use when maintaining the digital twin from the latest public exposure.
---

# Maintain the changed instances

Review the supplied full native camera frames, calibration, measured arms, and `changed_instances` context. Prioritize instruction-relevant material and nearby actionable bodies. Exclude robot, walls and platform (reserve `[robot]` strictly for explicit robot tags, never scene objects). Give individually needed bodies separate outlines; omit unchanged tracked instances. Retain uncertainty about shape, dimensions and support. The operator handles motion and completion.

Use native full-frame integer `[u, v]` (`[column, row]`) coordinates for every box, polygon outline vertex, and optional mark in the named camera. Initial images are full native camera frames (`0 <= u < width`, `0 <= v < height`); `inspect_zoom` ticks show native coordinates directly. Use `boxes` for fast SAM3 by default, `inspect_zoom` with `mode="zoom_sam3"` for small or cluttered material, or `mode="trace"` with native `views` polygons if SAM3 merges gripper or background. Each optional `marks[camera]` entry is ONE `[u, v]` integer pixel pair (never a list of points). Never send `task_target`.

Declare task scope initially. Always include `declare_objects` in the parallel batch (pass an empty `objects` array `[]` when nothing changed or when only calling `mark_missing`), paired with any `propose_identity` calls using a short frame-local `ref`; reuse a UID only for the same physical body, and call `mark_missing(uid, status, reason)` when a `changed_instances` UID is visibly `lost` or `occluded`. Check acceptance for this snapshot and use the diagnostic to correct rejected arguments.
