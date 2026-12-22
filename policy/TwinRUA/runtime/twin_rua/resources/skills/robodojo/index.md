---
name: robodojo-index
description: Startup order and RoboDojo references.
---

# RoboDojo skill index

Follow the system prompt. At startup read `robodojo/index.md`, then the following in order.

1. [`general/index.md`](../general/index.md) identifies the available manipulation playbooks.
2. [`general/SKILL.md`](../general/SKILL.md) covers constraints, localization, clearance, grasp verification, contact, recovery and completion.
3. [`robodojo/twin/SKILL.md`](twin/SKILL.md) covers `locate`, motion previews, spatial and visual queries, action receipts and tracking quality.

## Environment supplements

Read a supplement when its specific operation or question arises.

- [`robodojo/robot-reference.md`](robot-reference.md) covers X5 frames, metric gripper opening, jaw state and calibration geometry.
- [`robodojo/perception-reference.md`](perception-reference.md) covers slot-local coordinates, camera calibration, pixel conventions and wrist orientation.
- [`robodojo/gripper/motion-control/SKILL.md`](gripper/motion-control/SKILL.md) covers motion profiles, clearance checks, IK rejection, interrupted motion and recovery.
- [`robodojo/gripper/return-to-start/SKILL.md`](gripper/return-to-start/SKILL.md) covers `return_to_initial=true`, single-arm return and finishing-posture verification.

Use exact library paths with `read_skill`. Load specialized playbooks on demand and skip files already in context. Follow the current instruction, live tool schemas and observations.
