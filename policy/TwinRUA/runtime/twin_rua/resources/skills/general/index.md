---
name: general-index
description: Select the playbook for the next operation.
---

# General manipulation skill index

Follow the RoboDojo startup order. Read the core workflow and Twin manual at startup. Load a specialized playbook only when its operation or failure arises. Skip files already in context.

## Core workflow

[`general/SKILL.md`](SKILL.md) covers instruction constraints, localization, motion clearance, grasp verification, recovery and completion.

## Manipulation playbooks

| Path | Read when |
|---|---|
| [`general/gripper/manipulation/SKILL.md`](gripper/manipulation/SKILL.md) | Grasp geometry and slip recovery, flexible materials, asymmetric orientation, alignment and insertion, helical engagement, handover, moving targets and moving receivers, live demonstrations and turn-taking |
| [`general/gripper/contact-and-support/SKILL.md`](gripper/contact-and-support/SKILL.md) | Continuous support, pushing, restraint, tool-mediated sweeping and gathering, constrained arcs, `press` and `strike` |
| [`general/gripper/contents-transfer/SKILL.md`](gripper/contents-transfer/SKILL.md) | Transferring loose contents, controlling flow, or verifying the resulting distribution |

## Motion and return

- [`robodojo/gripper/motion-control/SKILL.md`](../robodojo/gripper/motion-control/SKILL.md) covers motion profiles, clearance checks, IK rejection, interrupted execution and stagnation.
- [`robodojo/gripper/return-to-start/SKILL.md`](../robodojo/gripper/return-to-start/SKILL.md) covers joint homing, manual return and finishing-posture verification.

Use `read_skill` with the exact library path. Call `list_skills` without arguments to discover available paths. Current instructions, tool schemas and live observations govern execution.
