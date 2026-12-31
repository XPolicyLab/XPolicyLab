---
name: held-and-released
description: Use when attachment evidence changes at the pads.
---

# Interpret held and released material

Associate a held observation with the relevant arm only when material is visible between its pads. Use current measured arm geometry and the visible outline to distinguish the body from the gripper. A command or a matching label cannot establish the binding.

While the body is hidden the host can propagate a conditional pose from its attachment transform. On release the old transform no longer describes its pose. Use fresh visible material for a new estimate. A release without new visual evidence leaves its location unverified.

Declare visible material with the same frame-local ref. The host tracks attachment and release from the available evidence.
