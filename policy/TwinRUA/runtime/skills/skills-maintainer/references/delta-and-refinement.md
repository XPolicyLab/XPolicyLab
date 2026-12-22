---
name: delta-and-refinement
description: Use when a fresh exposure changes an estimate or leaves one weak.
---

# Update the latest exposure

Use the latest exposure and the supplied changed-instance context. The host projects existing templates using each camera's calibration, including the moving wrist, accounts for occlusion, removes the robot mask and compares predicted visible material with batched SAM3 masks by intersection over union. Unchanged visible instances keep their poses. Review new material, changed geometry and uncertain identities. Omit unchanged records; omission does not delete an instance.

Give the best supported approximate extent and location when a detailed model is pending. Distinguish a single-view or assumed-support estimate from a multiview measurement. Publish current evidence even when the fit becomes weaker. Refine the same instance as evidence improves. Do not reconstruct a backlog of historical frames.
