# First-Principles Physical Failure Recovery

Never repeat a failed motion with identical parameters. Diagnose the physical cause from live observations and receipts:

| Observed Failure | Physical Root Cause | General Recovery Strategy |
| --- | --- | --- |
| Grasp missed or object shifted during lift | Single-view depth error, occlusion, or off-center contact | Move wrist camera overhead (`look_down`), re-measure target with multi-view `triangulate` or `ray_plane_points`, verify alignment with `preview_plan`, and re-grasp across opposing solid faces. |
| Motion stopped with `blocked` during insertion or placement | Mechanical misalignment against an edge, lip, or obstacle | Retract coaxially along the approach axis, re-measure both the held feature and destination opening from an oblique wrist view, correct lateral/angular offset, and re-approach with `guarded_insert`. |
| Planner returned `path_blocked` or unreachable IK | Workspace limit, wrist singularity, or inter-arm collision | Query `check_reach` for alternate wrist pitch/yaw, clear the inactive arm out of the corridor, lift via an unobstructed waypoint, or transfer across the workspace via `handover`. |
| `release_supported` returned `support_unverified` or `slipped_reclamped` | Grasp region occluded in camera view or object not yet stably supported | Adjust camera vantage or seat the object deeper onto its supporting surface/stop before re-attempting stability-verified release. |
| Visual discrepancy seen in `compare_with_demo_goal()` | Incomplete seating, unlatched mechanism, inverted orientation, or residual displacement | Measure the discrepant feature in 3D, apply a targeted corrective motion, re-settle, and re-verify before calling `finish`. |
