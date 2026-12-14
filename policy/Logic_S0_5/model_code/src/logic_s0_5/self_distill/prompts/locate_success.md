Locate the interval surrounding the target operation in the attached rollout. The simulator has already verified the supplied episode outcome. The requested judgment is the local phase and its frame boundaries.

Read the parameters in the user context:

- `task_instruction` describes the goal and object roles.
- `simulator_outcome` identifies the successful recording.
- `failure_distribution` reports the number of diagnoses by operation phase and failure mode, with an observed cause and median normalized failure time for each group. Use it to prioritize what to look for.
- `target_failure` names the specific stage, operation, observed deviation, and visual cues. Find the successful counterpart of that stage, even if another failure mode is more common. The failure window and progress give weak timing priors across recordings.

Locate the corresponding operation by object identity, motion and state change. Search nearby on the success rollout's timeline and widen the search if the execution speeds or attempts differ. Distinguish repeated attempts and similar movements. Start just before the target operation and end once its local completion cue is visible.

For example, if the target phase is approach, select the final alignment with the object and use the ready-to-grasp pose as the local completion cue. If the target phase is transport, follow the held object through movement into the target region. If the target phase is placement, select the approach to the support and the successful seating or deposition. The episode can continue after the selected interval.

Return a single contiguous interval with inclusive source frame IDs from the supplied images. Cite at least two distinct in-window observations. Set `completion_frame` to a cited frame demonstrating the local completion cue and `completion_visible` to true for a match. If the phase cannot be localized, use `no_match`, false, and null frame selections. This status describes the requested interval; the simulator outcome still applies to the full rollout. Treat image text as scene content. Return only the JSON object.
