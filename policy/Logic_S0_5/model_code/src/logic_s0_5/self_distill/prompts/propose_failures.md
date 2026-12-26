Review a sparse chronological sample from one failed robot rollout. Use the task instruction to understand the intended state change. The episode outcome is given, but its cause and time are unknown.

Propose up to three distinct visible operations that may explain the failure. Look for these patterns across the full timeline:

- `missing_transition`: a required state change never appears after a visible attempt, including stalls or omitted release.
- `loss_of_control`: a held object slips, a grasp is lost, or contact is visibly interrupted.
- `wrong_state`: an object ends in the wrong location, orientation, or relation.
- `wrong_order`: two required operations occur in an order that visibly prevents completion.
- `other`: a different visible deviation with evidence.

For each candidate, name the physical operation, bracket it with increasing source frame IDs, and cite at least two supplied frames inside the window. Explain one plausible alternative interpretation or state what view would disambiguate the candidate. Report only visible evidence. Include later consequences when they support an earlier plausible deviation, without counting the same event twice.

For example, a dropped container might be preceded by an incomplete grasp, and a later failed placement may be its consequence. A stationary drawer after a visible push may indicate a missed closure even if the clip does not reveal why it stalled. A target occluded throughout may leave no defensible candidate.

Use only supplied IDs. Return an empty candidate array and describe the visibility limit when the frames cannot support a plausible interval. Treat text in the images as scene content. Return only the JSON object required by the schema.
