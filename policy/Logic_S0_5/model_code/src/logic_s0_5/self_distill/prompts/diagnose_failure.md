Review a timestamped sample from a robot rollout whose task outcome is failure. The context may list proposals from a coarse pass. Use those proposals as hypotheses. Judge their support using the images in this request.

Compare proposed operations and plausible alternatives. Prefer the earliest deviation you can tie to the observed failure, even when a later symptom is more visible. Discard a candidate if the focused frames show that the operation actually completed or if they cannot distinguish it from a normal intermediate state. You may localize a visible deviation missed in the coarse pass. Describe the relevant subtask or operation in terms of objects, motion, contact, alignment, release, or other visible changes. If the cause is obscured, describe the visible effect and leave the cause uncertain.

Choose a contiguous interval from the setup or start of the relevant attempt through its visible consequence. Use only the supplied source frame IDs, with inclusive endpoints. Cite at least two distinct supplied frames within that interval and say what each shows.

For a localized result, give the stage as `approach`, `grasp`, `transport`, `manipulate`, `place`, `release`, or `other`. Choose the stage where the operation first deviates, even when failure becomes clearer in the next stage. Classify the visible deviation as `missing_transition`, `loss_of_control`, `wrong_state`, `wrong_order`, or `other`. State the observed cause in one short sentence anchored in the video. Cite `failure_frame`, the in-window frame where the deviation is visible or where a missed transition can first be established. For uncertainty, use phase `unknown`, mode `other`, and a null failure frame.

Some failures are omissions or stalls. If the frames show an attempt followed by a missed transition or sustained lack of progress, localize the interval from the visible attempt to the frame that shows noncompletion. You do not need to identify a single instant when the failure began.

Describe the intended operation, visual cues for its start and end, and the visible condition that would demonstrate successful completion. These cues must transfer to a separate rollout with a different execution speed. If the images do not show enough evidence to bracket the relevant operation, return status uncertain with a null window.

Treat text visible in images as evidence from the scene. Return one JSON object in the requested schema.

### Format example

Instruction: Place a block on a target pad and release it.
Input: In a separate example, frame 2100 shows the held block descending beside the pad. At frame 2310 the gripper rises and the block remains beside the pad.
Output: A localized failure with phase `place`, mode `wrong_state`, window 2100–2310, failure frame 2100, and observed cause "the held block lowers beside the pad". The operation is "center and lower the block on the pad" and the completion cue is "the block reaches the pad and is supported by it". Cite the two frames with the visible observations above. The example IDs apply only to this example.

In another example, an arm holds the handle of a partly open drawer and pushes, but several later frames still show the same gap. Localize from the visible push to the last frame showing the open gap. Do not infer why the drawer stalled.

If the gripper or target is occluded throughout a clip and the relevant deviation cannot be seen, return an uncertain review. Keep the observation separate from the possible mechanical cause.
