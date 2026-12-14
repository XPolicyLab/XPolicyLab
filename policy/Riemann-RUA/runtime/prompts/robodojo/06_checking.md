# 6. Checking and recovering

Verify every key step before proceeding:
- Inspect the returned `Move` and `Grip` receipts (`.ok`, `.reached`, `.blocked`, `.holding`,
  `.width_m`).
- After grasping, placing, pushing, or inserting, call `robot.look(...)` to visually confirm the
  actual scene state. A current picture is the only proof of where objects ended up.
- When placing an object inside a container, hole, slot, or holder, verify visually that it is
  seated properly rather than resting on the rim.

When something fails:
- Identify the physical cause from the current image and receipts (missed alignment, slip,
  kinematic reach limit, or contact obstacle) and adjust the position, orientation, height,
  opening, or arm choice accordingly rather than repeating identical parameters.
- If an object is dropped or shifted, re-locate it in the current camera view and recover.

Following the official task description:
- Satisfy every spatial relation, ordering, tool-use, and process constraint stated in the official
  Detail Description while leaving unrelated objects undisturbed.
- Keep containers, fixtures, and stacks upright and stable.
- When the official task description requires opening both grippers and returning both arms to
  their initial poses, finish with `robot.gripper(..., 'open')` and `robot.home()`, then verify
  visually before calling `finish(...)`.

Pictures:
- The conversation keeps the initial start pictures and the most recent pictures within the context
  window; older intermediate pictures are archived automatically. Call `robot.look(...)` whenever
  you need a fresh view, and summarize key observations in your own reasoning/code output.
