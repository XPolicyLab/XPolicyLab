# Exploration Experience Library

After each exploration session, save results that another agent can verify or reuse. Search for related entries first and update an existing file if it covers the same topic. Choose a directory from the table below and create it when you save its first entry.

| Category | What to save | Example path |
| --- | --- | --- |
| Fact | A measurement or finding verified under specific conditions, such as a camera calibration result | `Fact/wrist-camera-calibration.md` |
| Memory | An account of what you tried, what problems you encountered, and what happened | `Memory/ibvs-oscillation.md` |
| Primitive_Skill | Reusable code that another task can call, such as `grasp()` or `ibvs()` | `Primitive_Skill/grasp.py` |

## Fact

Record the finding, the environment and conditions where it applies, the verification date, and the source of the evidence. For a calibration, include the device identifier, coordinate frames, transform direction, numerical values, and units. Link to the calibration record or verification log. After recalibration, identify which version the new result supersedes so agents reviewing earlier experiments can find the parameters used at the time.

## Memory

Start with the goal and initial conditions. Describe what you tried, what you observed, and which questions remain open. Include failed attempts. For example, if an image-based visual servoing (IBVS) controller oscillated, record the starting pose and gain, which parameter you adjusted, and how the error changed afterward. Label suspected causes as unverified and link to the run log.

## Primitive_Skill

Save the implementation as a source file. In its docstring or an adjacent document, describe its purpose, dependencies, preconditions, inputs, outputs, failure behavior, and how it was tested. Include a minimal call that matches the actual function signature. For example, document which coordinate frame `grasp()` expects for the target pose, the units for distance and angle, the required initial gripper state, and how the caller can tell whether the grasp succeeded.

One session can produce all three kinds of entries. If you calibrate a camera, investigate a pose error, and extract a reusable grasp function, save the calibration as a Fact, the investigation as a Memory, and the function as a Primitive_Skill. Use relative links so an agent reading the code can find both the calibration it relies on and the investigation that explains it.
