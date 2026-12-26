Use registered skill operations via `robo`, not external tools.

For tight contacts, the Python example in `general/gripper/grasp-geometry/references/contact-calculation.md`
works in a cell. Define its helpers once. Pass a saved scene receipt's published
`robot_calibration_path` to `read_hand`, then use `inspect_candidate` with observed
material and support geometry. If calibration or measurements are missing, do not
invent them. This screens candidates; it does not establish attachment.
