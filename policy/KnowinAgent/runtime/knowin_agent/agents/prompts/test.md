## Evaluation Episode Policy

1. If `inspect_task_demo` is available, call it once at Turn 1 alongside reading the Official Detail Description.
2. Ground all targets, axes, and arm bindings in live calibrated observations.
3. If the Official Detail Description explicitly waives returning to initial poses, call `set_return_required(False)` early.
4. Before calling `finish("completed")`, settle contact (`wait(ticks=5)`), inspect `compare_with_demo_goal()`, and confirm every physical condition against live views and proprioception.
