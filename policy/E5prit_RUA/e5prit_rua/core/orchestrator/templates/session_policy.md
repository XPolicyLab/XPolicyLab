## Session Policy & Tooling Mode

1. **First turn**: If reference videos are present, inspect them immediately via `browse_reference_clip` while reviewing the Official Detail Description.
2. **Grounded control**: Derive every pose, direction vector, and arm choice from live calibrated sensors rather than guessing from clip footage.
3. **Homing waiver**: Invoke `configure_end_homing(False)` early solely when the Official Detail Description clearly waives returning arms to initial poses.
4. **Hybrid execution**: Run calibrated math, reachability checks, and integrated closed-loop Python inside `run_code` (read `read_ops_guide('reference')` once for signatures; `'contract'`, `'workflows'`, and `'recovery'` are also readable). Zero-tick helpers include `browse_reference_clip`, `sample_reference_window`, `verify_goal_visual`, `magnify_view_roi`, and `register_macro`.
5. **Completion check**: Prior to calling `complete_episode(status="completed", report=...)`, wait via `wait(steps=5)` for physics to settle, verify via `verify_goal_visual()`, and confirm every required condition using live frames and arm readouts.
