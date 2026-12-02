# RSI local results

**Stock baseline:** 29/42 passes (~69%) in the 42-task seed-0 base-task sweep, one
RoboDojo simulation episode per task. This is the stock HarnessTree controller, not a
42-task no-meta result or the separate [native evaluation summary](../docs/local_seed0_summarize.md).

**No-meta RSI:** seed 0, one RoboDojo simulation episode per task (`arx_x5`, joint control).

| Task | Success rate (n=1) | Notes |
| --- | ---: | --- |
| `push_T` | 1.0 | Passed with the scene-derived block and pad geometry. |
| `swap_T` | 1.0 | Passed on rerun after adding the measured OBB fallback for an unreliable T footprint fit. |
| `sort_nesting_dolls_by_size` | 0.0 | Grip width × aspect recovered metric `HEIGHTS` (~52–133 mm), but the final slot check still missed. |

These are local verdicts, not multi-seed results. [No-meta run instructions](NO_META.md) describe
the no-oracle geometry boundary. The earlier offline Label-GT probes were diagnostic only.
