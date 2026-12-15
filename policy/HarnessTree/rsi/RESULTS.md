# RSI local results

**Stock baseline:** 29/42 passes (~69%) in the 42-task seed-0 base-task sweep, one
RoboDojo simulation episode per task. This is the stock HarnessTree controller, not a
42-task no-meta result or the separate [native evaluation summary](../docs/local_seed0_summarize.md).

**No-meta RSI:** seed 0, one RoboDojo simulation episode per task (`arx_x5`, joint control).
Verified on the PR checkout after the `push_T` spurious-mat selection fix (`a41e215c` and
follow-ups). Geometry remains scene-only (no oracle / Label-GT / asset-table priors).

| Task | Success rate (n=1) | Notes |
| --- | ---: | --- |
| `push_T` | **1.0** | Passes after keeping the best measured T block + flat pad when a low-score mat mask also appears. |
| `swap_T` | **1.0** | Passes with measured OBB fallback when the T footprint fit is unreliable. |
| `sort_nesting_dolls_by_size` | **0.0** | Grip width × aspect recovers metric `HEIGHTS` (~52–133 mm); final slot check still misses. Honest residual, not a crash. |

These are local verdicts, not multi-seed results. [No-meta run instructions](NO_META.md) describe
the no-oracle geometry boundary. The earlier offline Label-GT probes were diagnostic only.
