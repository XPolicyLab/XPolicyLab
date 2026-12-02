# No-meta RSI geometry (no oracle)

**This run did not hack an oracle.** For `push_T`, `swap_T`, and `sort_nesting_dolls_by_size`,
object geometry comes from live RGB, SAM3 masks, and robot proprioception, including fresh
wrist frames after acknowledged joint commands where used. The camera, robot, and table-plane
calibrations are workspace inputs, not asset dimensions. The no-meta geometry path never reads:

- Simulator ground truth: `get_instance_pose`, instance bbox vertices, or `layout_manager`.
- Label-GT or asset catalogs, or scored probe JSONs.
- Stock hard-coded asset tables: `HEIGHTS`, `T_POLY`, `PAD_POLY`, `AREA_RATIO`, `TABLES`,
  and `OBL_BH`. The overlay removes the literal definitions from the AST before compilation.
  The names still exist in the executed code where needed by the stock controller, but their
  values come from scene measurements.

Earlier offline **Label-GT RSI diagnostics** (GT-align probes) compared vision estimates with
ground truth for diagnosis only. Neither the probes nor their outputs feed the no-meta run.
The stock RoboDojo evaluator still determines success; its verdict is not a geometry input.
This boundary applies to the three opt-in overlays, not to the stock 42-task sweep or other
HarnessTree tasks.

## What changes at runtime

- **`push_T` and `swap_T`:** Project SAM3 head silhouettes onto the estimated top plane (the
  calibrated table plane for the pad), and fit the crossbar and stem using the measured OBB
  headings. Use the measured OBB footprint when the T fit is unreliable. `swap_T` combines
  the two color-labeled block measurements. The stock color trackers still update poses.
- **`sort_nesting_dolls_by_size`:** The [size ladder](SIZE_LADDER.md) uses passive initial views
  to recover rank, heights, collision extents, and gripper widths. When SAM3 mask area is the
  size cue, grip width × aspect recovers metric heights despite foreshortening. The stock
  discovery, ranking, and pick logic still runs; RSI does not supply pick positions.

`rsi_overlay.py` wraps the skill loader only in the dedicated policy process. It saves the
exact transformed source for audit and leaves `../programs/` untouched. See [Results](RESULTS.md)
for the stock sweep and the three no-meta seed-0 verdicts.

## Reproduce and audit

Use a RoboDojo workspace with this checkout importable as `XPolicyLab/` beside `env_cfg/`.
If the simulator checkout is separate, set `ROBODOJO_ROOT` to it. Install the HarnessTree
policy dependencies and start SAM3 as described under [Model Assets](../README.md#model-assets).
`HARNESS_SAM3_URL` defaults to `http://127.0.0.1:8810`. Use a simulator GPU separate from SAM3
when possible; the optional second argument to `run_nometa.sh` selects it (default `0`).

```bash
WORKSPACE=/path/to/RoboDojo
POLICY_DIR="$WORKSPACE/XPolicyLab/policy/HarnessTree"
export POLICY_PYTHON=/path/to/harness-policy/bin/python
export EVAL_PYTHON=/path/to/robodojo-eval/bin/python
export PYTHONPATH="$WORKSPACE${PYTHONPATH:+:$PYTHONPATH}"

for task in push_T swap_T sort_nesting_dolls_by_size; do
  bash "$POLICY_DIR/rsi/run_nometa.sh" "$task"
done
"$POLICY_PYTHON" -m XPolicyLab.policy.HarnessTree.rsi.parse_nometa
```

Omit `EVAL_PYTHON` if the policy environment can also run the RoboDojo sim client. The runner
uses `arx_x5` joint control, seed 0, and `EVAL_NUM=1`. Logs, `runs/<tag>/overlay/<task>.py`, and
the native `eval_result/` go under `HARNESS_RSI_RUN_DIR` (default
`${XDG_STATE_HOME:-$HOME/.local/state}/xpolicylab/harness-rsi`), outside the checkout. The parser
requires a single completed layout-0 evaluator record for a verdict and checks it against the
policy's success flag when available. A missing verdict is not counted as a failure.

Run the tests without Isaac Sim or SAM3 using the same `PYTHONPATH`:

```bash
"$POLICY_PYTHON" -m unittest discover -s "$POLICY_DIR/rsi" -t "$WORKSPACE" \
  -p 'test_*.py'
```

The tests compile the three transformed sources and check that the formerly literal asset
bindings come from `_rsi`. The `XPolicyLab.policy.HarnessTree.rsi.rsi_tool` module also offers
an offline CLI (`--help`) for converting raw estimator JSON, not scored probes.
