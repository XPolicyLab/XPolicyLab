# Local verification (2026-12-01)

Packaging / debug closed-loop on head `7edde9ab` (note file landed in that commit on top of `8dac0c42`). One-GPU simulator smoke on the same `policy/HarnessTree` tree. Not an official multi-seed listing.

## Packaging / debug (PASS)

- `bash -n` on launchers; `python -m py_compile` across model / deploy / SAM3 client+serve / programs
- Third-party scan: policy needs `numpy` / `cv2` / `PIL` / `scipy` — all in `install.sh` (clean venv install OK)
- `scripts/check_sam3_paths.sh` PASS (routes `/segment` + `/segment_point`, default `http://127.0.0.1:8810`, SHA-256 pin; weight hash verified)
- `python -m unittest discover -s policy/HarnessTree/tests`: **15 passed, 2 skipped** (skips need RoboDojo / evaluator source beside the checkout)
- `EVAL_ENV_TYPE=debug` `eval.sh` plain + `DEBUG_OBS_ENCODED=1`: both reached `[MAIN] eval finished`

### Debug log tails

#### Plain

```text
[MAIN] start server, policy_server_port=48427
[Model] Mode: debug hold; SAM3: http://127.0.0.1:8810
[CONNECTED] Policy server ready on localhost:48427
[MAIN] start client, server=localhost:48427
[CONNECTED] websocket policy server connected: ws://localhost:48427
[TestEnv] Episode finished
...
[MAIN] eval finished
[MAIN] kill server 2441452
```

#### `DEBUG_OBS_ENCODED=1`

```text
[MAIN] start server, policy_server_port=42031
[Model] Mode: debug hold; SAM3: http://127.0.0.1:8810
[CONNECTED] Policy server ready on localhost:42031
[MAIN] start client, server=localhost:42031
[CONNECTED] websocket policy server connected: ws://localhost:42031
[TestEnv] Episode finished
...
[MAIN] eval finished
[MAIN] kill server 2442189
```

## Simulator smoke — one GPU, `push_T`, n=1 (PASS)

Reproducible shape (RoboDojo workspace with `env_cfg/` beside `XPolicyLab/`, Isaac eval env, SAM3 serving):

```bash
POLICY_DIR=/path/to/XPolicyLab/policy/HarnessTree
# SAM3 on GPU 0:
/path/to/sam3-env/bin/python -u "${POLICY_DIR}/scripts/serve_sam3.py" \
  --checkpoint "${POLICY_DIR}/checkpoints/sam3/sam3.pt" \
  --host 127.0.0.1 --port 8810

export HARNESS_SAM3_URL=http://127.0.0.1:8810
export EVAL_ENV_TYPE=sim
export EVAL_NUM=1
bash "${POLICY_DIR}/eval.sh" RoboDojo push_T eval-only arx_x5 joint 0 0 0 \
  <policy_conda_env> <eval_env_conda_env>
```

Local run `ht_push_T_s0_n1_sim_20261201_223231` (GPU 0 for SAM3 + Isaac, seed 0):

| Field | Value |
| --- | --- |
| Mode | `[Model] Mode: task program`; `[CLIENT] EVAL_ENV_TYPE=sim -> sim` |
| Skill | `selected skill='push_T'` from evaluator Detail Description |
| Outcome | `push_T: status completed, success True` |
| Aggregates | Success nums: 1 / Fail 0; `_result.json` `success_rate=1.0`, `score=100.0`, `eval_time=1` |
| Wall clock | ~325 s (Isaac startup + episode ~56 s / 86 steps) |

## Not claimed

- Three-seed official / native full-suite re-eval on this packaging pass
- Live SAM3 `/segment` load beyond the single-task smoke above
