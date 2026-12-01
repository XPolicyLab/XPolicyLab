# Local verification (2026-12-01)

Head: `8dac0c42` (+ this note). Machine checks for packaging/debug; not official multi-seed listing.

## Passed

- `bash -n` launchers; `py_compile` model/deploy/sam3 client+serve

- Third-party scan: policy needs `numpy` / `cv2` / `PIL` / `scipy` — all in `install.sh` (clean venv install OK)

- `scripts/check_sam3_paths.sh` PASS (routes, default `http://127.0.0.1:8810`, SHA-256 pin; weight hash verified)

- `python -m unittest discover -s policy/HarnessTree/tests`: 15 passed, 2 skipped (no RoboDojo source beside this checkout)

- `EVAL_ENV_TYPE=debug` `eval.sh` plain + `DEBUG_OBS_ENCODED=1`: both reached `[MAIN] eval finished`


## Debug log tails

### Plain
```text

[MAIN] start server, policy_server_port=48427
[Model] Mode: debug hold; SAM3: http://127.0.0.1:8810
[32m[1m[CONNECTED][0m Policy server ready on localhost:48427 (PID=2441452)
[MAIN] start client, server=localhost:48427
[34m[CLIENT] Watch for green [CONNECTED]; yellow [RECONNECT] means the client is retrying.[0m
[32m[1m[CONNECTED][0m websocket policy server connected: ws://localhost:48427
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[MAIN] eval finished
[MAIN] kill server 2441452

```


### DEBUG_OBS_ENCODED=1
```text

[MAIN] start server, policy_server_port=42031
[Model] Mode: debug hold; SAM3: http://127.0.0.1:8810
[32m[1m[CONNECTED][0m Policy server ready on localhost:42031 (PID=2442189)
[MAIN] start client, server=localhost:42031
[34m[CLIENT] Watch for green [CONNECTED]; yellow [RECONNECT] means the client is retrying.[0m
[32m[1m[CONNECTED][0m websocket policy server connected: ws://localhost:42031
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[TestEnv] Episode finished
[MAIN] eval finished
[MAIN] kill server 2442189

```


## Not run here

- Live SAM3 GPU serve /segment under official load

- Simulator / three-seed native re-eval

