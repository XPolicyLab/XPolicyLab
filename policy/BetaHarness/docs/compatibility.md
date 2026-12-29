# Clean-Verify Adapter Compatibility and Verification

**Status (2026-12-29):** Local compatibility and verification report for the frozen [policy bundle](../frozen/). See [development_log.md](development_log.md) for local benchmark evaluation summaries and [README.md](../README.md) for deployment commands.

## Verified invariants

All checks below ran in a dedicated Linux x86-64 Python 3.11 policy environment against the unmodified bundled wheel.

| Check | Observed result |
|---|---|
| Policy artifact integrity | Wheel SHA-256 `4f7f68be1ded1b2f901d9780ac7627348a9b8b3a043aa35e43de45879fbd22f7`. Archive `RECORD`, installed files, static X5 mesh, and native preview library (`_preview.so`) verified via `check_bundle.py` and `release_check.py`. Full Linux regression, Debug, and sim smoke checks ran on the preceding `ee4350f1` transport build; `4f7f68be` changes only the Actor per-request HTTP stream timeout in `codex_projection.py` (`120 s` → `300 s`), verified via `check_bundle.py --repack`, `test_responses.py` (9/9), and a 125 s streaming-idle check. |
| XPolicyLab host compatibility | Verified against both PR #281 head (`7dba5fb111c7d186d4de256733de458b0bc2e9c3`) and upstream XPolicyLab (`2cc51628802ad8c96ebdcb8f619de133a06e094c`). |
| Adapter test suite | 26/26 tests passed on each Linux host revision (joint dimensions, RGB/encoded observation handling, command ordering, stationary holds, review link/gateway bounds, same-frame calibration, response metadata, cache continuity, and owned client process-group cleanup). |
| Policy regression suite | 294/294 passed on Linux (292 passed, 2 skipped symlink tests on Windows; native CAD preview library targets Linux). |
| Official demo video inventory | 102/102 MP4 files across 34 triplets hash-verified and decoded via OpenCV/FFmpeg; `preflight.py` verified both goal/phase panel generation and `--allow-missing` fallback. Runtime never triggers downloads. |

## Official XPolicyLab Debug checks

Each launch exercises the full public client (`deploy.py`), WebSocket policy server (`model.py`), pinned Codex CLI, episode worker, and RPC channel against a deterministic loopback Responses responder at the external API boundary:

| XPolicyLab host | Launch mode | Public RGB format | Episodes | Targets | Policy / hold | Reviewed claims |
|---|---|---|---:|---:|---:|---:|
| PR head (`7dba5fb`) | integrated (`eval.sh`) | raw RGB | 10 | 200 | 20 / 180 | 10 |
| PR head (`7dba5fb`) | integrated (`eval.sh`) | marked JPEG (`DEBUG_OBS_ENCODED=1`) | 10 | 200 | 20 / 180 | 10 |
| upstream (`2cc5162`) | integrated (`eval.sh`) | raw RGB | 10 | 200 | 20 / 180 | 10 |
| upstream (`2cc5162`) | integrated (`eval.sh`) | marked JPEG (`DEBUG_OBS_ENCODED=1`) | 10 | 200 | 20 / 180 | 10 |
| upstream (`2cc5162`) | split server + client | marked JPEG (`DEBUG_OBS_ENCODED=1`) | 10 | 200 | 20 / 180 | 10 |

Closing console output from the upstream integrated marked-JPEG run:

```text
[TestEnv] Check Episode End: True
[BetaHarness] {"returned": 20, "unconfirmed": 0}
[TestEnv] Episode finished
[MAIN] eval finished
```

`unconfirmed` tracks any in-flight `take_action` call on the client side, whereas policy-side `standard.json` records whether the final proposed target received a successor observation before host termination.

## Additional synthetic edge-case verification

- **End-to-end tool & review loop:** Under both raw RGB and encoded JPEG formats, the actor inspected an official demo panel and a 16-sample CAD overlay (zero motion), executed the returned plan for 2 targets, received a scripted review rejection, executed 2 rework targets, and exited cleanly on a fresh second review acceptance.
- **Responses history.** A 45-request loopback run preserved the initial views throughout. Of 44 adjacent pairs, 40 extended the entire preceding input byte for byte. Each of the other four replaced only the eight oldest intermediate images. The same run delivered a rejection after a 111-second wait, followed by corrective actions and a second review.
- **Attachment integrity:** Both review rounds delivered live, release-history, and official demo panels plus 2 `view_history` lookups (4 additional PNGs) with matching SHA-256 digests between outgoing frames and review-service inputs.
- **Safeguards & fail-open behavior:** Verified `hard_release` on a 3rd claim after 2 rejections (no 3rd service call), `exception` fail-open on malformed review JSON, `service_error` timeout at ~118 s within the 120 s budget, zero extra actions during `BETAHARNESS_PUBLIC_POLL=1` pending waits, clean no-demo fallback when triplets are absent, and zero retrospective review when the host ends immediately after a motion step.

## Evaluator diagnostic files

Each episode writes structured diagnostics under `BETAHARNESS_RESULT_DIR` (default `./results`):

| File (per episode) | Contents |
|---|---|
| `standard.json` | Proposed targets, observation-confirmed targets, stationary hold steps, and final-step status. |
| `host-ledger.json` | Client/server command confirmation ledger and worker retirement confirmation. |
| `trajectory-previews.jsonl` | Planned previews, nominal clearance metrics, step counts, and rendered image labels. |
| `verification.jsonl` | Demo availability, `inspect_demo` calls, release-history entries, and finish-review outcomes (including fail-open statuses). |
| `upstream.jsonl` | Per-request role, completion and delivery events, returned model and optional `system_fingerprint`, drift warnings and reported usage. |
| `result.json` | Worker exit status, observed step count, tool/token accounting, model metadata, and episode timing. |

Run each concurrent environment with an isolated output directory and temporary working directory. Diagnostic artifacts may contain public episode images or task instructions; handle them in accordance with official evaluation log-release policies.

## Review schema continuity with the local 34-task study

The public wheel adds a Responses transport update to the local 34-task build (`57a6c121`). The policy prompts, control code, review directives, image-selection prompt, JSON schemas, official-video reader and 3D planner remain byte-identical.

- Replaying all 27 recorded review selections from the 26 claimed episodes in the 34-task study passed the adapter's metadata and selection validators, with all 108 historical frame IDs and PNG SHA-256 digests matching recorded requests.
- Re-serializing and re-validating all 25 well-formed recorded judgments reproduced the original SHA-256 digests and validator outcomes (13 acceptances, 9 rejections, 3 unresolved-confidence checks; 2 malformed responses had no judgment body).

## Pre-deployment endpoint checklist

Before starting a full-scale official evaluation, operators should confirm the following on the target hosted Responses endpoint:

1. **Protocol compatibility:** Streaming `/v1/responses` support with `store=false`, PNG image inputs, reasoning items, actor function namespaces, and strict JSON-schema structured outputs for `gpt-6.3-astra` (`reasoning_effort: high`).
2. **Prefix caching & latency:** Verify that consecutive turns preserve prompt prefix caching and stay well inside the per-episode 3,000 s policy worker budget.
3. **Demo media path:** Confirm `bash download_assets.sh --verify-only --decode` succeeds on the policy host (or verify intended no-demo fallback if evaluating tasks without preview videos).
4. **Live smoke run:** Run one `EVAL_ENV_TYPE=sim` smoke check against the configured endpoint and inspect `standard.json`, `verification.jsonl`, and `result.json` before scaling to 24-way concurrency.
