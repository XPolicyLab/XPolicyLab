# Clean-Verify Adapter Compatibility and Verification

**Status (2026-12-31):** Local compatibility and verification report for the frozen `3receipt` [policy bundle](../frozen/). See [development_log.md](development_log.md) for control-layer provenance and independent MuJoCo verification, and [README.md](../README.md) for deployment commands.

## Verified invariants (`3receipt / a473cd3d`)

All checks below ran directly in a dedicated Linux x86-64 Python 3.11 policy environment against the unmodified bundled wheel (`3receipt`):

| Check | Observed result |
|---|---|
| Policy artifact integrity | Wheel SHA-256 `a473cd3d331c08682b19bf88725ff73f40ab170e63384a06db97cdba96ee1bc5` (`betaharness-0.2.1rc7+v2.s0.2.basectrl.1.clean.1.verify.2.2-3receipt-py3-none-linux_x86_64.whl`). All 59 `.dist-info/RECORD` entries, deterministic wheel repack (`check_bundle.py --repack`), static X5 mesh (`preview_lod.npz`), and native preview library (`_preview.so`) verified via `check_bundle.py` and `release_check.py`. |
| XPolicyLab host compatibility | Verified against both PR #281 branch (`26dabd8`) and upstream XPolicyLab (`2cc51628802ad8c96ebdcb8f619de133a06e094c`). |
| Adapter test suite | **26/26 tests (20 subtests) passed** on each Linux host revision (joint dimensions, RGB/encoded observation handling, command ordering, stationary holds, review link/gateway bounds, same-frame calibration, response metadata, cache continuity, and owned client process-group cleanup). |
| Policy regression & boundary suite | **395/395 tests passed on Linux** (362 core policy tests + 33 targeted lifecycle, explicit retirement-reason logging, `"preview"` image-tagging, and receipt-boundary tests). |
| Standalone MuJoCo control parity | All 888 bench outputs (`54/54` explicit-hold reciprocating, `72/72` cruise, `48/48` light-load, `6/6` home) match byte-for-byte with zero motion-trajectory changes. |
| Official demo video inventory | 102/102 MP4 files across 34 triplets verified against the pinned RoboDojo dataset revision and decoded via OpenCV/FFmpeg; `preflight.py` verified both goal/phase panel generation and `--allow-missing` fallback. Runtime never triggers downloads. |

## Official XPolicyLab Debug checks

Executed on the immediately preceding motion/transport build (`2control`, sharing 48 of 52 byte-identical wheel runtime members and identical motion, transport, preview-renderer, demo-reader, and review logic; `3receipt` updates only `model.py` retirement accounting, `"preview"` attachment tagging, the zero-step `home` lift-unavailable error hint, and the `x5_constants.py` SDK comment line range, verified by the 395 policy + 26 adapter tests above). Each launch exercises the full public client (`deploy.py`), WebSocket policy server (`model.py`), pinned Codex CLI (`0.167.0`), episode worker, and RPC channel against a deterministic loopback Responses responder:

| XPolicyLab host | Launch mode | Public RGB format | Episodes | Native targets | Result |
|---|---|---|---:|---:|---|
| PR branch (`26dabd8`) | integrated (`eval.sh`) | raw RGB | 10 | 200 | 10/10 passed |
| PR branch (`26dabd8`) | integrated (`eval.sh`) | marked JPEG (`DEBUG_OBS_ENCODED=1`) | 10 | 200 | 10/10 passed |
| upstream (`2cc5162`) | split server + client | marked JPEG (`DEBUG_OBS_ENCODED=1`) | 10 | 200 | 10/10 passed |

Closing console output from the official Debug check:

```text
[TestEnv] Check Episode End: True
[BetaHarness] {"returned": 20, "unconfirmed": 0}
[TestEnv] Episode finished
[MAIN] eval finished
```

`unconfirmed` tracks any in-flight `take_action` call on the client side, whereas policy-side `standard.json` records proposed vs. observation-confirmed targets, `adapter_failed`, and `retirement_reason`.

## Post-freeze `EVAL_ENV_TYPE=sim` protocol entry checks

On the same frozen motion/transport baseline (`2control`), two single-trial live XPolicyLab `EVAL_ENV_TYPE=sim` entry checks were executed (`pour_liquid_into_cup` and `hang_mugs_random`, `gpt-6.3-astra`, `reasoning_effort: high`, default tier) solely to verify end-to-end protocol compatibility, command delivery, preview rendering, and official demo loading:

| Entry | Delivered actions | Client `unconfirmed` | Official demo loaded | Process exit |
|---|---:|---:|---|---:|
| `pour_liquid_into_cup` | 158 | 0 | Yes (2 `inspect_demo` calls) | 0 |
| `hang_mugs_random` | 332 | 0 | Yes (2 `inspect_demo` calls) | 0 |

No code, prompt, parameter, or selection changes were made from these protocol checks.

## Additional synthetic edge-case verification

Executed across the six loopback integration scenarios on the frozen motion/transport baseline (and extended with 33 targeted `3receipt` boundary tests covering `adapter_failed` / `reset` / `execution_unknown` retirement classification, `"preview"` vs. live camera observation isolation, and zero-step `home` lift refusal guidance):

- **End-to-end tool, preview & review loop:** Exercised official demo inspection, a 17-sample CAD trajectory overlay (zero motion), confirmed plan execution, a delayed review rejection after a `111 s` review wait (with zero extra actions during `BETAHARNESS_PUBLIC_POLL=1` pending waits), corrective rework actions, and clean exit on a fresh second review acceptance.
- **Safeguards & fail-open behavior:** Verified matching SHA-256 digests between outgoing PNG frames and review-service inputs, `hard_release` on a 3rd claim after 2 rejections (zero 3rd review call), fail-open on malformed review JSON, clean no-demo fallback when triplets are absent, and zero retrospective review when the host terminates immediately after a motion step.
- **Transport timeouts & caching:** `codex_projection.py` configures a `300 s` actor HTTP stream idle timeout, append-only prefix history with batched intermediate-image eviction, and `BETAHARNESS_PROMPT_CACHE_KEY=auto` graceful fallback; `finish_critic.py` and `review_gateway.py` enforce the `120 s` outer review deadline (`118 s` relay cap).

## Evaluator diagnostic files

Each episode writes structured diagnostics under `BETAHARNESS_RESULT_DIR` (default `./results`):

| File (per episode) | Contents |
|---|---|
| `standard.json` | Proposed targets, observation-confirmed targets, stationary hold steps, `last_unobserved`, `adapter_failed`, and `retirement_reason`. |
| `host-ledger.json` | Client/server command confirmation ledger and worker retirement confirmation. |
| `trajectory-previews.jsonl` | Planned previews, nominal clearance metrics, step counts, and rendered image labels. |
| `verification.jsonl` | Demo availability, `inspect_demo` calls, release-history entries, and finish-review outcomes. |
| `upstream.jsonl` | Per-request timestamps, role, delivery events, provider-returned `model` and optional `system_fingerprint`, drift warnings, and reported usage. |
| `result.json` | Worker exit status, observed step count, tool/token accounting, configured `model` and `reasoning_effort`, and episode timing. |

Run each concurrent environment with an isolated output directory and temporary working directory. Diagnostic artifacts may contain public episode images or task instructions; handle them in accordance with official evaluation log-release policies.

## Pre-deployment endpoint checklist

Before starting a full-scale official evaluation, operators should confirm the following on the target hosted Responses endpoint:

1. **Protocol compatibility:** Streaming `/v1/responses` support with `store=false`, PNG image inputs, reasoning items, actor function namespaces, and strict JSON-schema structured outputs for `gpt-6.3-astra` (`reasoning_effort: high`).
2. **Prefix caching & latency:** Verify that consecutive turns preserve prompt prefix caching and stay well inside the per-episode 3,000 s policy worker budget.
3. **Demo media path:** Confirm `bash download_assets.sh --verify-only --decode` succeeds on a read-only official media directory on the policy host (or verify intended no-demo fallback if evaluating tasks without preview videos).
4. **Live smoke run:** Run one `EVAL_ENV_TYPE=sim` smoke check against the configured endpoint and inspect `standard.json`, `verification.jsonl`, and `result.json` before scaling to 24-way concurrency.
