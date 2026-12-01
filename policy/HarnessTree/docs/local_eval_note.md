# Local evaluation note

This folder holds the local self-test artifact for the HarnessTree XPolicyLab PR, as requested by the [RoboDojo evaluation protocol](https://robodojo-benchmark.com/leaderboard/protocol) (“Complete local evaluation results, generated using `bash robodojo.sh summarize`”).

| Field | Value |
| --- | --- |
| Run id | `compliant_desens_s0_native_12w_20261125_2324` |
| Seeds completed | seed 0 only (42/126 cells) |
| Eval budget | `--eval-num native` |
| Summarize file | [local_seed0_summarize.md](local_seed0_summarize.md) |
| Headline | Avg SR **68.92**, Avg Score **75.42** |
| Caveat | `store_laptop_and_headphones` forced SR=0 after hang; one-seed local evidence only |
| Packaging / debug | [local_verify.md](local_verify.md) — install, SAM3 paths, unit tests, debug closed loop |
| Sim smoke | same note: `push_T` seed0 `EVAL_NUM=1` on one GPU → `success_rate=1.0` / score `100` |

Official leaderboard publication still requires the protocol’s three-seed official evaluation, hidden-layout check, and open-source artifact release within three days of listing.