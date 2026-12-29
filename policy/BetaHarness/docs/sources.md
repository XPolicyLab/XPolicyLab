# Sources, Licenses, and Reproducible Inputs

## Bundled runtime inspection

The bundled Linux wheel (`frozen/betaharness-0.2.1rc7+v2.s0.2.basectrl.1.clean.1.verify.2.2-1transport-py3-none-linux_x86_64.whl`) contains all 47 Python source modules, the fixed field guide (`fieldguide/x5.md`), the C source for CAD preview distance/rendering (`preview_kernel.c`), and the simplified static robot mesh (`x5_assets/preview_lod.npz`). Reviewers can verify and export the complete source tree without installing it:

```bash
python check_bundle.py --source /tmp/bh-review-source
python check_bundle.py --repack
```

`check_bundle.py` validates the wheel SHA-256 (`frozen/policy.sha256`), every `.dist-info/RECORD` entry, path safety, and Python syntax before exporting to a fresh directory. `--repack` verifies deterministic ZIP container metadata under a matching Python/zlib build (native `_preview.so` and static mesh remain pinned inputs). All XPolicyLab adapter sources live directly in this directory.

| Inside exported `betaharness/` | Responsibility |
|---|---|
| `fieldguide/x5.md`, `episode_prompt.py`, `v2/prompt.py`, `tool_protocol.py` | Fixed task-general prompts and tool schemas |
| `staged_runtime.py`, `staged_context.py`, `staged_cells.py`, `cell_language.py` | Episode lifecycle, bounded episode memory, restricted Python cells, and tool dispatch |
| `hosts/`, `x5_adapter.py`, `public_*.py` | Reset, action channel, public observations, FK/IK, and `BaseCtrlExec` control |
| `trajectory_preview.py`, `command_sweep.py`, `preview_cad.py`, `preview_kernel.c`, `_preview.so` | `3D Preview v2` planning, nominal swept clearance, CAD mesh rendering, and distance checks |
| `demo_reference.py`, `history_review.py`, `review_link.py`, `finish_critic.py` | Official demo panels, withdrawal-frame ring buffer, bounded `view_history`, and `Verify v2.2` checks |
| `codex_runtime.py`, `codex_projection.py`, `mcp_server.py` | Pinned Codex CLI transport, loopback Responses projection, and local tool server |

## Provenance and licensing

- **Upstream code heritage:** BetaHarness includes modified components descended from PyRUA-Lean and RPent. See [LICENSE](../LICENSE), [NOTICE](../NOTICE), and the license files retained inside the wheel.
- **Public robot specifications and camera fallback constants:**
  - Dual ARX X5 kinematic chain and simplified static robot mesh (`x5_assets/preview_lod.npz`) are derived from the public [RoboDojo X5A URDF and link meshes](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets/Robots/x5) (Apache-2.0 per the [pinned dataset card](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160159f99f9a65d3dc56921b053e14676326/README.md)).
  - Joint limits come from the public [ARX5 SDK `config.h`](https://github.com/real-stanford/arx5-sdk/blob/36eabcb618c2668dfdff228b18b30507fde71784/include/app/config.h#L93-L100); base mount transforms come from public `env_cfg/robot/dual_x5.yml`; gripper geometry (`TIP_OFFSET`, `OPEN_TIP_HALF_SPAN`) is computed from public `link7`/`link8` STL meshes.
  - Fallback camera intrinsics/extrinsics in `robodojo_sight.py` reflect the public RoboDojo ARX X5 camera rig configuration (per [RoboDojo Issue #102 (Q9)](https://github.com/RoboDojo-Benchmark/RoboDojo/issues/102)); valid synchronous per-frame calibration matrices take precedence when available.
  - All robot geometry assets are static distribution files for planning/preview only and never read simulator state.
- **Official demonstration videos:** Pinned by path, size, and SHA-256 in [assets/official_demos.json](../assets/official_demos.json) from the public RoboDojo [preview videos](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/data/RoboDojo). No demonstration videos, state logs, or trajectory files are committed to this repository.
- **External CLI and Python dependencies:** Codex CLI (`0.167.0`) is installed separately from the [upstream Linux release](https://github.com/openai/codex/releases/tag/rust-v0.167.0) with archive and binary SHA-256 verification in [download_codex.py](../download_codex.py) and [release_check.py](../release_check.py). Python wheels are pinned by hash in `frozen/dependencies.sha256` and `requirements.txt` under their respective upstream licenses.
- **Reference specifications:** [XPolicyLab CONTRIBUTING.md](https://github.com/XPolicyLab/XPolicyLab/blob/2cc51628802ad8c96ebdcb8f619de133a06e094c/CONTRIBUTING.md), [RoboDojo Agent Track Rules](https://robodojo-benchmark.com/leaderboard/agent-rule), and the previous PR #281 baseline at [7dba5fb](https://github.com/chengpeip/XPolicyLab/tree/7dba5fb111c7d186d4de256733de458b0bc2e9c3/policy/BetaHarness).
