# E5prit_RUA — Attribution Notice

`E5prit_RUA` is released under the Apache License, Version 2.0 (see [`../LICENSE`](../LICENSE)).

## Applicable Third-Party Notices

**KnowinAgent-Uni-Lite** (Apache License 2.0, XPolicyLab PR #222; full text in [`../LICENSE`](../LICENSE))
- Parts of the episode runtime, kinematics/perception pipelines, MCP/sandbox bridge, prompt/guide structure, and policy/service wrappers under `e5prit_rua/core/` and `policy/E5prit_RUA/` adapt, consolidate, and extend infrastructure from `KnowinAgent-Uni-Lite`.


**XPolicyLab** (Apache License 2.0; https://github.com/XPolicyLab/XPolicyLab; full text in [`../LICENSE`](../LICENSE))
- `policy/E5prit_RUA/` targets the official `XPolicyLab` single-environment (`eval_batch: false`) WebSocket policy server/client contract, 10-argument `eval.sh` interface, and `{"wait": True}` keepalive polling convention.

**RoboDojo** (MIT License, Copyright (c) 2026 RoboDojo Contributors; https://github.com/RoboDojo-Benchmark/RoboDojo; full text in `third_party/LICENSE.RoboDojo.MIT`)
- `e5prit_rua/core/ops/assets/wrist_finger_silhouettes.npz` is generated offline by `scripts/generate_wrist_silhouettes.py` directly from RoboDojo's public ARX-X5 specifications (`Assets/Robots/x5/X5A.urdf`, `Assets/Robots/x5/robot_config.yml`, `Assets/Robots/x5/meshes/link7.STL`, `Assets/Robots/x5/meshes/link8.STL`, and `env_cfg/camera/template.py`).
- `e5prit_rua/core/robot/arx_rig.json` records camera constants derived from RoboDojo's public ARX-X5 configuration.

**HERON-WorldRUA** (Apache License 2.0; XPolicyLab PR #273; full text in [`../LICENSE`](../LICENSE))
- `policy/E5prit_RUA/setup_eval_env_client.sh` follows the compact client launch pattern used in `XPolicyLab` / `HERON-WorldRUA` adapters.


**External Model Checkpoints** (not bundled in this repository)
- `Ruicheng/moge-3-vitg`, `facebook/sam3.1` / `facebook/sam3`, and the 4D-WAM bundle (`E5prit/e5prit_4dwam`, revision `69e3a35a56260fe00714560c682dbf71c4a164e8`, overridable via `WAM4D_HF_REPO`) are downloaded separately via `policy/E5prit_RUA/download_checkpoint.sh` and used under their respective upstream licenses and access terms.
