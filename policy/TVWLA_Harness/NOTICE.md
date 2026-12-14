# Notice and Open-Source Attribution (`TVWLA_Harness` v9.0)

`TVWLA_Harness` v9.0 (`Agent + WAM`) is distributed under the Apache License, Version 2.0 (`LICENSE`).

It integrates the **TVWLA-Harness Dual-Loop Agentic Architecture**:
- **Slow-Loop Multimodal Inner Agent (`qwen3.8-max-0902`)**: Structured episode-local `EpisodeMemory`, Section 2 test-time official demonstration grounding, closed-loop `VerifyEffect` physical progress verification, `RSI` stall/failure recovery (`wam_memory` vs `wam_flash` multi-modal seed-branch switching), and clean `return_home` completion guard.
- **Fast-Loop Zero-Pixel Tactile & Geometric Safety Kernel**: Frozen `463,634`-parameter `Mini-TWM + Residual PPO` contact/slip predictor (trained solely on independent Dual ARX X5A MuJoCo domain randomization), canonical 16D `ContactObserver`, tactile- & CBF-guided Best-of-`K` flow-chunk scoring, and calibrated multi-view stereo geometric skills.

## Third-Party Open-Source Components & Pretrained Weights

1. **`wan_wam_runtime/src/wan/`** — Derived from **Wan2.2** (Copyright 2024–2025 The Alibaba Wan Team Authors), licensed under the **Apache License, Version 2.0**.
2. **`wan_wam_runtime/src/world_action_model/` & Pretrained 5B DynamicMoT WAM Backbone (`open-gigaai/GigaBrain-0.8-WAM-RoboDojo-Sim`)** — Derived from **GigaBrain-0.8-WAM / GigaWorld-Policy** (Copyright GigaAI), licensed under the **Apache License, Version 2.0** (`wan_wam_runtime/LICENSE`).
3. **ARX X5A Robot URDF & Collision Spheres (`wan_wam_runtime/configs/robots/x5/`, `assets/robots/arx_x5_bimanual.urdf`)** — Derived from official **RoboDojo** assets, licensed under the **MIT License**.
