# Perception Services

KnowinAgent uses two self-contained loopback FastAPI microservices under `services/`, serving unmodified official public checkpoints verified by SHA-256 on every startup.

## Verified Official Checkpoints

| Role | Hugging Face Repo | Revision | File | Expected SHA-256 |
| --- | --- | --- | --- | --- |
| Metric Depth | `Ruicheng/moge-3-vitg` | `6ef26c5a4b4148dab5ccaacdb08b72dc66380475` | `model.pt` | `ce7c15417e9105c2ace7b4272e2cc69e36940921211eb7fa05d4d0bb03f0a00c` |
| Open-Vocab Segmentation | `facebook/sam3` | `3c879f39826c281e95690f02c7821c4de09afae7` | `sam3.pt` | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |

## Setup & Startup

1. Create isolated Python 3.12 service environments and download verified weights:
   ```bash
   cd services
   PYTHON=python3.12 bash install_services.sh --fetch-weights
   ```
2. Launch both services on a chosen CUDA GPU index and run startup verification (SHA-256 identity + synthetic inference probe):
   ```bash
   bash start_services.sh 0
   ```
3. Customize endpoints via environment variables if hosting on custom loopback ports:
   - `KNOWIN_AGENT_DEPTH_URL` (default `http://127.0.0.1:8034`)
   - `KNOWIN_AGENT_SAM3_URL` (default `http://127.0.0.1:8035`)
   - `KNOWIN_AGENT_DEPTH_MODE` (`service` by default; `none` disables monocular depth and runs stereo-only RGB geometry)

All HTTP clients bypass system proxy variables (`ProxyHandler({})`) for loopback perception calls and enforce strict response size, unit, and shape validation.
