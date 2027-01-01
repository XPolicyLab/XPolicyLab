# SAM3 path alignment

HarnessTree does not load SAM3 in-process. The policy server talks HTTP PNG RPC to a separate `scripts/serve_sam3.py` process.

## Canonical layout

| Role | Path / value |
| --- | --- |
| Policy dir | `…/XPolicyLab/policy/HarnessTree` |
| Weight file | `${POLICY_DIR}/checkpoints/sam3/sam3.pt` |
| Download | `bash ${POLICY_DIR}/download_checkpoint.sh [python]` |
| Serve entry | `${POLICY_DIR}/scripts/serve_sam3.py` |
| Default URL | `http://127.0.0.1:8810` |
| Client override | `HARNESS_SAM3_URL` (wins over `deploy.yml` `sam3_url`) |
| Routes | `POST /segment`, `POST /segment_point` |
| Weight SHA-256 | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |
| Package pin | `RLinf/sam3` @ `c1f6b1e83967c912f675d8975d437ccdc41e17d8` (or equivalent) |

## Resolution order (`model.py`)

1. `HARNESS_SAM3_URL`
2. `deploy.yml` `sam3_url` (default `http://127.0.0.1:8810`)
3. hard fallback `http://127.0.0.1:8810`

## Local check

```bash
cd /path/to/XPolicyLab/policy/HarnessTree
bash scripts/check_sam3_paths.sh
# optional: verify an existing weight file
CHECK_SAM3_CKPT=/path/to/sam3.pt bash scripts/check_sam3_paths.sh
```
