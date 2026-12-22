# TwinRUA installation notes

## Policy and simulator environments

Run the [policy installation](README.md#installation) in the policy environment. It installs
XPolicyLab, the embedded [`twin-rua 0.2.0`](runtime/), the Codex SDK and `python-fcl`. On the evaluator host,
`eval.sh` exports the policy interpreter as `TWIN_RUA_PLANNER_PYTHON`. For a separately
launched client, set that variable to the absolute Python executable or configure `planner_python`.
The evaluator interpreter is the last choice when it can import `openai_codex`.

Use RoboDojo's Isaac Lab environment with native cuRobo v2 and the X5 robot assets. The evaluator
needs the runtime's native Python dependencies, including SciPy, Pillow, Pydantic 2, FastAPI,
Uvicorn, trimesh and python-fcl. If FCL is missing, TwinRUA can append the planner's package
directory when both interpreters share a Python minor version. For different versions, install
`python-fcl>=0.7,<0.8` in the evaluator environment.

Run the asset check from the XPolicyLab root. The script uses `--verify-x5` to check the URDF,
cuRobo configuration and 11 meshes. The native adapter uses the URDF paths registered by
RoboDojo's robot manager.

```bash
bash policy/TwinRUA/download_checkpoint.sh
```

## Landlock

In the policy environment, check the Linux Landlock ABI before launching the agent.

```bash
python -c 'from twin_rua.agents.codex.landlock_exec import abi_version; print(abi_version())'
```

ABI 4 or later supports filesystem and TCP restrictions for both the Operator and Maintainer.
ABI 1–3 restrict files only. On ABI 0 the embedded launcher warns and continues without confinement.
Leave `TWIN_RUA_LANDLOCK_OPTIONAL` unset. Keep the episode output outside executable Python prefixes.

## Local SAM3

Official evaluation uses local SAM3. Request access to [facebook/sam3](https://huggingface.co/facebook/sam3)
and authenticate with Hugging Face. In a separate service shell, run the following from XPolicyLab
for a CUDA 12.8 installation.

```bash
conda create -n twinrua-sam3 python=3.12 -y
conda activate twinrua-sam3
python -m pip install -e policy/TwinRUA/runtime
python -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.7.0 torchvision==0.22.0
python -m pip install sam3==0.1.4 einops decord opencv-python psutil
python policy/TwinRUA/tools/download_assets.py --sam3
python -m twin_rua.services.perception.server \
  --checkpoint policy/TwinRUA/checkpoints/sam3/sam3.pt \
  --cuda-device 0 --host 127.0.0.1 --port 18762 \
  --max-batch-size 32 --batch-wait-ms 5
```

Leave the service running. In the evaluator shell, set `TWIN_RUA_SAM_URL=http://127.0.0.1:18762`
or supply `sam3_url` in [deploy.yml](deploy.yml). The environment variable takes precedence.
Performance without SAM3 is unverified.

## API access

The evaluator checks `TWIN_RUA_API_KEY`, `DEEPSEEK_API_KEY`, then the file named by
`TWIN_RUA_API_KEY_FILE`. Keep that file outside the repository. The evaluator sends the key
through a pipe to the supervised planner and removes key, token and secret variables from its environment.

To use a shared DeepSeek Files broker, set `TWIN_RUA_DEEPSEEK_FILES_BROKER_URL`, configure
`files_broker_url`, or set `TWIN_RUA_BROKER_PORT` for localhost, in that order of precedence.
The launcher assigns a separate state directory per episode. With all three unset, the runtime
uploads directly to the provider's `/files` endpoint.
