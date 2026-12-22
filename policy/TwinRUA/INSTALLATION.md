# TwinRUA installation notes

## Policy and simulator environments

The [policy installation](README.md#installation) installs XPolicyLab, the embedded
[`twin-rua 0.2.0`](runtime/), the Codex SDK, transforms3d and python-fcl on the policy host.
The planner defaults to the server interpreter. Set `TWIN_RUA_PLANNER_PYTHON` or `planner_python`
to select another local interpreter with the planner dependencies.

Simulation requires GPU cuRobo v2 on the policy host. With CUDA PyTorch installed and the
RoboDojo submodule at `../third_party/curobo`, `install.sh` installs the missing solver with
the matching CUDA extra and `--no-build-isolation`. Alternatively, point
`TWIN_RUA_CUROBO_PYTHON` at a local Python with CUDA PyTorch, cuRobo v2, NumPy, SciPy,
PyYAML and transforms3d. The worker inherits the policy GPU selection. The evaluator runs
in RoboDojo’s own environment and needs no access to the planner interpreter.

Setting `TWIN_RUA_CUROBO_PYTHON` or `curobo_python` selects the worker directly. Otherwise,
if in-process IK fails, the server tries the benchmark virtual environment and local Conda
environments, prioritizing `RoboDojo` and `robodojo`.

The Twin renderer needs `gcc` or another C99 compiler available as `cc` to compile `raster.c`
on first use. Alternatively, install a prebuilt `raster.so` as `lib/twin-raster.so` under the
planner Python prefix.

An explicit `TWIN_RUA_X5_ASSETS_DIR` selects the only X5 directory to check. Otherwise, the
server looks in `Assets/Robots/x5` under `ROBODOJO_ROOT` (defaulting to the parent of XPolicyLab),
then in `policy/TwinRUA/calibration` staged by `tools/download_assets.py --stage-x5-from`.
Check `X5A.urdf`, `robot_config.yml`, `curobo.yml` and all 11 meshes from the XPolicyLab root.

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

Leave the service running. In the policy server shell, set `TWIN_RUA_SAM_URL=http://127.0.0.1:18762`
or supply `sam3_url` in [deploy.yml](deploy.yml). The environment variable takes precedence.
With `perception_mode: twin`, a reachable SAM3 service is required. Before starting the planner,
the server checks the URL with a three-second timeout. Any HTTP response, including 404 or 405
on GET, confirms reachability. A missing URL or connection failure aborts the episode.

## API access

The policy server checks `TWIN_RUA_API_KEY`, `DEEPSEEK_API_KEY`, then the file named by
`TWIN_RUA_API_KEY_FILE`. Keep that file outside the repository. The server sends the key
through a pipe to the supervised planner and removes key, token and secret variables from the planner environment.

To use a shared DeepSeek Files broker, set `TWIN_RUA_DEEPSEEK_FILES_BROKER_URL`, configure
`files_broker_url`, or set `TWIN_RUA_BROKER_PORT` for localhost, in that order of precedence.
The launcher assigns a separate state directory per episode. With all three unset, the runtime
uploads directly to the provider's `/files` endpoint.
