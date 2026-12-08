# HWM0

**Contributor:** Horizon Robotics | **Paper:** Coming soon | **arXiv:** Coming soon | **Original code:** Inference implementation included here

HWM0 combines a vision-language planner with joint video and action denoising.
This evaluation adapter supports RoboDojo's dual ARX X5 arms in absolute
end-effector (`ee`) control. It uses the task instruction, head and wrist RGB,
measured end-effector state, and up to 20 seconds of head-camera history.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use Linux, Python 3.10, the CUDA 12.8 toolkit (`nvcc`), and a C++ compiler for
the policy environment. For simulation, follow the [RoboDojo SDK setup](https://github.com/RoboDojo-Benchmark/RoboDojo)
in a separate environment. We tested the Verified v1.1 release (`c614365b`)
with asset revision `7289160159f99f9a65d3dc56921b053e14676326`. Place this
XPolicyLab checkout beside the SDK's `env_cfg/` and `scripts/` directories.

From the RoboDojo workspace root, download the public bundle into a **new**
directory, then install the policy in the same virtual environment:

```bash
cd XPolicyLab/policy/HWM0
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install huggingface_hub
bash download_checkpoint.sh HorizonRobotics/HWM-0-RoboDojo \
  ab252e359fdbf0e3aba46398e8d9e263b4d6fcea ./HWM-0-RoboDojo
bash install.sh
```

[download_checkpoint.sh](download_checkpoint.sh) verifies the bundle against
its SHA-256 manifest. [install.sh](install.sh) installs PyTorch and the inference
dependencies and checks the compiled extensions.

## Data Processing

Dataset preparation is not included; this is an eval-only adapter.

## Training

Training is not included; this is an eval-only adapter.

## Evaluation

```text
RoboDojo environment client       ←── WebSocket ──→       HWM0 policy server
Task, cameras, state and history  ─────────────────→      Plan and predict actions
Resample, apply IK, execute       ←─────────────────      48 EEF20 targets at 30 Hz
```

HWM0 uses the fixed ARX X5 head-camera mount from RoboDojo for both state and action conversion; simulator camera extrinsics are not required.

The client samples head-camera history at 1 Hz, relative to each request. The
server's planner uses those frames to generate a subtask; a separate text
encoder conditions the action prediction on it. The client converts the 48
predicted targets to 40 controls at 25 Hz and by default executes the first 32
before replanning.

Run from this directory. The last two arguments accept Conda environment names
or **absolute paths to Python executables** on the respective machines.

```text
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env> <sim_env>
```

From the same policy directory, use the downloaded bundle for both checks.
Set `SIM_ENV` to your installed RoboDojo Conda environment name or its absolute
Python executable path. The simulation example uses GPU 0 for the policy and
GPU 1 for the simulator; adjust these IDs to your hardware.

```bash
BUNDLE="$PWD/HWM-0-RoboDojo"
POLICY_PY="$PWD/.venv/bin/python"
SIM_ENV=sim_env

# Check the interface without starting a simulator or running IK.
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls "$BUNDLE" arx_x5 ee 0 \
  0 0 "$POLICY_PY" "$SIM_ENV"

# Run the same task and seed in the simulator with the default IK guard.
EVAL_ENV_TYPE=sim bash eval.sh RoboDojo stack_bowls "$BUNDLE" arx_x5 ee 0 \
  0 1 "$POLICY_PY" "$SIM_ENV"
```

Add `DEBUG_OBS_ENCODED=1` to the debug command to exercise encoded RGB
observations. After simulation, check the episode details in `_result.json`
under the RoboDojo workspace's `eval_result/RoboDojo/stack_bowls/HWM0/`.
The server runs inference on synthetic observations before it opens the
WebSocket port. First startup can take several minutes while GPU kernels compile;
`eval.sh` waits for the server automatically.

### Deployment options

Set these in [deploy.yml](deploy.yml) before launch.

| Option | Default | Description |
| --- | ---: | --- |
| `num_inference_steps` | 10 | Number of joint denoising steps per prediction; positive integer. |
| `video_flow_shift` | 2.8 | Positive schedule shift for the video branch. |
| `action_flow_shift` | 5.0 | Positive schedule shift for the action branch. |
| `inference_batch_size` | 8 | Maximum environments per inference pass; reduce to lower GPU memory use. |
| `replan_steps` | 32 | Controls executed at 25 Hz per prediction (1–40). The server sends this value to the client at reset. |
| `ik_guard` | `true` | Enable the client's X5 solution filtering, equivalent-angle fallback, gripper compensation and closed-gripper Z bias. |


### Sharing a server across simulator workers

Run one HWM0 server per node. In a 4 × 8 GPU evaluation, GPU 0 on each node
loads the policy; GPUs 1–7 run independent simulator clients against the same
local WebSocket port. Set a distinct RoboDojo `ROBODOJO_RUN_ID` per concurrent
worker. Each client owns its history, action cache and X5 guard state and sends
the observations needed for a replan in one `infer_context` call. The server
collects requests for up to 10 ms and predicts at most `inference_batch_size`
rows at once (8 by default). It returns each client's chunks in request order;
local environment indices may overlap. Legacy observation slots and WebSocket
retry state are isolated by evaluation ID. No distributed model weights or
cross-node GPU collectives are required.

## Model Assets

The [HWM0 RoboDojo release](https://huggingface.co/HorizonRobotics/HWM-0-RoboDojo/tree/ab252e359fdbf0e3aba46398e8d9e263b4d6fcea)
is part of the [HWM collection](https://huggingface.co/collections/HorizonRobotics/hwm).
All seeds use the same bundle. To verify an existing download from the policy
directory, run `(cd HWM-0-RoboDojo && sha256sum --strict -c SHA256SUMS)`.

```text
HWM-0-RoboDojo/
├── config.json         # Architecture, conditioning mode, normalization and history
├── model.safetensors   # Video/action DiT and planner cross-attention
├── planner/            # Planner weights, projections, config and processor
├── text_encoder/       # Independent frozen Qwen weights, config and processor
├── vae/                # Frozen Wan video VAE
└── SHA256SUMS
```

The complete model entrypoint is [hwm/model/hwm0.py](hwm/model/hwm0.py).
The RoboDojo bundle uses `conditioning_mode: planner`. A `task_only` bundle
omits the planner and its cross-attention weights but still uses video history;
the conditioning mode is determined by the weights, not by a deployment switch.
