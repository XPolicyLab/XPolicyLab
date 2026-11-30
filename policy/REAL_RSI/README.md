# REAL_RSI

**Contributor:** PKU DAGroup | **Paper:** PyRUA-REAL | **arXiv:** [2611.06768](https://arxiv.org/abs/2611.06768) | **Original code:** https://github.com/DAGroup-PKU/PyRUA-Lean/tree/REAL

Evaluation-only controllers for 42 RoboDojo base tasks and 12 official `_random`
variants. 

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use this checkout inside an installed RoboDojo workspace with the official
`env_cfg/arx_x5.yml` in its parent directory. The reference environment is Linux,
Python 3.11 and an NVIDIA GPU compatible with CUDA 12.8. A separate simulator
environment is required.

```bash
conda create -n real-rsi python=3.11 -y
conda activate real-rsi
cd XPolicyLab/policy/REAL_RSI
bash install.sh
python download_models.py
```

`constraints.txt` pins the tested transitive dependency resolution, including the
XPolicyLab server dependencies. `install.sh` ends with `pip check`.

The downloader retrieves approximately 4.8 GB of public vision weights using pinned
Hugging Face revisions and verifies their hashes. This includes SAM3 (`facebook/sam3`,
3.45 GB), a gated repository: accept its licence on the model page and run
`hf auth login` before downloading. Set `REAL_RSI_MODEL_DIR` to choose
another model directory; the default is `model_assets/`. `HF_ENDPOINT` supports a
compatible mirror. These weights run locally. Install the simulator separately using
RoboDojo's instructions.

Task dispatch is listed in `routes.json`. The fixed and random laptop routes estimate tabletop and camera geometry from
archived RGB and proprioception. A deterministic opening grasps a clearly visible
headband, then GPT-6 Astra controls the remaining motions in the simulator client. The simulator client and the policy server use the Astra Responses API. Export
`ASTRA_API_KEY` (or `ARK_API_KEY`) in the process that makes the request.
`ASTRA_BASE_URL` selects the API base before `/responses`, and `ASTRA_MODEL`
defaults to `gpt-6-astra`.
Set `L4_INSPECT_TRACE_DIR` to an episode-specific directory to retain the
agent transcript. The historical scores in `_summary.md` predate the online route.

For `pick_from_conveyor_by_image`, the policy server uses the Astra API to name the object on the print. A colour and
border detector finds the paper in the live head RGB. Only the crop goes to
the model. The policy records the frame and crop hashes, detected box and
phrases in `astra_photo.json`. Public RGB and robot state determine the grasp,
tracking and interception. Colour comparison also works without a phrase.

For `match_and_pick_from_conveyor`, the policy server asks Astra once per
episode for a segmentation phrase describing the first object in the live head RGB.
For a multipart object Astra may also give one component noun. Only a measured
footprint wider than the public gripper aperture triggers two-view component fitting.
The controller selects grasp position and orientation from the measured footprint,
height and public gripper aperture.
The server uses the provider API. Each PyRUA episode directory
contains `astra_reference.json` with the input image hash, model, response
status and decision. When the model abstains or the request fails, the policy
uses the current RGB silhouette and visually measured geometry.

For `arrange_largest_number` and its random variant, set the Astra runtime variables on the policy server. Astra reads values and rotations
from current head and wrist RGB after both arms move to survey poses. It
rechecks ambiguous readings across views. The fixed and random variants load
separate RGB plane fits from `number_rgb_planes.json`. The controller measures
a pinch axis on each silhouette. If a digit disappears during placement,
it searches the surrounding RGB for its colour and rotated shape. Unread digits use
the OpenCV Hershey font. The PyRUA episode directory contains
`number_crops.png` and `astra_digits.json` with the response and mask hashes.

For `play_stacking_toy`, the policy server uses the Astra API to ask for the tallest and shortest peg in the live head
RGB. It saves the returned endpoints, status and image digest to
`astra_pegs.json` in the episode directory. The controller aligns them with
the observed base contour and uses wrist RGB for grasp refinement. If the
endpoints are unavailable it fits both orientations of the visible base.
`stacking_geometry.json` contains millimetre-rounded measurements from an
archived camera calibration rollout. The parent workspace includes the input
images, annotations and exporter in `scripts/geometry_audit/`.

## Data Processing

Not applicable. 

## Training

Eval-only. Full frozen inference source is included; there is no REAL_RSI training
pipeline or planned training release. Public pretrained model versions are specified
in `models.lock.json`. There is no `train.sh`.

## Evaluation

### Astra runtime configuration

For an interactive run, enter the following in **Bash** on the host that starts
the policy. Paste the key at the hidden prompt, then launch the evaluation from
that shell. The client appends `/responses` to the base URL.

```bash
export ASTRA_BASE_URL='http://api.hexafuture.cn/openai/v1'
export ASTRA_MODEL='gpt-6-astra'
read -r -s -p 'Astra API key: ' ASTRA_API_KEY
printf '\n'
export ASTRA_API_KEY
```

PyRUA reads these variables on the policy server. The laptop tasks call Astra
on the simulator client. For split-host evaluation, configure the corresponding
remote processes. For a queued run, set the variables inside the remote job
script before it launches the evaluator. For example, if your job supplies the
key in a private file readable only by your account, use the two exports above
and load the key with:

```bash
ASTRA_API_KEY=$(cat "$HOME/.config/real-rsi/astra.key") || exit 1
export ASTRA_API_KEY
```

### Evaluation output

The evaluator creates `eval_result/` in the benchmark workspace and writes
per-run scores to `_result.json`. A fresh run needs the policy programs,
calibration files and model weights. Existing result folders can be archived
outside the policy package. To write PyRUA's per-episode images and diagnostics
outside the source tree, set a writable output path before launching the job:

```bash
export PYRUALEAN_RESULT_DIR="$HOME/robodojo-runs/pyrua"
```

Use `env_cfg_type=arx_x5` and `ckpt_name=.` for every task. The `action_type=joint` for every task.

The standard interface is:

```bash
bash eval.sh <bench_name> <task_name> <ckpt_name> <env_cfg_type> <action_type> <seed> \
  <policy_gpu_id> <env_gpu_id> <policy_env_or_python> <eval_env_conda_env>

# Example after installing the named environments above
bash eval.sh RoboDojo stack_blocks . arx_x5 joint 0 0 0 real-rsi RoboDojo
```

### Official evaluation on pro6000

The installed official RoboDojo checkout is revision `f57e163`. From the Mac
submission host, run the following in Bash. Pick a fresh ID for a new run and
reuse that ID when retrying the same submission.

```bash
task=organize_table
seed=0
run_id="official-${task}-s${seed}-$(date +%Y%m%d-%H%M%S)"
policy=/root/workspace/RoboDojo/XPolicyLab/policy/REAL_RSI
/Users/quincy/.local/bin/dojo-pro --task "$task" --cwd "$policy" --id "$run_id" -- \
  unshare --mount --propagation private bash ./eval_pro6000.sh "$task" "$seed" "$run_id"
```

The queued script uses the installed policy interpreter and simulator environment,
mounts the current policy into the official checkout for this job, and calls
`eval.sh` at the native episode count when `EVAL_NUM` is unset. For authenticated
Astra calls, provision `$HOME/.config/real-rsi/astra.key` on pro6000 for the
remote job account (mode `0600`). The file contains just the key. The launcher
reads it at runtime and uses the base URL and model shown above. During
`organize_table`, Astra is called when the local detector cannot locate the display pad.

The `action_type` argument is also part of the result directory name
(`<seed>_ckpt_name=.,action_type=<action_type>`).

Use the required benchmark seed in the sixth argument. Set `EVAL_ENV_TYPE=sim` or
leave it unset for simulation; unset `EVAL_NUM` to retain native episode counts.
The ninth argument accepts a conda environment name, a virtualenv directory, or
an executable Python path. Only sequential evaluation is supported
(`eval_batch: false`).

## Configuration

- `camera_calib`: `camera_calib.json` contains camera intrinsics, the fixed head
  transform and wrist mounts. Wrist transforms use observed end-effector poses.
  Calibration supports the official `arx_x5` camera configuration.
- `policy_python`: optional controller interpreter; falls back to
  `REAL_RSI_POLICY_PYTHON`, then the server interpreter.
- `reset_timeout_s: 240`, `act_timeout_s: 120`: controller request deadlines.
- `hold_chunk: 50`: hold actions after normal policy termination.
- `strict_errors: true`: surface controller failures to the evaluator. Setting it
  false enables the original hold-on-error behavior for diagnosis.
