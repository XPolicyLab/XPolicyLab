# MoraVLA

MoraVLA is a vision-language-action policy with interleaved visual and proprioceptive history, history-to-current fusion and a flow-matching action expert. It supports `RoboDojo / arx_x5 / joint` with WebSocket transport. The adapter uses the XPolicyLab episode loop and the RoboDojo simulator and scoring scripts.

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results appear on the [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use Linux x86-64, a CUDA GPU, Python 3.12 and a checkout with the following layout. Install RoboDojo's assets and simulator dependencies using the [official installation guide](https://github.com/RoboDojo-Benchmark/RoboDojo). Keep the simulator in a separate Conda environment. The commands below assume it is named `RoboDojo`. The reference simulator revision is `c178b386181aba4caeed02c4b64d7df7d8401a38`. Its pinned XPolicyLab is `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`. Copy this single policy directory into the checkout you evaluate.

```text
RoboDojo/
  Assets/
  env_cfg/
  scripts/robodojo.sh
  src/eval_client/
  XPolicyLab/
    policy/MoraVLA/
```

Start in the RoboDojo root. The reference policy environment uses CPython 3.12.16 on Linux x86-64, pip 25.0.1, PyTorch 2.7.1 with CUDA 12.6 and SDPA. Use a dedicated environment. The simulator has its own dependencies.

```bash
conda create -n MoraVLA python=3.12.16 pip -y
conda activate MoraVLA
python -m pip install --index-url https://pypi.org/simple pip==25.0.1
cd XPolicyLab/policy/MoraVLA
bash install.sh
```

[requirements.txt](requirements.txt) pins all 67 third-party runtime and build packages from the tested environment. The installer sets up PyTorch before `causal-conv1d`, installs XPolicyLab in editable mode, runs `pip check` and verifies the pinned versions and CUDA build. If building causal-conv1d from source, provide nvcc and a compatible C++ compiler. To use an approved binary wheel, set `PIP_FIND_LINKS` to the folder containing the matching CPython 3.12 / torch 2.7.1 / CUDA 12.6 wheel. The GPU driver, system libraries and simulator are outside this Python lock.

For exact package-set verification, run `bash install.sh --strict` in a fresh venv created with CPython 3.12.16 and pip 25.0.1. Extra packages, including unrelated Conda utilities, fail this check. Record the XPolicyLab Git SHA separately. Different source revisions can declare the same distribution version. The install script never fetches weights.

## Model Assets

Download the checkpoint from [EasssySlzzzp/MoraVLA-RoboDojo](https://huggingface.co/EasssySlzzzp/MoraVLA-RoboDojo/tree/f23fc7092aebfbda465b9c59fb4da1dbe274989e). Run the following commands in the policy environment from `XPolicyLab/policy/MoraVLA/` after [installation](#installation). If authentication is required, run `hf auth login` first.

```bash
python download_checkpoint.py \
  --repo-id EasssySlzzzp/MoraVLA-RoboDojo \
  --revision f23fc7092aebfbda465b9c59fb4da1dbe274989e
python download_checkpoint.py --verify checkpoints/MoraVLA
```

A successful check prints `Verified MoraVLA checkpoint`. The downloader verifies the eight files listed in [SHA256SUMS](SHA256SUMS). If `checkpoints/MoraVLA/` already exists, it verifies the local files and leaves them in place. Move the directory aside before installing a different revision.

Allow about 40 GiB of free disk space for the Hub cache and the installed files. To install from a cached snapshot, append `--local-files-only` to the download command.

Use `--ckpt MoraVLA` for all three evaluation seeds. By default this resolves to `checkpoints/MoraVLA/`. The server verifies the files again before loading them. The bundle includes the complete `MoraVLACore` network with its Qwen3.5 backbone, a 251,927-entry tokenizer, image processor configuration and normalization statistics. No separate base model is needed. FP32 weights occupy about 20 GiB of GPU memory. Allow additional memory for activations and Isaac Sim.

## Data Processing

The XPolicyLab server decodes the RGB views. The adapter reads them alongside the instance instruction, joint states and end-effector poses. The checkpoint includes normalization statistics. No data conversion is needed.

## Evaluation

Run the CPU checks from this policy directory, then exercise the policy server with the standard debug client. The client environment must include the XPolicyLab dependencies. Replace `RoboDojo` in the last argument with your client environment name if different.

```bash
(cd ../../.. && python -m unittest XPolicyLab.policy.MoraVLA.test_moravla)
EVAL_ENV_TYPE=debug bash eval.sh RoboDojo stack_bowls MoraVLA arx_x5 joint 0 0 0 MoraVLA RoboDojo
EVAL_ENV_TYPE=debug DEBUG_OBS_ENCODED=1 bash eval.sh RoboDojo stack_bowls MoraVLA arx_x5 joint 2 0 0 MoraVLA RoboDojo
```

Run the short simulator test from the **RoboDojo root** in a separate workspace. The full benchmark refuses to start if the result directory already contains episode results.

```bash
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/MoraVLA \
  --task stack_bowls --ckpt MoraVLA --env-cfg arx_x5 --action-type joint \
  --seed 1 --policy-env MoraVLA --eval-env RoboDojo --eval-num 2
bash scripts/robodojo.sh summarize
```

The benchmark wrapper takes the policy environment, the simulator Conda environment and a comma-separated GPU list. Run the following from a clean **RoboDojo root**. The example assumes eight GPUs. For one GPU, replace the GPU list with `0`.

```bash
bash XPolicyLab/policy/MoraVLA/benchmark.sh MoraVLA RoboDojo 0,1,2,3,4,5,6,7 --dry-run
bash XPolicyLab/policy/MoraVLA/benchmark.sh MoraVLA RoboDojo 0,1,2,3,4,5,6,7
```

The first command previews the task list. The second runs the official benchmark with native episode counts for seeds 0, 1 and 2. Each task process loads the same checkpoint. Official scripts manage retries, scene status, scoring and video storage. The wrapper checks the official summary and video inventory after all three sweeps. With the reference checkout, expect 54 configurations per seed, 126 complete task–seed pairs and 6,300 episodes in total. Retain `eval_result/RoboDojo/_summary.md`, `MoraVLA-summary.log`, the original results, videos and run logs. Short tests leave blank cells. Keep different runs isolated because the native summarizer selects the latest valid timestamp per task, policy, robot and seed.

For split deployment use [XPolicyLab's server and client flow](../../README.md#-deployment-flow). Each independent evaluation needs a new server and its matching seed. Keep credentials in the download environment. Use the release alias for evaluation to avoid exposing filesystem paths in result labels.

## Configuration

- With `eval_batch: false`, each client runs one environment. Separate workers can evaluate different tasks in parallel. Each client sends an observation at every control step.
- The policy uses three 640×480 RGB views, arm joints, gripper openness and end-effector poses. History includes the initial head-camera image, up to 20 seconds of head-camera frames at 1 Hz and measured states grouped into five-frame patches at 25 Hz.
- The fixed X5 head-camera transform follows the [published mount](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/c178b386181aba4caeed02c4b64d7df7d8401a38/env_cfg/camera/camera_config.yml). The simulator supplies end-effector poses in the environment frame. Other mounts and robots are unsupported.
- Each prediction uses 10 flow iterations to generate 50 steps and returns the first 20 joint actions. Gripper values are absolute and clipped to [0, 1].
- With the default single environment, the CPU noise generator starts from the evaluation seed. The batch API uses `evaluation_seed + 3 * env_idx` per slot. A reset clears observations and cached actions while preserving the noise stream. Reproduction requires matching draw order and server lifetime.

## Attribution

This adapter extracts the inference path from the MoraVLA framework. The framework carries the following upstream StarVLA notice, reproduced for the inherited components. See the separate model card for backbone and tokenizer provenance.

<details>
<summary>Upstream software notice</summary>

```text
    MIT License

    Copyright (c) StarVLA Team.

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    Rebases are allowed for forks and feature branches. When rebasing from upstream StarVLA, use descriptive commit messages, e.g., "chore: clone from StarVLA".
    Preserve attribution: keep at least the two latest upstream StarVLA commits as separate.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE
```
</details>
