# MevoY-WAM

**Contributor:** MevoY-WAM release team | **Technical report:** [A 5000h Pilot Study of Robot Pretraining: From Multisource Data to WAM Transfer](https://github.com/midea-ai/MevoY-WAM/blob/202fd7db6718adad6b9248a7ef8f8091b7f47038/MevoY-WAM-Technical-Report-v1.pdf) | **Release code:** [MevoY-WAM](https://github.com/midea-ai/MevoY-WAM/tree/d90ec7d82697ab4123a01caa166db12bd8d30a36) | **Pretrained weights:** [Mutual-0 and Mux-0](https://huggingface.co/Midea-AIRC/MevoY-WAM/tree/628789da0c74d999a1f261f83f324f8e7ea88100/pretrained)

These XPolicyLab evaluation adapters wrap the published Mutual and Mux inference package; the accompanying public release also includes RoboTwin supervised post-training and the matching pretrained initializers. Each adapter selects a particular benchmark contract and uses the published checkpoint ID. The table uses `<Variant>` for `Mutual` or `Mux`.

| Track | Adapter directory / `policy_name` | `bench_name` | `env_cfg_type` | `action_type` | `eval_batch` |
| --- | --- | --- | --- | --- | --- |
| RoboTwin 2.0 | `MevoY-WAM-<Variant>-0-RoboTwin` | `RoboTwin` | `aloha_agilex` (Aloha-AgileX) | `ee` | `false` |
| RoboDojo simulation | `MevoY-WAM-<Variant>-0` | `RoboDojo` | `arx_x5` (ARX X5) | `ee` | `true` |
| RoboDojo Real | `MevoY-WAM-<Variant>-0-Real` | `RoboDojo_real` | `arx_x5`, `piper`, `piper_x` (ARX X5, Piper, Piper X) | `ee` | `false` |

Shared conventions — argument meanings, checkpoint naming, split-machine deployment, `EVAL_ENV_TYPE` — are documented in the [XPolicyLab README](../../README.md). Official results: [RoboDojo LeaderBoard](https://robodojo-benchmark.com/LeaderBoard).

## Installation

Use the benchmark's own simulator or evaluator environment. In the benchmark workspace, place this XPolicyLab checkout at `<benchmark-root>/XPolicyLab`. Each supported robot uses the benchmark's existing `env_cfg` registration. RoboDojo Real requires the evaluator's workspace with `src/task_env/real_env_client.py` and its station configuration.

The published evaluator baselines identify the original recipes. This contribution targets current XPolicyLab. See the local test coverage under [Validation](#validation).

| Track | Published benchmark workspace | Published XPolicyLab |
| --- | --- | --- |
| RoboTwin 2.0 | RoboTwin `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` | `fa431ecd893ee706883e64fe5fe1464ec8cd928d` |
| RoboDojo simulation | RoboDojo `82e1ba3f323dccc851c730f960697050b2591a25` | `432f82b1758c5b1202e42a3dfe014546dbc50871` |
| RoboDojo Real | Evaluator-provided Real workspace | See the pinned MevoY-WAM Real integration guide |

Use the release's native pip recipe in a dedicated policy environment with Python 3.11 or newer (Python 3.12 or newer for the pinned RoboTwin policy dependencies), CUDA-enabled PyTorch and a BF16-capable GPU. `MEVOY_WAM_ROOT` is a clean checkout of the public release at the revision below. `XPL_ROOT` is the absolute path to the XPolicyLab checkout under the target benchmark.

```bash
# Run inside the dedicated policy environment.
(
  set -eu
  test "$(git -C "$MEVOY_WAM_ROOT" rev-parse HEAD)" = d90ec7d82697ab4123a01caa166db12bd8d30a36
  bash "$MEVOY_WAM_ROOT/scripts/prepare-openwam.sh" --install-inference

  # RoboTwin: keep the release's recorded CUDA 13.0 model environment constraints.
  python -m pip install -c "$MEVOY_WAM_ROOT/integrations/robotwin/requirements-robotwin.txt" \
    "$MEVOY_WAM_ROOT" "$XPL_ROOT"
)
```

For either RoboDojo track, the last command is `python -m pip install "$MEVOY_WAM_ROOT" "$XPL_ROOT"` with the same MevoY-WAM and OpenWAM pins (the preparation script applies the release’s dependency metadata security patch). The policy server accepts a Conda environment name or an environment prefix containing `bin/python`. The benchmark client uses its own Conda environment.

The launchers and XPolicyLab deployment loop follow this repository's Apache 2.0 license. The separately installed MevoY-WAM inference code and model weights use the **Midea Model License Agreement (Non-Commercial Use Version)**. See `LICENSE` and `LICENSE.zh-CN` in the pinned MevoY-WAM checkout. The release installer preserves the WAN and DINO asset notices alongside the installed files.

## Data Processing

For RoboTwin post-training, the public [data preparation instructions and code](https://github.com/midea-ai/MevoY-WAM/tree/d90ec7d82697ab4123a01caa166db12bd8d30a36/posttrain/robotwin#setup-and-data) use the 50 official Clean demonstrations per task (2,500 episodes across 50 tasks). No additional datasets or Randomized training episodes are used. These evaluation adapters consume live benchmark observations.

## Training

The public [RoboTwin supervised post-training code](https://github.com/midea-ai/MevoY-WAM/tree/d90ec7d82697ab4123a01caa166db12bd8d30a36/posttrain/robotwin) includes data preparation, model-specific training configs, initialization, training and weight export for both models. Use the matching [pretrained initializer](https://huggingface.co/Midea-AIRC/MevoY-WAM/tree/628789da0c74d999a1f261f83f324f8e7ea88100/pretrained) (not the benchmark fine-tuned checkpoint) and follow the [training instructions](https://github.com/midea-ai/MevoY-WAM/tree/d90ec7d82697ab4123a01caa166db12bd8d30a36/posttrain/robotwin#train). This is the RoboTwin training recipe; RoboDojo adapters here remain evaluation integrations. The MevoY-WAM code and weights retain their non-commercial license.

## Evaluation

Use `model=MevoY-WAM-Mutual-0` or `model=MevoY-WAM-Mux-0` with any of these examples. The third argument stays the published checkpoint ID on all three tracks. An existing RoboTwin command uses the same arguments, with `-RoboTwin` added to the adapter directory and to `policy_name` when launching the evaluator directly. Existing RoboDojo simulation and Real adapter names stay the same.

```bash
model=MevoY-WAM-Mutual-0

# RoboTwin 2.0 simulation, one clean episode with an unseen instruction.
EVAL_ENV_TYPE=sim ROBOTWIN_SPLIT=demo_clean ROBOTWIN_EPISODES=1 \
  bash "$ROBOTWIN_ROOT/XPolicyLab/policy/${model}-RoboTwin/eval.sh" \
  RoboTwin beat_block_hammer "$model" aloha_agilex ee 42 0 0 mevoy-policy robotwin-sim

# RoboDojo simulation.
EVAL_ENV_TYPE=sim bash "$ROBODOJO_ROOT/XPolicyLab/policy/${model}/eval.sh" \
  RoboDojo stack_bowls "$model" arx_x5 ee 0 0 0 mevoy-policy robodojo-sim
```

`ROBOTWIN_SPLIT=demo_randomized` selects the randomized split. The default is `demo_clean`. The launcher forwards a positive `ROBOTWIN_EPISODES` as `test_num`. Leaving it unset uses the evaluator default. For split-machine evaluation, include `task_config=demo_clean,instruction_type=unseen` (and optionally `test_num=1`) in the client's `additional_info` along with the standard checkpoint and action fields.

For an evaluator-operated RoboDojo Real station, set `BASE_CFG` to its supplied station YAML and use the Real entry point. `ROBODOJO_REAL_ROOT` is the evaluator's Real workspace. The example uses the ARX X5 `cover_blocks` task. Choose the station's documented task and embodiment for Piper or Piper X. The Real `device` setting defaults to `cuda`.

```bash
export BASE_CFG=/absolute/path/to/evaluator-station.yml
EVAL_ENV_TYPE=real bash "$ROBODOJO_REAL_ROOT/XPolicyLab/policy/${model}-Real/eval.sh" \
  RoboDojo_real cover_blocks "$model" arx_x5 ee 0 0 0 mevoy-policy robodojo-real
```

Both simulators and the Real adapter also accept explicit `EVAL_ENV_TYPE=debug`. This runs the XPolicyLab debug client without the simulator or station and still requires the policy environment, benchmark metadata and installed model assets. `DEBUG_OBS_ENCODED=1` also exercises server-side image decoding. In a Real debug command, keep `bench_name=RoboDojo_real` to select the Real checkpoint and set `EVAL_ENV_TYPE=debug` to select the offline client.

### Observation and action contracts

- **RoboTwin 2.0** uses the three RGB views, the head-camera world-to-camera matrix and native arm drive targets. Both variants plan 32 steps and execute the first 20 native end-effector actions. The release uses 10 denoising steps and model seed 42.
- **RoboDojo simulation** uses three RGB views and ARX X5 absolute end-effector state. It converts between the simulator environment frame and the arm bases using the released calibration. Both variants return 32 actions per active environment. Mutual uses 10 denoising steps and Mux uses 2, with model seed 42.
- **RoboDojo Real** uses three RGB views and per-arm base-frame poses and gripper openings. Both variants use robot-specific normalization and return 32 absolute per-arm base-frame actions. The Real loop refreshes the observation once per chunk. Both variants use the released 10-step inference recipe and model seed 42.

All action chunks use left and right `ee_pose` fields with `[x, y, z, qw, qx, qy, qz]` and the corresponding `ee_joint_state` fields for the grippers. The launcher seed is the benchmark seed. The separately installed package owns the model seed, preprocessing and coordinate conversions.

## Model assets

Run the public release installer in the policy environment under the Linux account that runs the server. Select `--benchmark robotwin`, `robodojo` or `robodojo-real` and the original `--model` ID. For example:

```bash
python -m mevoy_wam.install --benchmark robodojo --model MevoY-WAM-Mutual-0
```

The release pins the [Hugging Face snapshot](https://huggingface.co/Midea-AIRC/MevoY-WAM/tree/3dcf174bf399d40abe33ffd449b8dcff758ff6c4) to `3dcf174bf399d40abe33ffd449b8dcff758ff6c4` and checks per-file SHA-256 digests. `<model>` below is either published checkpoint ID.

| Installer `--benchmark` | Fine-tune path in the published snapshot | Installed checkpoint, relative to the server account's home |
| --- | --- | --- |
| `robotwin` | `robotwin/<model>/model.safetensors` | `.mevoy-wam/robotwin/<model>/model.safetensors` |
| `robodojo` | `robodojo/<model>/model.safetensors` | `.mevoy-wam/robodojo/<model>/model.safetensors` |
| `robodojo-real` | `robodojo/<model>/real/model.safetensors` | `.mevoy-wam/robodojo-real/<model>/model.safetensors` |

All six fine-tunes share the `shared/wan/` assets, installed under `~/.mevoy-wam/wan/`. Mux also uses `shared/dino/`, installed under `~/.mevoy-wam/dino/`. For offline installation add `--from-dir /absolute/path/to/model-repo` and retain the snapshot's original layout, including its asset license files.

The pinned package resolves an ID inside the selected track, verifies its digest and accepts only the original ID or the exact installed directory or file path. This is a release-specific asset store. Paths are interpreted by the release loader, including when supplied via an explicit checkpoint path key.

## RoboTwin 2.0 results

See the [full per-task table](results/robotwin_results.md) and [machine-readable counts](results/robotwin_results.json) for the self-reported historical Clean and Randomized evaluations of both models. These runs are separate from the adapter smoke tests below.

## Validation

Local CPU fixtures exercised `eval.sh` and the XPolicyLab debug client for both variants on RoboTwin, RoboDojo simulation and all three RoboDojo Real embodiments, with both plain and encoded RGB observations. The fixtures substituted for transport, model inference and unavailable dependencies. They checked adapter imports, launcher argument forwarding, checkpoint selection and output action shapes. Separately, all ten variant/embodiment combinations completed a 20-action-step debug episode on one RTX 5090 (PyTorch 2.8.0, CUDA 12.8) with the published checkpoints and encoded RGB over local WebSockets: both models on RoboTwin 2.0 (Aloha-AgileX), RoboDojo Sim (ARX X5), and RoboDojo Real (ARX X5, Piper, Piper X). These use synthetic observations and no simulator or physical robot; the Piper/Piper X checks use synthetic robot metadata. This verifies checkpoint loading, transport and the returned action contract, not benchmark performance or a Real station deployment.
