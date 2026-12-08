# MateBot framework with GPT-6.2 Astra

MateBot receives the official task description, current RGB cameras, calibration and proprioception using the XPolicyLab policy interface. GPT-6.2 Astra selects a motion segment. OpenCC CodeRun invokes the registered frame Action. The policy host validates the returned joint control vectors before sending them to the evaluation client.

## Installation

Install the XPolicyLab environment and an OpenCC binary with local MCP support for CodeRun and Action. Set `OPENCC_BIN` if the binary is not in PATH, then run `bash install.sh /path/to/python`. Configure `OPENAI_API_KEY` in the policy environment for the Responses adapter.

## Evaluation

This evaluation-only framework uses ARX X5 joint control and checkpoint `none`. The bundled ARX X5 motion plugin uses kinematics and self-collision geometry. Set `MATEBOT_MOTION_PLUGIN` to replace it with a module exposing `compile_graph(graph, observation)`. The bundled plugin limits position residuals to 2 mm and uses robot geometry only. Contact and line moves keep the strict wrist orientation with a 0.6° error bound. Explicit free-space `transit` moves may use up to 2° if needed to meet the position bound and keep the current gripper command. Scene obstacle avoidance remains a planning responsibility. The plugin returns a dictionary with `steps`, containing one joint-control object per requested control step. Configure the motion plugin, model version and fixed inference parameters before a live evaluation.

For a single stationary protocol check, run inside the MateBot adapter directory:

```bash
export EVAL_ENV_TYPE=debug MATEBOT_DRIVER=astra MATEBOT_DEBUG_EPISODES=1
export DEBUG_OBS_ENCODED=1
bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 "$POLICY_ENV" "$POLICY_ENV"
```

## Local transport and episode budget

The same adapter supports `MATEBOT_ASTRA_TRANSPORT=codex` for local tests with an existing Codex login. Set `MATEBOT_CODEX_BIN` to a compatible Codex App Server executable if the default `codex` executable does not list GPT-6.2 Astra. Tool selection and motion execution use the same frame Action with either transport. Codex login is read by the installed Codex CLI. No account files are needed in this repository.

Set `MATEBOT_EPISODE_STEPS` from the evaluation configuration when a step budget is available. The adapter reports that total and its remaining control steps. The generic Pick uses a grasp center and wrist pose from the current images. It checks the combined budget for approach, descent, closure and lift before sending any controls. Contact segments retain the strict wrist bounds.
