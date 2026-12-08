# MateBot framework with GPT-6.2 Astra

MateBot receives the official task description, current RGB cameras, calibration and proprioception using the XPolicyLab policy interface. GPT-6.2 Astra selects a motion segment. OpenCC CodeRun invokes the registered frame Action. The policy host validates the returned joint control vectors before sending them to the evaluation client.

## Installation

Install the XPolicyLab environment and OpenCC 2.1.888 for Linux with local MCP support for CodeAct, CodeRun, Action, MemoryTool, and Vauto. Set `OPENCC_BIN` if needed, then run `bash install.sh /path/to/python`.

The default transport is OpenAI Responses. Set `OPENAI_API_KEY` to a project credential with GPT-6.2 Astra access. The adapter sends the available head and wrist JPEGs directly as `input_image` items along with the official instruction, calibration and proprioception. This path runs without Codex installed and records the model and request IDs returned by the provider. The optional Codex transport uses the same public tools.

## Online tools

- `project` intersects a current RGB pixel ray with a supplied world-height plane. `locate` triangulates two current image correspondences, rejects low parallax and checks each view's reprojection error. The first execution runs through CodeAct; CodeRun invokes the published frame Action and cross-checks the result.
- `pick` and `submit` run through CodeRun and Action, then native Vauto validates the actual phase graph. The adapter compiles and submits approved joint controls through RoboDojo's policy interface. Vauto 2.1.888's standalone RoboDojo executor is not used. After a motion, Astra must report what it sees in the fresh images before issuing another motion. Unclear evidence blocks a subsequent submit until Astra makes a positive or recovery judgement.
- `remember` and `recall` use the native MemoryTool temporary scratchpad in an episode-specific workspace. The adapter injects the current episode's note at each feedback checkpoint.

On RoboDojo hosts that disable calibration by default, enable the standard `observation.vision.intrinsic_matrix` and `observation.vision.extrinsic_matrix` settings in the ARX X5 evaluation configuration. RGB and camera calibration are sufficient for the documented tool path.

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
