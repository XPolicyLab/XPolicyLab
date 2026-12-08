# MateBot framework with GPT-6.2 Astra

MateBot receives the official task description, current RGB cameras, calibration and proprioception using the XPolicyLab policy interface. GPT-6.2 Astra selects a motion segment. OpenCC CodeRun invokes the registered frame Action. The policy host validates the returned joint control vectors before sending them to the evaluation client.

## Installation

Install the XPolicyLab environment, Bun and a pinned OpenCC distribution. Set `OPENCC_SRC` to its source directory and run `bash install.sh /path/to/python`. The runtime can load an external JavaScript dependency tree through `NODE_PATH`. Configure `OPENAI_API_KEY` in the policy environment for the Responses adapter.

## Evaluation

This evaluation-only framework uses ARX X5 joint control and checkpoint `none`. A live simulation needs a `MATEBOT_MOTION_PLUGIN` module exposing `compile_graph(graph, observation)`. The plugin returns a dictionary with `steps`, containing one joint-control object per requested control step. Configure the motion plugin, model version and fixed inference parameters before a live evaluation.

For a single stationary protocol check, run inside the MateBot adapter directory:

```bash
export EVAL_ENV_TYPE=debug MATEBOT_DRIVER=astra MATEBOT_DEBUG_EPISODES=1
export DEBUG_OBS_ENCODED=1
bash eval.sh RoboDojo stack_bowls none arx_x5 joint 0 0 0 "$POLICY_ENV" "$POLICY_ENV"
```
