import atexit
import os

from .agent import play
from .environment import Environment
from .settings import Settings
from .tools import RobotTools


def eval_one_episode(TASK_ENV, model_client):
    """Codex observes and acts through its tools, for as many steps as it chooses."""
    try:
        case, settings = _setup(model_client)
        tools = RobotTools(Environment(TASK_ENV, case, settings.step_limit_scale), settings)
        play(tools)
        # An episode that Codex leaves early is scored after the full number of steps, like any other.
        tools.hold_to_end()
    except OSError:  # a CodexFailed too
        # RoboDojo stops the evaluation here, but Isaac Sim would then end the process with status
        # 0, and an evaluation that lacks episodes would look complete.
        atexit.register(os._exit, 1)
        raise


def _setup(model_client):
    """The arguments of eval.sh, from the policy server, and the settings of this machine."""
    try:
        model_client.call(func_name="reset")
        case = model_client.call(func_name="get_case")
        return case, Settings.load(case["ckpt_name"])
    except Exception as error:
        # RoboDojo would score the episode 0 on most errors, such as a timeout of the server.
        raise ConnectionError(f"codex_harness_robodojo_llm cannot start: {error}") from error


def eval_one_episode_batch(TASK_ENV, model_client):
    raise NotImplementedError("codex_harness_robodojo_llm drives one environment; keep eval_batch: false")
