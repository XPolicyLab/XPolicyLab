"""Host-only bridge from the official eval callback to its dedicated local WS process."""
import os
from uuid import uuid4


class DebugEpisode:
    """Map the official synthetic observation field to the same policy boundary."""

    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def get_obs(self):
        obs = dict(self.env.get_obs())
        obs["extra_info"] = {"detailed_instruction": obs["instruction"]}
        return obs


def run_pair(env, control, run):
    from client_server.ws.model_client import WsModelClient

    try:
        key = os.environ["BETAHARNESS_ALLOCATOR_TOKEN"]
        debug = os.environ.get("EVAL_ENV_TYPE") == "debug"
        if debug:
            scored = getattr(env, "_betaharness_debug_completed", 0)
            issued = scored + 1
            unstable = 0
        else:
            # Host control socket only. The episode worker receives neither counts nor layout IDs.
            scored = env.eval_result["eval_time"]
            unstable = env.unstable_nums
            issued = env.seed_manager.idx
        lease = control.call("pair_open", {"token":key, "scored":scored, "issued":issued, "unstable":unstable})
        with WsModelClient(url=lease["url"], evaluation_id=uuid4().hex, trial_id=uuid4().hex,
                           max_connect_attempts=1, connect_timeout_s=5) as client:
            if debug:
                run(DebugEpisode(env), client, lease["binding"], picture_lag=0)
            else:
                run(env, client, lease["binding"])
        if control.call("pair_close", {"token":key, "binding":lease["binding"]}) is not True:
            raise RuntimeError("missing episode retirement receipt")
        if debug:
            env._betaharness_debug_completed = scored + 1
    except SystemExit as stop:
        if stop.__cause__:
            print(f"[pair] unscored client failure: {stop.__cause__}", flush=True)
        raise
    except Exception as error:
        # The official evaluator catches Exception and advances its seed queue. A broken
        # lease must terminate that process before its scoring block or another trial.
        raise SystemExit(f"unscored episode allocation failure: {type(error).__name__}: {error}") from error
