"""GigaBrain-Harness as seen by the XPolicyLab policy server.

Each trial begins with a ``reset`` call; every action then costs one ``update_obs`` and one ``get_action``, and ``on_trial_end``
delivers RoboDojo's verdict at the close.  The episode runs in its own thread, started by the first observation, and its actions are
passed to ``get_action`` via a Bridge.  Starting, PolicyHost reads the environment file (server/envfile.py), checks the robot files
in assets/x5 against their md5 and builds the arm meshes and collision hulls from them (arms/robot_files.py), and starts or checks the
SAM3 service (server/sam3_service.py); a robot file that is not RoboDojo's, or a SAM3 service that cannot be started, stops the policy
server from coming up.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable

from ..arms import robot_files
from ..core.observation import STATUS_FIELD
from ..episode.loop import Episode
from ..episode.settings import Settings
from . import envfile, sam3_service
from .bridge import Bridge
from .robodojo import RoboDojoSession

CHECKOUT = Path(__file__).resolve().parents[2]  #: relative result paths are taken from here
ARM_DIM, EE_DIM = [6, 6], [1, 1]  #: two six-joint arms with one gripper joint each


def play(bridge: Bridge, info: dict[str, Any], config: dict[str, Any], result_dir: Path) -> None:
    """One RoboDojo episode: ``bridge`` (a Bridge) and ``info`` (the status dict) make its session; ``config`` its settings;
    ``result_dir`` where it is recorded."""
    session = RoboDojoSession(bridge, info)
    settings = Settings.from_config(config)
    Episode(session, settings, Path(result_dir)).run()


def stay_put(obs: dict[str, Any]) -> dict[str, list[float]]:
    """Builds an action whose arm-joint and gripper targets are copied from the observation's state, so nothing moves."""
    return {key: [float(v) for v in (value.tolist() if hasattr(value, "tolist") else value)]
            for key, value in (obs.get("state") or {}).items() if key.endswith(("_arm_joint_state", "_ee_joint_state"))}


def _status_of(obs: dict[str, Any]) -> dict[str, Any]:
    """The episode status the client loop added to the observation (deploy.py)."""
    extra = obs.get("additional_info") or {}
    return dict(extra.get(STATUS_FIELD) or {})


def _attempt(run: Callable[..., Any], *args) -> None:
    """``run(*args)``; a failure is printed with its traceback, not raised."""
    try:
        run(*args)
    except Exception:  # noqa: BLE001 - reported; the caller releases the client
        print("[GigaBrain-Harness] the episode failed:\n" + traceback.format_exc(), flush=True)


def _check_embodiment(config: dict[str, Any]) -> None:
    """The deployment asks for joint targets of the two-arm ARX X5, or raises ValueError."""
    _check_action_type(config.get("action_type"))
    env_cfg_type = config.get("env_cfg_type")
    if env_cfg_type:
        _check_dims(env_cfg_type)


def _check_action_type(action_type: Any) -> None:
    if action_type in (None, "", "joint"):
        return
    raise ValueError(f"action_type {action_type!r} is unsupported: GigaBrain-Harness only outputs joint targets ('joint')")


def _check_dims(env_cfg_type: str) -> None:
    from XPolicyLab.utils.process_data import get_robot_action_dim_info  # only there in the policy server

    dims = get_robot_action_dim_info(env_cfg_type)
    arm, ee = (list(dims[key]) for key in ("arm_dim", "ee_dim"))
    if (arm, ee) == (ARM_DIM, EE_DIM):
        return
    raise ValueError(f"{env_cfg_type} (arm_dim {dims['arm_dim']}, ee_dim {dims['ee_dim']}) is not the two-arm ARX X5 that GigaBrain-Harness "
                     f"supports (arm_dim {ARM_DIM}, ee_dim {EE_DIM})")


def _result_dir(config: dict[str, Any]) -> Path:
    """Where the episodes are recorded: GIGABRAIN_RAASC_RESULT_DIR, else result_dir, else results; relative to the checkout."""
    given = os.environ.get("GIGABRAIN_RAASC_RESULT_DIR") or config.get("result_dir") or "results"
    return CHECKOUT / Path(given).expanduser()  # an absolute one stays as it is


def _geometry_ready(started: float) -> None:
    """Say how long the robot geometry took, from ``started`` (time.perf_counter)."""
    print(f"[GigaBrain-Harness] robot geometry from assets/x5 ready in {time.perf_counter() - started:.1f} s", flush=True)


class PolicyHost:
    thread: threading.Thread | None = None  #: the running episode's worker
    episodes = 0  #: episodes started

    def __init__(self, config: dict[str, Any]):
        config = self.config = dict(config or {})
        self.poll_s, self.wrap_up_s = (float(config.get(key) or default) for key, default in (("poll_s", 20.0), ("wrap_up_s", 30.0)))
        self.result_dir = _result_dir(config)
        self.debug = str(os.environ.get("EVAL_ENV_TYPE") or "").lower() == "debug"
        self.bridge, self.last_obs = Bridge(self.poll_s), {}
        _check_embodiment(config)
        self.env_file = envfile.load(CHECKOUT, config)  # before the settings: it may set GIGABRAIN_RAASC_* variables
        started = time.perf_counter()  # after the environment file: it may set GIGABRAIN_RAASC_CACHE_DIR
        robot_files.prepare()  # raises RobotFilesError when assets/x5 is not RoboDojo's
        _geometry_ready(started)
        self.sam3 = sam3_service.Sam3Service.from_settings(Settings.from_config(config), self.result_dir / "sam3", debug=self.debug,
                                                           policy_dir=CHECKOUT)
        self.sam3.start()  # managed: blocks until /health answers, raises if it cannot start
        sam3_service.install(self.sam3)

    # -- XPolicyLab's calls ------------------------------------------------------------------------
    def reset(self) -> None:
        self.last_obs = {}
        if not self.debug:  # an episode still running belongs to a trial the client has left
            self.bridge, self.thread = self.bridge.handed_on(), None

    def update_obs(self, obs: dict[str, Any]) -> None:
        self.last_obs = obs
        live = not self.debug
        first = live and self.thread is None  # the trial's first observation starts its episode
        if live:
            self.bridge.offer_obs(obs)
        if first:
            self._start(_status_of(obs))

    def get_action(self) -> list:
        return self.bridge.next_actions() if not self.debug else [stay_put(self.last_obs)]

    def on_trial_end(self, result: dict[str, Any] | None = None) -> bool:
        return self.debug or self._closed(result)

    def _closed(self, result) -> bool:
        self.bridge.conclude(dict(result or {}))
        self._await_record()
        return True

    def _await_record(self) -> None:
        """Give the episode's worker up to wrap_up_s to write the record before the client moves on (not when called from it)."""
        worker = self.thread
        if worker is not None and worker is not threading.current_thread():
            worker.join(self.wrap_up_s)

    # -- the episode -----------------------------------------------------------------------------
    def _start(self, info: dict[str, Any]) -> None:
        self.episodes += 1
        settings = dict(target=self._episode, args=(self.bridge, info), name=f"raasc-episode-{self.episodes}", daemon=True)
        self.thread = worker = threading.Thread(**settings)
        worker.start()

    def _episode(self, bridge: Bridge, info: dict[str, Any]) -> None:
        try:
            _attempt(play, bridge, info, self.config, self.result_dir)
        finally:
            bridge.finish()  # the client is released whatever happened
