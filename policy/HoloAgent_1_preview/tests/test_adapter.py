import json
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.robodojo.environment.xpl_callback import agent_mode_args, check_agent_exit
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.robodojo.environment.adapter import Adapter
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.robodojo.environment.official_episode import OfficialEpisodeAdapter, run_official_episode
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.contracts import ArmDescription, EnvironmentDescription
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.snapshots import CapturedObservation


def test_planner_session_factory():
    from XPolicyLab.policy.HoloAgent_1_preview.agent.agents.cells import CellsAgent
    from XPolicyLab.policy.HoloAgent_1_preview.agent.session import _create_session_agent

    agent = _create_session_agent('codex', model='fixture', timeout_s=30,
                                  interaction_mode='code-as-policy-subtask-planner')
    assert isinstance(agent, CellsAgent)


def test_policy_configuration(tmp_path, monkeypatch):
    monkeypatch.setattr('os.environ', {'TOOL_PROFILE': 'direct', 'ACTOR_MAX_CHUNKS': '9', 'VLA_REVIEW': 'true'})
    options = agent_mode_args()
    for flag, expected in (('--interaction-mode', 'code-as-policy-subtask-planner'),
                           ('--tool-profile', 'hwm_first'), ('--actor-max-chunks', '1'),
                           ('--actor-actions-per-chunk', '32')):
        assert options[options.index(flag) + 1] == expected
    assert '--no-vla-review' in options
    module = 'XPolicyLab.policy.HoloAgent_1_preview.agent'
    result = subprocess.run([
        sys.executable, '-m', module, 'run', '--integration', 'robodojo', *options,
        '--env-url', 'http://localhost:1234', '--model', 'test', '--provider-url', 'http://localhost:1235',
        '--action-model-url', 'http://localhost:1236', '--action-model-binding', 'robodojo_hwm0_native',
        '--action-model-checkpoint-sha256', 'a' * 64, '--no-sam3', '--validate-config',
    ], cwd=tmp_path, env={'PYTHONPATH': str(Path(__file__).resolve().parents[4])},
        capture_output=True, text=True, check=True)
    assert 'Configuration valid' in result.stdout


def test_undisclosed_control_budget_is_not_reconstructed():
    from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.prepared_episode import Episode

    environment = EnvironmentDescription(arms=[ArmDescription(name='left', control_frame='tool',
        grasp_site_description='test', rotation_radius_m=0)], control_frequency_hz=25, max_episode_steps=None)
    episode = object.__new__(Episode)
    episode.description = SimpleNamespace(environment=environment)
    episode.state = SimpleNamespace(native_steps=17)
    assert episode.remaining_steps is None
    environment.max_episode_steps = 100
    assert episode.remaining_steps == 83


def test_official_episode_borrows_seed_without_reset_or_native_close(tmp_path):
    env = SimpleNamespace(num_envs=1, get_running_env_idx_list=lambda: [0], current_env_seed_map={0: 27},
                          seed_manager=SimpleNamespace(seed_info={27: {"scene_layout": "official-layout"}}))
    with patch.object(Adapter, "__init__", return_value=None) as init, patch.object(Adapter, "start") as start:
        adapter = OfficialEpisodeAdapter(env, tmp_path, "episode")
        init.assert_called_once_with(env, tmp_path, "official-layout", episode_id="episode", owns_native=False,
                                     depth_enabled=False, calibration_enabled=False)
        with patch.object(adapter, '_observation', return_value={'instruction': 'Use the blue bowl.',
                          'extra_info': {'detailed_instruction': 'Nest blue inside green.'}}):
            adapter.start()
        assert adapter._episode_instruction() == 'Use the blue bowl.'
        assert adapter.task_requirements == 'Nest blue inside green.'
        start.assert_called_once_with(reset=False)


@pytest.mark.parametrize('observation,field', [({}, 'obs.instruction'),
    ({'instruction': 'Stack bowls', 'extra_info': {}}, 'obs.extra_info.detailed_instruction')])
def test_official_description_requires_observation_fields(observation, field):
    adapter = OfficialEpisodeAdapter.__new__(OfficialEpisodeAdapter)
    with patch.object(adapter, '_observation', return_value=observation), pytest.raises(ValueError, match=field):
        adapter.start()


def test_official_finish_does_not_grade_or_save_video():
    adapter = OfficialEpisodeAdapter.__new__(OfficialEpisodeAdapter)
    adapter.sealed = False
    with patch.object(adapter, "outcome", return_value={"task_success": None}):
        assert adapter.finish("agent_done", "success")["task_success"] is None
        adapter.finish("shutdown")
    assert adapter.finish_request == {"reason": "agent_done", "status": "success"}


def test_reject_batch_before_touching_native_state(tmp_path):
    with pytest.raises(ValueError, match="one active room"):
        OfficialEpisodeAdapter(SimpleNamespace(num_envs=2), tmp_path, "episode")


@pytest.mark.parametrize("agent_error", [False, True])
def test_callback_loopback_and_owner_thread_cleanup(tmp_path, agent_error):
    native_thread = threading.get_ident()
    calls = []

    class Backend:
        task_requirements = 'Official per-episode detail.'
        layout_sha256 = "a" * 64
        description = EnvironmentDescription(arms=[ArmDescription(name="left", control_frame="tool",
            grasp_site_description="test", rotation_radius_m=0)], control_frequency_hz=25, max_episode_steps=5)

        def __init__(self, env, output, episode_id):
            self.episode_id = episode_id

        def start(self):
            return SimpleNamespace(metadata={"instruction": "stack the bowls"})

        def capture(self, cameras, *, high_resolution):
            assert threading.get_ident() == native_thread
            calls.append("capture")
            return CapturedObservation(self.episode_id, 0, 0, {"native_steps": 0}, {})

        def finish(self, reason, status):
            assert threading.get_ident() == native_thread
            calls.append("finish")
            return {"task_success": None}

        def close(self):
            assert threading.get_ident() == native_thread
            calls.append("close")

    def agent(url, output):
        with httpx.Client(base_url=url, trust_env=False, timeout=3) as client:
            info = client.get("/info").raise_for_status().json()
            assert info["episode_id"] == output.parent.name
            assert info["metadata"]["layout_id"] == 27
            assert info['metadata']['task_requirements'] == Backend.task_requirements
            assert client.get("/snapshots/latest").is_success
        if agent_error:
            raise RuntimeError("planner stopped")

    env = SimpleNamespace(task_name="stack_bowls", eval_seed=0, current_env_seed_map={0: 27}, run_id="official")
    with patch("XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.robodojo.environment.official_episode.OfficialEpisodeAdapter", Backend):
        if agent_error:
            with pytest.raises(RuntimeError, match="planner stopped"):
                run_official_episode(env, tmp_path, agent)
        else:
            run_official_episode(env, tmp_path, agent)
    assert calls == ["capture", "finish", "close"]


def test_agent_exit_requires_matching_episode_receipt(tmp_path):
    output = tmp_path / "agent"
    path = output / "session" / "result.json"
    path.parent.mkdir(parents=True)
    record = {"accepted": True, "retryable": False, "task_success": False,
              "episode_identity": {"episode_id": tmp_path.name}}
    path.write_text(json.dumps(record))
    check_agent_exit(1, output)
    for fields in ({"error": "transport"}, {"episode_identity": {}}, {"storage_errors": {"write": "failed"}}):
        path.write_text(json.dumps({**record, **fields}))
        with pytest.raises(RuntimeError):
            check_agent_exit(1, output)
