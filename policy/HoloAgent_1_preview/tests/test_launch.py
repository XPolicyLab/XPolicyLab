import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from XPolicyLab.policy.HoloAgent_1_preview import deploy


POLICY = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('mode', ['sim', 'debug'])
def test_episode_dispatch(monkeypatch, mode):
    monkeypatch.setenv('EVAL_ENV_TYPE', mode)
    target = ('XPolicyLab.policy.HWM0.deploy' if mode == 'debug' else
              'XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.robodojo.environment.xpl_callback')
    run = Mock()
    monkeypatch.setitem(sys.modules, target, SimpleNamespace(eval_one_episode=run))
    env, client = object(), object()
    deploy.eval_one_episode(env, client)
    run.assert_called_once_with(env, client)


@pytest.mark.parametrize('mode', ['sim', 'debug'])
def test_absolute_client_interpreter(mode):
    result = subprocess.run([
        'bash', str(POLICY / 'setup_eval_env_client.sh'), 'RoboDojo', 'stack_bowls', 'bundle',
        'arx_x5', 'ee', '0', '0', '/bin/echo', 'action_type=ee', '12345', '127.0.0.1',
    ], env={**os.environ, 'EVAL_ENV_TYPE': mode}, capture_output=True, text=True, check=True)
    assert ('debug_env_client.py' in result.stdout) == (mode == 'debug')
    assert ('src.eval_client.main' in result.stdout) == (mode == 'sim')
    assert '--policy_name HoloAgent_1_preview' in result.stdout
    assert '--port 12345' in result.stdout
