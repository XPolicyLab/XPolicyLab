from pathlib import Path
import shutil
import subprocess


POLICY = Path(__file__).resolve().parents[1]


def test_missing_and_incompatible_source(tmp_path):
    policy = tmp_path / 'policy' / POLICY.name
    policy.mkdir(parents=True)
    for name in ('setup_hwm0.sh', 'check_hwm0.py'):
        shutil.copy(POLICY / name, policy)
    command = ['bash', str(policy / 'setup_hwm0.sh')]
    result = subprocess.run([*command, '--check'], capture_output=True, text=True)
    target = policy.parent / 'HWM0'
    assert result.returncode and 'Missing policy/HWM0' in result.stderr
    assert not target.exists()
    target.mkdir()
    model = target / 'model.py'
    model.write_text('class Model: pass\n')
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode and 'infer_context' in result.stderr
    assert model.read_text() == 'class Model: pass\n'


def test_revision_matches_actor():
    from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.backends.xpolicylab.hwm0 import REVISION

    assert f'revision={REVISION}' in (POLICY / 'setup_hwm0.sh').read_text().splitlines()
