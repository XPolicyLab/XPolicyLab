"""Run a colocated Actor under a separate Linux identity, without native files."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

import tomli_w


def actor_identity(username: str) -> dict:
    """Return subprocess credentials; only a root Linux harness can select them."""
    if sys.platform != 'linux' or os.geteuid() != 0:
        raise ValueError('agent_user requires a root Linux harness')
    import pwd
    account = pwd.getpwnam(username)
    if account.pw_uid == 0 or account.pw_gid == 0:
        raise ValueError('The Actor must have its own non-root user and group')
    return {'user': account.pw_uid, 'group': account.pw_gid, 'extra_groups': []}


def prepare_actor_workspace(output: Path, username: str) -> None:
    group = actor_identity(username)['group']
    # Root owns the directory: its sticky bit protects the frozen lib/examples
    # while the Actor's group can create programs, images and temporary files.
    for directory in (output, output / 'programs', output / '.tmp'):
        directory.mkdir(exist_ok=True)
        os.chown(directory, 0, group)
        directory.chmod(0o1770)
    # The exported SDK and examples must not inherit the harness's private umask.
    for directory in (output / 'lib', output / 'examples'):
        for path in (directory, *directory.rglob('*')):
            os.chown(path, 0, group)
            path.chmod(0o750 if path.is_dir() else 0o640)


def prepare_actor_home(output: Path, private_home: Path, config: dict, username: str,
                       python: str, private_paths: tuple[Path, ...]) -> Path:
    """Expose only Codex configuration and model metadata, never native setup."""
    identity = actor_identity(username)
    instructions = output / 'AGENTS.md'
    os.chown(instructions, 0, identity['group'])
    instructions.chmod(0o640)
    # Fail before dispatch if either side of the Actor's file boundary is broken.
    check = ('import os,sys\n'
             'from pathlib import Path\n'
             'Path("AGENTS.md").read_text()\n'
             'sdk = Path("lib").resolve()\n'
             'sys.path.insert(0, str(sdk))\n'
             'import disproof_rua\n'
             'if not Path(disproof_rua.__file__).resolve().is_relative_to(sdk):\n'
             ' raise SystemExit("Actor did not import the exported SDK")\n'
             'for path in sys.argv[1:]:\n'
             ' try: fd=os.open(path,os.O_RDONLY)\n'
             ' except (PermissionError,FileNotFoundError,NotADirectoryError): continue\n'
             ' else: os.close(fd); raise SystemExit("Actor can read private path: "+path)\n')
    access = subprocess.run([python, '-I', '-B', '-c', check, *(str(p) for p in private_paths)],
                            cwd=output, capture_output=True, text=True, timeout=15, **identity)
    if access.returncode:
        raise PermissionError(f'Actor workspace access check failed: {access.stderr.strip()}')
    home = output / '.actor'
    home.mkdir(mode=0o700)
    os.chown(home, identity['user'], identity['group'])
    models = private_home / 'models.json'
    if models.exists():
        shutil.copyfile(models, home / models.name)
        config['model_catalog_json'] = str(home / models.name)
    config.setdefault('shell_environment_policy', {}).setdefault('set', {})['HOME'] = str(home)
    (home / 'config.toml').write_text(tomli_w.dumps(config))
    for path in home.iterdir():
        os.chown(path, identity['user'], identity['group'])
        path.chmod(0o600)
    return home
