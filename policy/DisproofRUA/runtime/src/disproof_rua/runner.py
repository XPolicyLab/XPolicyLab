"""Launch one case, manage its processes, and archive the session."""
from __future__ import annotations

import argparse
import contextlib
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
import fcntl
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, overload

import tomli_w

from disproof_rua.adapter_source import adapter_package_hashes, adapter_package_root, copy_adapter_package
from disproof_rua.client import request
from disproof_rua.codex import CODEX_DEFAULTS, execute as codex, tomllib
from disproof_rua.codex.budget import BudgetGateway
from disproof_rua.codex.credentials import KeyPool
from disproof_rua.codex.isolation import actor_identity, prepare_actor_workspace
from disproof_rua.codex.execute import AgentResult
from disproof_rua.server import EpisodeResult
from disproof_rua.utils import Tracer, public_value, write_json
from disproof_rua.types import NativeScore
from disproof_rua.settings import RuntimeSettings, Settings, load_settings


@dataclass(frozen=True)
class RunResult:
    case: dict[str, Any]
    episode: EpisodeResult | None = None
    codex_status: str | None = None
    error: str | None = None
    native_tool_calls: int = 0
    elapsed_s: float = 0.0
    requests: int | None = None
    request_rejections: list[str] = field(default_factory=list)
    model_time_s: float | None = None
    agent_tools_time_s: float | None = None
    robotics_time_s: float | None = None
    task_time_s: float | None = None
    model_robotics_overlap_s: float | None = None

    @property
    def native_success(self) -> bool | None:
        return self.episode.native_success if self.episode and self.episode.status != 'running' else None

    @property
    def native_score(self) -> NativeScore | None:
        return self.episode.native_score if self.episode and self.episode.status != 'running' else None

    def to_dict(self) -> dict:
        return {**{item.name: public_value(getattr(self, item.name)) for item in fields(self)},
                'native_success': self.native_success, 'native_score': public_value(self.native_score)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunResult:
        values = {item.name: data[item.name] for item in fields(cls) if item.name in data}
        values["case"] = dict(data["case"])
        values["episode"] = EpisodeResult.from_dict(data["episode"]) if data.get("episode") else None
        values["error"] = codex.error_text(data.get("error"))
        return cls(**values)


@dataclass
class Session:
    case: dict[str, Any]
    settings: Settings
    output: Path
    temporary_home: tempfile.TemporaryDirectory = field(repr=False, compare=False)
    trace: Tracer = field(repr=False, compare=False)
    runtime_log: list[str] = field(default_factory=list, repr=False, compare=False)
    started: float = field(default_factory=time.monotonic, repr=False, compare=False)
    device_finished_s: float | None = None
    device_ready_s: float | None = None
    client_finished_s: float | None = None
    device_clock_domain: str | None = None
    result: RunResult = field(init=False)
    source_sha256: str = ''
    adapter_sha256: str = ''
    adapter_package_sha256: dict[str, str] = field(default_factory=dict)
    private_paths: tuple[Path, ...] = ()
    server_env: dict[str, str] = field(default_factory=dict, repr=False)
    python_runtime: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.result = RunResult(self.case)

    @property
    def source(self) -> Path:
        return self.home / 'source' / 'disproof_rua'

    @property
    def deadline(self) -> float:
        return float('inf') if self.settings.case_timeout_s is None else self.started + self.settings.case_timeout_s

    @property
    def expired(self) -> bool:
        return time.monotonic() >= self.deadline

    @overload
    def timeout(self, limit: float) -> float: ...

    @overload
    def timeout(self, limit: None = None) -> float | None: ...

    def timeout(self, limit: float | None = None) -> float | None:
        if self.settings.case_timeout_s is None:
            return limit
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Case wall-clock limit reached')
        return min(remaining, limit) if limit is not None else remaining

    @property
    def home(self) -> Path:
        return Path(self.temporary_home.name)

    @property
    def socket(self) -> Path:
        if self.settings.agent_user is not None:
            return Path('/tmp') / (self.home.name + '.sock')
        return self.home / 'runtime.sock'

    def write_instructions(self, api: dict) -> None:
        template = (self.source / 'codex/template/AGENTS.md').read_text()
        examples = []
        for path in sorted((self.output / 'examples').glob('*.md')):
            heading, _, body = path.read_text().partition('\n\n')
            title = heading.removeprefix('# ').strip()
            examples.append(f'- [{title}](examples/{path.name}): {body.splitlines()[0]}')
        camera_groups: list[tuple[list[str], dict]] = []
        for name, camera in api['cameras'].items():
            for names, contract in camera_groups:
                if camera == contract:
                    names.append(name)
                    break
            else:
                camera_groups.append(([name], camera))

        devices = [('connection.robot', 'connection.robot', api['robot'])]
        for names, camera in camera_groups:
            if len(names) == 1:
                prefix = f'connection.cameras[{names[0]!r}]'
                heading = prefix
            else:
                prefix = 'connection.cameras[name]'
                heading = f'{prefix} for name in {", ".join(repr(name) for name in names)}'
            devices.append((prefix, heading, camera))

        descriptions = []
        for prefix, heading, device in devices:
            descriptions.append(f'{heading}: {device["type"]}')
            descriptions.extend(f"- `{name}` source: `{(Path('lib') / path).as_posix()}`"
                                for name, path in device['sources'].items())
            for group, target in (('skills', prefix), ('actions', prefix + '.actions')):
                for name, method in device[group].items():
                    summary = method['description'].split('\n\n', 1)[0].replace('\n', ' ')
                    descriptions.append(f"- `{target}.{name}{method['signature']}`: {summary}")
        instructions = (template.replace('{python_executable}', self.python_runtime['executable'])
                        .replace('{source_dir}', 'lib/disproof_rua')
                        .replace('{examples_index}', '\n'.join(examples))
                        .replace('{device_api}', '\n'.join(descriptions)))
        (self.output / 'AGENTS.md').write_text(instructions)

    def write_manifest(self, api: dict) -> None:
        config = tomllib.loads((self.home / 'config.toml').read_text())
        settings = public_value(self.settings)
        settings.pop('api_key')
        write_json(self.output / 'manifest.json', {
            'case': self.case, 'config': settings, 'api': api,
            'source_sha256': self.source_sha256,
            'adapter_sha256': self.adapter_sha256,
            'adapter_package_sha256': self.adapter_package_sha256,
            'python_runtime': self.python_runtime,
            'instructions_template_sha256': hashlib.sha256(
                (self.source / 'codex/template/AGENTS.md').read_bytes()).hexdigest(),
            'permissions': config['permissions'][config['default_permissions']],
            'codex_version': subprocess.check_output([str(self.settings.codex_path), '--version'],
                                                     text=True, timeout=self.timeout()).strip(),
        })
        if self.settings.agent_user is not None:
            # Source provenance and the frozen case remain private to the harness.
            (self.output / 'manifest.json').chmod(0o600)

    def close(self) -> None:
        try:
            if self.settings.save_trace:
                self.trace.save(self.output / 'trace.jsonl')
            else:
                path = self.output / 'result.json'
                if path.exists():
                    result = json.loads(path.read_text())
                    manifest = self.output / 'manifest.json'
                    result['manifest'] = json.loads(manifest.read_text()) if manifest.exists() else None
                    result['metrics'] = self.trace.summary()
                    result['phases'] = {
                        'prepare_and_initialize_s': self.device_ready_s - self.started if self.device_ready_s is not None else None,
                        'execute_s': self.client_finished_s - self.device_ready_s
                            if self.client_finished_s is not None and self.device_ready_s is not None else None,
                        'finalize_s': time.monotonic() - self.client_finished_s if self.client_finished_s is not None else None}
                    remote = self.home / 'remote-summary.json'
                    if remote.exists():
                        result['remote_summary'] = json.loads(remote.read_text())
                    write_json(path, result)
                    manifest.unlink(missing_ok=True)
            if self.runtime_log and self.settings.save_trace:
                log = ''.join(self.runtime_log)
                log = self.trace.redact(log)
                (self.output / 'runtime.log').write_text(log)
        finally:
            self.temporary_home.cleanup()


DeviceLauncher = Callable[
    [Session, RuntimeSettings], contextlib.AbstractContextManager[tuple[Any, Any, Any, str | None]]]


def native_instruction_case(case: dict, instruction: str | None, *, create: bool) -> dict:
    """Seal one native instruction before model execution and match it on repeats."""
    binding = case.get('instruction_binding') or {}
    if binding.get('mode') != 'native_verbatim' or case.get('instruction'):
        return case
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('Native initialization did not provide a task instruction')
    path = Path(binding.get('receipt', ''))
    if not path.is_absolute():
        raise ValueError('Native instruction binding requires an absolute private receipt path')
    identity = {key: value for key, value in case.items() if key != 'instruction'}
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    receipt = {'case_sha256': fingerprint, 'instruction': instruction,
               'instruction_sha256': hashlib.sha256(instruction.encode()).hexdigest()}
    if create:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                if json.loads(path.read_text()) != receipt:
                    raise ValueError('Native instruction differs from its first frozen binding')
            else:
                temporary = path.with_suffix('.tmp')
                write_json(temporary, receipt)
                temporary.replace(path)
                path.chmod(0o444)
    elif not path.exists() or json.loads(path.read_text()) != receipt:
        raise ValueError('Outcome does not match a pre-execution native instruction receipt')
    return {**case, 'instruction': instruction}


def prepare_session(case: Mapping[str, Any], output: Path, settings: Settings) -> Session:
    """Prepare directories and freeze one source version for both processes."""
    case = dict(case)
    binding = case.get('instruction_binding') or {}
    if not isinstance(case.get('instruction'), str) or not case['instruction'].strip():
        if binding.get('mode') != 'native_verbatim' or not Path(binding.get('receipt', '')).is_absolute():
            raise ValueError('The task needs a nonempty instruction or a native instruction binding')
    if not settings.enabled:
        raise ValueError('This provider is disabled')
    if settings.adapter_path is None:
        raise ValueError('Select an external adapter with --adapter or adapter_path')
    adapter_path = settings.adapter_path.expanduser().resolve(strict=True)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'programs').mkdir()
    # Keep Unix socket paths short on macOS; private server code stays outside the workspace.
    temporary_home = tempfile.TemporaryDirectory(prefix='disproof-rua-', dir='/tmp')
    session = Session(case, settings, output, temporary_home,
                      Tracer(settings.api_key, compact=not settings.save_trace))
    try:
        if settings.api_key_pool is not None:
            pool = KeyPool(settings.api_key_pool)
            pool.current()
            session.trace.secret = pool.secrets
        shutil.copytree(Path(str(files('disproof_rua'))), session.source,
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        digest = hashlib.sha256()
        for path in sorted(session.source.rglob('*')):
            if path.is_file():
                digest.update(path.relative_to(session.source).as_posix().encode() + b'\0')
                digest.update(path.read_bytes())
        session.source_sha256 = digest.hexdigest()
        export_public_package(session.source, output)
        shutil.copytree(session.source / 'codex/template/examples', output / 'examples')
        session.private_paths = (*settings.private_paths, adapter_path, session.home)
        if binding.get('receipt'):
            session.private_paths += (Path(binding['receipt']).parent,)
        package = adapter_package_root(adapter_path)
        entry = adapter_path
        if package is not None:
            frozen_package = session.source.parent / package.name
            copy_adapter_package(package, frozen_package)
            session.adapter_package_sha256 = adapter_package_hashes(frozen_package)
            session.private_paths += (package,)
            entry = frozen_package / adapter_path.relative_to(package)
        frozen_adapter = session.home / 'external_adapter.py'
        shutil.copyfile(entry, frozen_adapter)
        session.adapter_sha256 = hashlib.sha256(frozen_adapter.read_bytes()).hexdigest()
        if settings.api_key_pool is not None:
            session.private_paths += (settings.api_key_pool.parent, pool.state_path.parent)
        if settings.codex_auth_file is not None:
            session.private_paths += (settings.codex_auth_file.resolve().parent,)
        session.server_env = dict(os.environ, PYTHONPATH=str(session.source.parent),
                                  PYTHONDONTWRITEBYTECODE='1')
        # Fail preparation before starting a native simulator or querying a model.
        session.python_runtime = python_runtime_info(settings.agent_python or settings.runtime_python)
        info = session.python_runtime
        runtime_paths = (Path(info['executable']).absolute(), Path(info['prefix']),
                         *(Path(package['path']) for package in info['packages'].values()))
        if any(path.is_relative_to(private.resolve()) for path in runtime_paths for private in session.private_paths):
            raise ValueError('Prepared Agent Python is inside a private worktree or artifact directory; '
                             'create an external SDK environment and set agent_python')
        if settings.agent_user is not None:
            prepare_actor_workspace(output, settings.agent_user)
        return session
    except BaseException:
        temporary_home.cleanup()
        raise


def python_runtime_info(executable: str) -> dict:
    """Check the exact interpreter and only the public SDK's numerical dependencies."""
    program = '''import json, sys
from pathlib import Path
import numpy, scipy, cv2, shapely, PIL
modules = [numpy, scipy, cv2, shapely, PIL]
print(json.dumps({'executable': sys.executable, 'prefix': sys.prefix,
    'version': sys.version.split()[0],
    'packages': {module.__name__: {'path': str(Path(module.__file__).parent),
        'version': module.__version__} for module in modules}}))
'''
    result = subprocess.run([executable, '-c', program], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise RuntimeError('Prepared Python cannot import SDK dependencies: ' + result.stderr[-1500:])
    return json.loads(result.stdout)


def configure_codex(session: Session) -> None:
    settings = session.settings
    if settings.codex_sha256:
        actual_hash = hashlib.sha256(settings.codex_path.read_bytes()).hexdigest()
        if actual_hash != settings.codex_sha256:
            raise RuntimeError('Pinned Codex binary changed')
    config = deepcopy(CODEX_DEFAULTS)
    config['model'] = settings.model
    if settings.reasoning_effort is not None:
        config['model_reasoning_effort'] = settings.reasoning_effort
    for name in ('model_context_window', 'model_auto_compact_token_limit'):
        if getattr(settings, name) is not None:
            config[name] = getattr(settings, name)
    if settings.codex_auth_file is not None:
        # A private Codex process uses native OpenAI model metadata and in-memory login.
        config['model_provider'] = 'openai'
        config.pop('model_providers', None)
        if settings.max_requests is not None:
            catalog = json.loads(subprocess.check_output(
                [str(settings.codex_path), 'debug', 'models', '--bundled'], text=True, timeout=session.timeout()))
            models = catalog['models'] if isinstance(catalog, dict) else catalog
            native_model = next((item for item in models if item['slug'] == settings.model), None)
            if native_model is None:
                cache = settings.codex_auth_file.parent / 'models_cache.json'
                if cache.is_file():
                    cached = json.loads(cache.read_text())
                    native_model = next((item for item in cached['models'] if item['slug'] == settings.model), None)
            if native_model is None:
                raise ValueError('The selected native model is absent from the bundled and account model catalogs')
            # Keep native model metadata, using HTTP so every retry is counted.
            native_model.update(prefer_websockets=False, use_responses_lite=False)
            write_json(session.home / 'models.json', {'models': [native_model]})
            config['model_catalog_json'] = str(session.home / 'models.json')
    else:
        configure_api_model(session, config)

    # Host resources and implementation code stay outside the public workspace.
    permissions = config['permissions'][config['default_permissions']]
    permissions['filesystem'][':workspace_roots']['examples'] = 'read'
    # Reopen only this workspace beneath the private artifact roots.
    permissions['filesystem'][str(session.output.parent)] = 'deny'
    for path in session.private_paths:
        permissions['filesystem'][str(path.resolve())] = 'deny'
    if settings.agent_user is not None:
        # The container cannot create nested namespaces. Linux DAC isolates the
        # non-root Actor instead; qualification must verify its denied paths.
        config['default_permissions'] = 'os-user'
        config['permissions'] = {'os-user': {
            'filesystem': {':root': 'write'}, 'network': {'enabled': True}}}
    runtime = Path(session.python_runtime['executable']).absolute()
    temporary = session.output / '.tmp'
    temporary.mkdir(exist_ok=True)
    shell = config.setdefault('shell_environment_policy', {}).setdefault('set', {})
    shell.update(TMPDIR=str(temporary), TMPPREFIX=str(temporary / 'zsh'),
                 DISPROOF_RUA_SOCKET=str(session.socket),
                 PYTHONPATH=str(session.output / 'lib'), PYTHONDONTWRITEBYTECODE='1',
                 PATH=str(runtime.parent) + os.pathsep
                      + os.environ.get('PATH', os.defpath))
    if settings.agent_user is not None:
        shell['SHELL'] = '/bin/bash'
    (session.home / 'config.toml').write_text(tomli_w.dumps(config))


def configure_api_model(session: Session, config: dict) -> None:
    """Describe an external API model and connect its per-run request relay."""
    settings = session.settings
    overrides = json.loads((session.source / 'codex/template/model-template.json').read_text())
    base_model = overrides.pop('base_model')
    catalog = json.loads(subprocess.check_output(
        [str(settings.codex_path), 'debug', 'models', '--bundled'], text=True, timeout=session.timeout()))
    models = catalog['models'] if isinstance(catalog, dict) else catalog
    model = next((item for item in models if item['slug'] == settings.model), None)
    if model is None:
        model = next((item for item in models if item['slug'] == base_model), None)
    if model is None:
        raise ValueError(f'Pinned Codex catalog lacks the base model {base_model}')
    model.update(overrides, slug=settings.model, display_name=settings.model)
    write_json(session.home / 'models.json', {'models': [model]})

    config.update(model=settings.model, model_catalog_json=str(session.home / 'models.json'))
    config['model_providers']['disproof_rua'].update(
        base_url='http://127.0.0.1:0/v1',
        stream_idle_timeout_ms=int((settings.provider_read_timeout_s + 30) * 1000),
    )


def export_public_package(source: Path, output: Path) -> Path:
    """Snapshot only the public Python package from this run's source version."""
    destination = output / 'lib' / 'disproof_rua'
    paths = [source / name for name in ('__init__.py', 'client.py', 'utils.py', 'types.py')]
    for directory in ('robot', 'camera'):
        paths.extend(sorted((source / directory).rglob('*.py')))
    destination.mkdir(parents=True)
    for path in paths:
        target = destination / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    return destination


def read_events(stream, trace: Tracer, clock_domain: str | None = None) -> None:
    for line in stream:
        event = json.loads(line)
        if clock_domain is not None:
            event['clock_domain'] = clock_domain
        trace.record(event)


def read_log(stream, log: list[str]) -> None:
    with stream:
        log.extend(stream)


def signal_process(process, signum=signal.SIGTERM) -> None:
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass
    except PermissionError as error:
        # macOS can report EPERM for a process group whose leader is a zombie.
        # Confirm exit before suppressing it; a live child remains an error.
        try:
            process.wait(timeout=.1)
        except subprocess.TimeoutExpired:
            raise error


def stop_server(session: Session, process) -> None:
    if process.poll() is not None:
        return
    if session.expired:
        signal_process(process)
    else:
        completed = session.result.codex_status == 'completed' and not session.result.error
        try:
            request(session.socket, 'close', status='model_done' if completed else 'closed', timeout=5)
        except (OSError, ValueError, RuntimeError):
            pass  # The process may already have exited; still reap it below.
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        signal_process(process)
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            signal_process(process, signal.SIGKILL)
            process.wait()


@contextlib.contextmanager
def local_device_process(session: Session, settings: RuntimeSettings):
    """Start the local device service and expose its event and log streams."""
    config_path = session.home / 'server.json'
    write_json(config_path, settings)
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd) as events:
        try:
            process = subprocess.Popen(
                [session.settings.runtime_python, '-m', 'disproof_rua.server', str(config_path),
                 '--socket', str(session.socket), '--events-fd', str(write_fd)],
                cwd=session.output, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, start_new_session=True, pass_fds=(write_fd,),
                env=session.server_env,
            )
        finally:
            os.close(write_fd)
        yield process, events, process.stdout, None


@contextlib.contextmanager
def start_server(session: Session, *, device_launcher: DeviceLauncher | None = None):
    """Supervise a device process and join its readers on every exit.

    A launcher takes (session, runtime) and yields the process, event stream,
    log stream and clock domain. None identifies this host's monotonic clock.
    """
    settings = RuntimeSettings(
        session.home / 'external_adapter.py',
        {**session.settings.adapter_config, **session.case.get('adapter_config', {}), 'case': session.case},
        case_timeout_s=session.timeout(), max_actions=session.settings.max_actions,
        action_timeout_s=session.settings.action_timeout_s,
        save_trace=session.settings.save_trace,
    )
    launch = local_device_process if device_launcher is None else device_launcher
    with launch(session, settings) as (process, events, log, clock_domain):
        session.device_clock_domain = clock_domain
        readers = [
            threading.Thread(target=read_events, args=(events, session.trace, clock_domain), daemon=True),
            threading.Thread(target=read_log, args=(log, session.runtime_log), daemon=True),
        ]
        for reader in readers:
            reader.start()
        # Stop native work at the wall-clock deadline even if a call hangs.
        watchdog = None
        if session.settings.case_timeout_s is not None:
            watchdog = threading.Timer(max(0, session.deadline - time.monotonic()), signal_process, args=(process,))
            watchdog.daemon = True
            watchdog.start()
        try:
            startup_deadline = min(time.monotonic() + session.settings.device_startup_timeout_s, session.deadline)
            while True:
                if process.poll() is not None:
                    readers[1].join()
                    raise RuntimeError('Device server failed to start: ' + ''.join(session.runtime_log)[-4000:])
                if time.monotonic() >= startup_deadline:
                    raise TimeoutError('Device server startup timed out')
                if session.socket.exists():
                    if clock_domain is None:
                        break
                    try:
                        # A transport endpoint can appear before its device service is ready.
                        remaining_startup = max(.01, startup_deadline - time.monotonic())
                        reply = request(session.socket, 'state', timeout=session.timeout(remaining_startup))
                        if 'api' in reply:
                            break
                    except (OSError, ValueError):
                        pass
                time.sleep(.05)
            if session.settings.agent_user is not None:
                identity = actor_identity(session.settings.agent_user)
                os.chown(session.socket, 0, identity['group'])
                session.socket.chmod(0o660)
            session.device_ready_s = time.monotonic()
            yield session.socket
        finally:
            try:
                stop_server(session, process)
                session.device_finished_s = time.monotonic()
            finally:
                if watchdog is not None:
                    watchdog.cancel()
                    watchdog.join()
                for reader in readers:
                    reader.join()


def execute_client(session: Session) -> RunResult:
    """Configure and run the model client against the already running server."""
    gateway = None
    agent = AgentResult()
    try:
        state = request(session.socket, 'state', timeout=session.timeout())
        if (session.case.get('instruction_binding') or {}).get('mode') == 'native_verbatim' and not session.case.get('instruction'):
            if state['episode_ended']:
                raise ValueError('Frozen case ends during native initialization, before model execution')
            session.case = native_instruction_case(session.case, state.get('instruction'), create=True)
        if session.device_clock_domain is None:
            session.private_paths += tuple(Path(p) for p in state['private_paths'])
        configure_codex(session)
        api = state['api']
        session.write_instructions(api)
        session.write_manifest(api)
        if session.settings.codex_auth_file is not None and session.settings.max_requests is None:
            agent = codex.run_agent(session)
        else:
            gateway = BudgetGateway(session.settings, trace=session.trace)
            with gateway:
                path = session.home / 'config.toml'
                config = tomllib.loads(path.read_text())
                if session.settings.codex_auth_file is not None:
                    config['openai_base_url'] = gateway.url
                else:
                    config['model_providers']['disproof_rua']['base_url'] = gateway.url
                path.write_text(tomli_w.dumps(config))
                agent = codex.run_agent(session)
    except KeyboardInterrupt:
        agent = replace(agent, codex_status='interrupted', error='Interrupted by user')
    except Exception as exc:
        if not session.expired:
            agent = replace(agent, error=codex.error_message(exc, session.settings))
    if gateway is not None and gateway.exhausted and not session.expired:
        message = f'Local request budget exhausted: {gateway.requests}/{session.settings.max_requests}'
        agent = replace(agent, codex_status='request_limit',
                        error=message + ('; ' + agent.error if agent.error else ''))
    return RunResult(case=session.case, codex_status=agent.codex_status, error=agent.error,
                     native_tool_calls=agent.native_tool_calls, requests=gateway.requests if gateway else None,
                     request_rejections=list(gateway.rejections) if gateway else [])


def collect_result(session: Session) -> RunResult:
    """Collect the final server event and archive results after both processes stop."""
    try:
        agent = session.result
        # Post-execution archival must not consume the robot's execution budget.
        finished = session.device_finished_s if session.device_finished_s is not None else time.monotonic()
        timed_out = finished >= session.deadline
        for line in reversed(session.trace.records):
            event = json.loads(line)
            if event['source'] == 'runtime' and event['kind'] == 'episode':
                episode = EpisodeResult.from_dict(event['payload'])
                if timed_out:
                    episode = replace(episode, status='case_timeout', native_success=None, native_score=None)
                agent = replace(agent, episode=episode, error=agent.error or episode.error)
                break
        if agent.episode is None and not timed_out and not agent.error:
            agent = replace(agent, error='Device server exited without a final episode result')
        if timed_out:
            agent = replace(agent, codex_status='case_timeout')
            session.trace.write('harness', 'case_timeout', {'limit_s': session.settings.case_timeout_s})
        timings = session.trace.timings()
        if session.device_clock_domain is not None and timings:
            # Monotonic clocks on different hosts cannot be intersected honestly.
            timings.update(robotics_time_s=None, agent_tools_time_s=None, model_robotics_overlap_s=None)
            session.trace.write('harness', 'timing_scope', {
                'device_clock_domain': session.device_clock_domain,
                'note': 'Device timing intervals use another clock; cross-clock timing partition is unavailable.'})
        if session.settings.codex_auth_file is not None and agent.requests is None and timings:
            # Native Codex owns HTTP retries; do not invent provider timing or request counts.
            timings.update(model_time_s=None, agent_tools_time_s=None, model_robotics_overlap_s=None)
        if agent.episode is None and timings:
            # Device work may have been killed before its final measurements were available.
            timings.update(robotics_time_s=None, agent_tools_time_s=None, model_robotics_overlap_s=None)
        result = replace(agent, **timings, elapsed_s=time.monotonic() - session.started)
        write_json(session.output / 'result.json', result)
        return result
    finally:
        session.close()


def run(case: Mapping[str, Any], output: Path, *, settings: Settings | None = None,
        device_launcher: DeviceLauncher | None = None) -> RunResult:
    session = prepare_session(case, output, settings if settings is not None else load_settings())
    try:
        with start_server(session, device_launcher=device_launcher):
            session.result = execute_client(session)
            session.client_finished_s = time.monotonic()
    except KeyboardInterrupt:
        session.result = replace(session.result, codex_status='interrupted', error='Interrupted by user')
    except Exception as exc:
        if not session.expired:
            session.result = replace(session.result, error=codex.error_message(exc, session.settings))
    return collect_result(session)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('--adapter', type=Path, help='External Python file exposing open_adapter(config)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--settings', type=Path, default=Path('.disproof_rua/private.json'))
    args = parser.parse_args()
    settings = load_settings(args.settings)
    if args.adapter is not None:
        settings = replace(settings, adapter_path=args.adapter)
    result = run(json.loads(args.case.read_text()), args.output, settings=settings)
    print(json.dumps(public_value(result)))
    if result.error or result.codex_status == 'case_timeout':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
