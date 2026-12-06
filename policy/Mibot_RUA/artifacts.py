"""Mibot-RUA artifacts: the harness runtime (runtime/) and the knowledge snapshots (README, Installation, Model Assets).

  python artifacts.py deps [--install]        check (or install) the client-side Python dependencies
  python artifacts.py knowledge --ckpt NAME [--seeds 1] [--tasks a,b]
                                              install the knowledge release NAME pinned in release.json
  python artifacts.py check [--model-env]     what an evaluation needs: dependencies, the runtime (every file of
                                              runtime/ against runtime/EXPORT.json) and, with --model-env, the
                                              model endpoint and key variables (names only)

The runtime ships in runtime/: an eval-only export of one Mibot-RUA commit. Every knowledge archive is an asset
of the GitHub release named in release.json (release.repo and release.tag), downloaded with Python's standard
library and verified against its snapshot manifest when unpacked; unpacked files are made read-only.
MIBOT_RUA_ARTIFACTS_DIR=<dir> reads the archives from a local folder instead (either <dir>/knowledge/<ckpt>/<name>
or <dir>/<name>). If the GitHub repository is private, export GITHUB_TOKEN or GH_TOKEN.
Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request

POLICY_DIR = Path(__file__).resolve().parent
CHECKPOINTS = POLICY_DIR / 'checkpoints'
RUNTIME = POLICY_DIR / 'runtime'
# The harness runtime's dependencies (its requirements.txt), checked in the evaluation client's Python.
DEPENDENCIES = (('numpy', 'numpy', '>=1.24,<3'), ('scipy', 'scipy', '>=1.10,<2'), ('PIL', 'Pillow', '>=10,<13'),
                ('cv2', 'opencv-python-headless', '>=4.8,<5'), ('yaml', 'pyyaml', '>=5,<7'))
STANDARD_VARIANT_SUFFIX = '_random'
RELEASE_TAG = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
REPO_SLUG = re.compile(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+')
DOWNLOAD_TIMEOUT_S = 300


class ArtifactError(RuntimeError):
    pass


def release():
    path = POLICY_DIR / 'release.json'
    if not path.is_file():
        raise ArtifactError(f'{path} is missing')
    return json.loads(path.read_text())


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


# ------------------------------------------------------------------ fetching

class _CrossHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Drop Authorization when GitHub redirects a release asset download to object storage."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            orig_host = urllib.parse.urlsplit(req.full_url).hostname
            new_host = urllib.parse.urlsplit(newurl).hostname
            if orig_host != new_host:
                redirected.headers.pop('Authorization', None)
                redirected.unredirected_hdrs.pop('Authorization', None)
        return redirected


def _download_stream(url, dest, headers=None):
    opener = urllib.request.build_opener(_CrossHostRedirectHandler)
    request_headers = {'User-Agent': 'Mibot-RUA/1.0', **(headers or {})}
    req = urllib.request.Request(url, headers=request_headers)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f'.{dest.name}.{os.getpid()}.part')
    try:
        with opener.open(req, timeout=DOWNLOAD_TIMEOUT_S) as response, open(part, 'wb') as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _download_github_asset(repo, tag, asset_name, dest):
    base = (os.environ.get('MIBOT_RUA_RELEASE_BASE_URL') or 'https://github.com').rstrip('/')
    direct_url = f'{base}/{repo}/releases/download/{urllib.parse.quote(tag)}/{urllib.parse.quote(asset_name)}'
    token = os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN')
    try:
        _download_stream(direct_url, dest)
        return
    except urllib.error.HTTPError as exc:
        if not (token and exc.code in (401, 403, 404) and not os.environ.get('MIBOT_RUA_RELEASE_BASE_URL')):
            raise ArtifactError(f'failed to download {direct_url}: HTTP {exc.code}') from exc
    except urllib.error.URLError as exc:
        raise ArtifactError(f'failed to download {direct_url}: {exc.reason}') from exc

    # Private GitHub repository fallback via the GitHub Releases API when GITHUB_TOKEN / GH_TOKEN is set.
    api_base = (os.environ.get('GITHUB_API_URL') or 'https://api.github.com').rstrip('/')
    meta_url = f'{api_base}/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}'
    auth = {'Authorization': f'Bearer {token}', 'Accept': 'application/vnd.github+json',
            'User-Agent': 'Mibot-RUA/1.0'}
    try:
        with urllib.request.urlopen(urllib.request.Request(meta_url, headers=auth),
                                    timeout=DOWNLOAD_TIMEOUT_S) as resp:
            meta = json.loads(resp.read().decode('utf-8'))
    except urllib.error.HTTPError as exc:
        raise ArtifactError(f'failed to query {meta_url}: HTTP {exc.code}') from exc
    except urllib.error.URLError as exc:
        raise ArtifactError(f'failed to query {meta_url}: {exc.reason}') from exc
    matches = [item for item in (meta.get('assets') or ()) if item.get('name') == asset_name and item.get('url')]
    if not matches:
        raise ArtifactError(f'release {repo}@{tag} has no asset named {asset_name}')
    try:
        _download_stream(matches[0]['url'], dest,
                         headers={'Authorization': f'Bearer {token}', 'Accept': 'application/octet-stream'})
    except urllib.error.HTTPError as exc:
        raise ArtifactError(f'failed to download {asset_name} from {repo}@{tag}: HTTP {exc.code}') from exc
    except urllib.error.URLError as exc:
        raise ArtifactError(f'failed to download {asset_name} from {repo}@{tag}: {exc.reason}') from exc


def fetch(relative, pin):
    """A local path to the archive `relative`, checked against any pinned sha256."""
    asset_name = Path(relative).name
    if os.environ.get('MIBOT_RUA_ARTIFACTS_DIR'):
        root = Path(os.environ['MIBOT_RUA_ARTIFACTS_DIR']).expanduser()
        path = root / relative
        if not path.is_file() and (root / asset_name).is_file():
            path = root / asset_name
    else:
        info = release().get('release') or {}
        repo, tag = info.get('repo'), info.get('tag')
        if not isinstance(repo, str) or not REPO_SLUG.fullmatch(repo):
            raise ArtifactError(f'release.json names an invalid GitHub repository {repo!r} (release.repo)')
        if not isinstance(tag, str) or '..' in tag or not RELEASE_TAG.fullmatch(tag):
            raise ArtifactError(f'release.json pins no release tag of {repo} (release.tag); '
                                'pass --tag when exporting the policy, or set MIBOT_RUA_ARTIFACTS_DIR')
        path = CHECKPOINTS / '.cache' / repo.replace('/', '__') / tag / asset_name
        expected = pin.get('sha256')
        cached_ok = path.is_file() and path.stat().st_size > 0 and (not expected or sha256_file(path) == expected)
        if not cached_ok:
            print(f'[artifacts] downloading {asset_name} from {repo} release {tag}', flush=True)
            _download_github_asset(repo, tag, asset_name, path)
    if not path.is_file():
        raise ArtifactError(f'{path} is not a file')
    if pin.get('sha256'):
        digest = sha256_file(path)
        if digest != pin['sha256']:
            raise ArtifactError(f'{relative}: sha256 {digest} does not match the pinned {pin["sha256"]}')
    return path


def unpack(archive, target, verify):
    """Unpack an archive into `target` (read-only), through a staging folder; `verify(folder)` raises on
    content that does not match its own manifest. An existing valid target is kept."""
    target = Path(target)
    if target.exists():
        try:
            verify(target)
            print(f'[artifacts] {target} is already installed and verified')
            return target
        except Exception as exc:
            print(f'[artifacts] replacing {target}: {exc}')
            remove(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.staging-', dir=target.parent))
    try:
        with tarfile.open(archive, 'r:gz') as bundle:
            for member in bundle.getmembers():
                name = Path(member.name)
                if name.is_absolute() or '..' in name.parts or not (member.isfile() or member.isdir()):
                    raise ArtifactError(f'{archive}: unsafe member {member.name}')
            try:
                bundle.extractall(staging, filter='data')
            except TypeError:  # Python without extraction filters; members were checked above
                bundle.extractall(staging)
        verify(staging)
        make_read_only(staging)
        os.replace(staging, target)
    except BaseException:
        remove(staging)
        raise
    return target


def make_read_only(folder):
    for path in sorted(Path(folder).rglob('*'), reverse=True):
        if path.is_symlink():
            continue
        path.chmod(0o555 if path.is_dir() else 0o444)
    Path(folder).chmod(0o555)


def remove(path):
    path = Path(path)
    if path.is_symlink() or path.is_file():
        path.unlink()
        return
    if not path.exists():
        return
    for item in [path, *path.rglob('*')]:
        if not item.is_symlink():
            item.chmod(0o755 if item.is_dir() else 0o644)
    shutil.rmtree(path)


# ------------------------------------------------------------------ runtime

def verify_runtime(folder):
    """Every file of the runtime against its EXPORT.json (deploy.py's runtime refuses to run otherwise too)."""
    folder = Path(folder)
    record = json.loads((folder / 'EXPORT.json').read_text())
    for relative, digest in record['files'].items():
        if sha256_file(folder / relative) != digest:
            raise ArtifactError(f'runtime file {relative} does not match EXPORT.json')
    extra = sorted(path.relative_to(folder).as_posix() for path in folder.rglob('*')
                   if (path.is_file() or path.is_symlink()) and '__pycache__' not in path.parts
                   and path.relative_to(folder).as_posix() not in record['files'] and path.name != 'EXPORT.json')
    if extra:
        raise ArtifactError('runtime/ holds files outside EXPORT.json: ' + ', '.join(extra[:5]))
    if not (folder / 'mibot_rua' / 'submission.py').is_file():
        raise ArtifactError(f'{folder} holds no mibot_rua/submission.py')
    return record


def resolve_runtime():
    if os.environ.get('MIBOT_RUA_HARNESS'):
        folder = Path(os.environ['MIBOT_RUA_HARNESS']).expanduser()
        if not (folder / 'mibot_rua' / 'submission.py').is_file():
            raise ArtifactError(f'MIBOT_RUA_HARNESS={folder} holds no mibot_rua/submission.py')
        return folder
    if not (RUNTIME / 'EXPORT.json').is_file():
        raise ArtifactError(f'{RUNTIME} holds no EXPORT.json')
    record = verify_runtime(RUNTIME)
    print(f"[artifacts] harness runtime {str(record.get('commit'))[:12]} ({len(record['files'])} files) verified")
    return RUNTIME


# ------------------------------------------------------------------ knowledge

def verify_snapshot(folder, pin=None):
    """Every file of a knowledge snapshot against its manifest.json (and no other file), and the snapshot ID
    against the pin."""
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    for relative, digest in manifest['files'].items():
        if sha256_file(folder / relative) != digest:
            raise ArtifactError(f"snapshot {manifest['id']}: {relative} was modified")
    extra = sorted({path.relative_to(folder).as_posix() for path in folder.rglob('*')
                    if path.is_file() or path.is_symlink()} - set(manifest['files']) - {'manifest.json'})
    if extra:
        raise ArtifactError(f"snapshot {manifest['id']} holds files outside its manifest: " + ', '.join(extra[:5]))
    if pin is not None and pin.get('snapshot_id') and manifest['id'] != pin['snapshot_id']:
        raise ArtifactError(f"snapshot {manifest['id']} is not the pinned {pin['snapshot_id']}")
    return manifest


def knowledge_dir(ckpt, seed, env_cfg='arx_x5', action_type='joint', bench='RoboDojo'):
    return CHECKPOINTS / f'{bench}-{ckpt}-{env_cfg}-{action_type}-{seed}'


def knowledge_store(ckpt):
    """The one folder of a knowledge release. It names no seed: the agent is shown paths inside it."""
    return CHECKPOINTS / f'mibot-rua-knowledge-{ckpt}'


# The tasks its pin lists (those with no snapshot of their own) read this one: shared skills and tools.
GENERAL = 'general'


def install_knowledge(ckpt, seeds, tasks=None):
    pins = release().get('knowledge') or {}
    if pins.get('ckpt_name') != ckpt:
        raise ArtifactError(f"release.json pins knowledge release {pins.get('ckpt_name')!r}, not {ckpt!r}")
    entries, general = pins.get('tasks') or {}, pins.get('general')
    requested = sorted(entries) if not tasks else sorted({t[:-len(STANDARD_VARIANT_SUFFIX)] if
                                                         t.endswith(STANDARD_VARIANT_SUFFIX) else t for t in tasks})
    missing = [task for task in requested if task not in entries]
    readers = set((general or {}).get('tasks') or ())
    unknown = [task for task in missing if task not in readers]
    if unknown or not requested:
        raise ArtifactError('release.json pins no snapshot for ' + (', '.join(unknown) or 'any task'))
    wanted = [task for task in requested if task in entries]
    store = knowledge_store(ckpt)
    store.mkdir(parents=True, exist_ok=True)
    for task in wanted:
        pin = entries[task]
        archive = fetch(pin['archive'], pin)
        unpack(archive, store / task, lambda folder, pin=pin: verify_snapshot(folder, pin))
        print(f"[artifacts] {task}: snapshot {pin.get('snapshot_id', 'ok')} verified")
    if general and (missing or not tasks):
        archive = fetch(general['archive'], general)
        unpack(archive, store / GENERAL, lambda folder: verify_snapshot(folder, general))
        print(f"[artifacts] general knowledge: snapshot {general.get('snapshot_id', 'ok')} verified"
              + (f" (for {', '.join(missing)})" if missing else ''))
    # Knowledge does not depend on the evaluation seed: each seed's checkpoint folder (XPolicyLab's layout) links to
    # the one seed-free folder, and the harness resolves the link, so no path the agent sees names the seed.
    for seed in seeds:
        link = knowledge_dir(ckpt, seed)
        if link.is_symlink():
            link.unlink()
        elif link.exists():
            raise ArtifactError(f'{link} exists and is not a link to {store.name}')
        link.symlink_to(store.name)
    print(f'[artifacts] knowledge {ckpt}: {len(wanted)} task(s)' + (' and the general knowledge' if general and
                                                                    (missing or not tasks) else '')
          + f' in {store}, linked for seeds ' + ', '.join(map(str, seeds)))
    return store


# ------------------------------------------------------------------ checks

def check_deps(install=False):
    missing = []
    for module, package, spec in DEPENDENCIES:
        try:
            loaded = importlib.import_module(module)
            print(f"[artifacts] {package} {getattr(loaded, '__version__', '?')}")
        except ImportError:
            missing.append(package + spec)
    if missing and install:
        subprocess.run([sys.executable, '-m', 'pip', 'install', *missing], check=True)
        return check_deps(False)
    if missing:
        raise ArtifactError('missing in ' + sys.executable + ': ' + ', '.join(missing) +
                            ' (bash install.sh --install-deps ' + sys.executable + ')')


def check_model_env():
    import yaml
    config = yaml.safe_load((POLICY_DIR / 'deploy.yml').read_text()) or {}
    key_env = (config.get('model_settings') or {}).get('api_key_env') or 'MIBOT_RUA_API_KEY'
    missing = [name for name in ('MIBOT_RUA_BASE_URL', key_env) if not os.environ.get(name)]
    if missing:
        raise ArtifactError('set ' + ' and '.join(missing) + ' (README, Evaluation)')
    print(f'[artifacts] MIBOT_RUA_BASE_URL and {key_env} are set')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    sub = parser.add_subparsers(dest='command', required=True)
    deps = sub.add_parser('deps')
    deps.add_argument('--install', action='store_true')
    knowledge = sub.add_parser('knowledge')
    knowledge.add_argument('--ckpt', required=True)
    knowledge.add_argument('--seeds', default='1')
    knowledge.add_argument('--tasks')
    check = sub.add_parser('check')
    check.add_argument('--model-env', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'deps':
            check_deps(args.install)
        elif args.command == 'knowledge':
            seeds = [int(seed) for seed in args.seeds.split(',') if seed.strip()]
            install_knowledge(args.ckpt, seeds, args.tasks.split(',') if args.tasks else None)
        else:
            check_deps(False)
            print(f'[artifacts] harness runtime: {resolve_runtime()}')
            if args.model_env:
                check_model_env()
    except (ArtifactError, OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f'[artifacts][ERROR] {type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
