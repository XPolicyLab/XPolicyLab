"""Confine the Codex app-server and its descendants before exec (Linux Landlock)."""

import argparse
import ctypes
import errno
import json
import os
from pathlib import Path
import stat
import struct
import sys


_libc = ctypes.CDLL(None, use_errno=True)
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446
_VERSION = 1
_PATH_BENEATH, _NET_PORT = 1, 2
_PR_SET_NO_NEW_PRIVS = 38

FS_EXEC, FS_WRITE_FILE, FS_READ_FILE, FS_READ_DIR = 1, 2, 4, 8
FS_REFER, FS_TRUNCATE = 1 << 13, 1 << 14
FILE_MASK = FS_EXEC | FS_READ_FILE | FS_WRITE_FILE | FS_TRUNCATE
NET_BIND_TCP, NET_CONNECT_TCP = 1, 2


def _check(result: int) -> int:
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return result


def abi_version() -> int:
    """Return zero only when Landlock is unavailable."""
    if sys.platform != "linux":
        return 0
    version = _libc.syscall(_CREATE_RULESET, None, 0, _VERSION)
    if version < 0 and ctypes.get_errno() in (errno.ENOSYS, errno.EOPNOTSUPP):
        return 0
    return _check(version)


def _add_paths(fd: int, policy: dict, handled: int) -> None:
    read = FS_READ_FILE | FS_READ_DIR
    paths = {}
    for group, rights in (("read_exec", read | FS_EXEC), ("read_only", read), ("rw", handled & ~FS_EXEC)):
        for raw in policy.get(group, ()):
            path = Path(os.path.realpath(raw))
            if path.exists():
                paths[path] = paths.get(path, 0) | rights

    # Grants accumulate across ancestors. A narrower rule cannot revoke execution.
    executable = {path for path, rights in paths.items() if rights & FS_EXEC}
    for path, rights in paths.items():
        if rights & FS_WRITE_FILE and any(path.is_relative_to(p) or p.is_relative_to(path) for p in executable):
            raise OSError(errno.EINVAL, "Writable and executable Landlock roots overlap", str(path))
        parent = os.open(path, os.O_PATH | os.O_CLOEXEC)
        try:
            if not stat.S_ISDIR(os.fstat(parent).st_mode):
                rights &= FILE_MASK
            # struct landlock_path_beneath_attr is packed, even on 64-bit Linux.
            _check(_libc.syscall(_ADD_RULE, fd, _PATH_BENEATH, struct.pack("=Qi", rights, parent), 0))
        finally:
            os.close(parent)


def _restrict(policy: dict, abi: int) -> None:
    # ABI 1 covers bits 0..12 (through MAKE_SYM). Leave IOCTL_DEV unhandled.
    handled = (1 << 13) - 1
    if abi >= 2:
        handled |= FS_REFER
    if abi >= 3:
        handled |= FS_TRUNCATE
    ruleset = struct.pack("=Q", handled)
    if abi >= 4:
        ruleset += struct.pack("=Q", NET_BIND_TCP | NET_CONNECT_TCP)
    fd = _check(_libc.syscall(_CREATE_RULESET, ruleset, len(ruleset), 0))
    try:
        _add_paths(fd, policy, handled)
        if abi >= 4:
            for port in set(policy.get("tcp_connect_ports", ())):
                if not isinstance(port, int) or not 1 <= port <= 65535:
                    raise OSError(errno.EINVAL, "Invalid Landlock TCP port")
                rule = struct.pack("=QQ", NET_CONNECT_TCP, port)
                _check(_libc.syscall(_ADD_RULE, fd, _NET_PORT, rule, 0))
        _check(_libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0))
        _check(_libc.syscall(_RESTRICT_SELF, fd, 0))
    finally:
        os.close(fd)


def apply_landlock(policy: dict) -> int:
    """Install the calling thread's inherited rules and return the enforced ABI."""
    try:
        abi = abi_version()
        if abi:
            _restrict(policy, abi)
            return abi
        print("TwinRUA: Landlock unavailable (ABI 0), launching Codex without OS confinement.", file=sys.stderr)
    except OSError as exc:
        if os.environ.get("TWIN_RUA_LANDLOCK_OPTIONAL") != "1":
            raise
        print(f"TwinRUA: optional Landlock setup failed ({exc}), launching unconfined.", file=sys.stderr)
    return 0


def build_launch_args(python_exe, policy, codex_cmd, unset_env=()) -> tuple[str, ...]:
    # -P keeps the writable working directory off the launcher's import path.
    return (
        str(python_exe), "-P", "-m", "twin_rua.agents.codex.landlock_exec",
        *(arg for key in unset_env for arg in ("--unset", key)),
        "--policy-json", json.dumps(policy, default=os.fspath), "--", *map(str, codex_cmd),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unset", action="append", default=[])
    parser.add_argument("--policy-json", required=True, type=json.loads)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if len(args.command) < 2 or args.command[0] != "--":
        parser.error("expected -- COMMAND [ARG ...]")
    for key in args.unset:
        os.environ.pop(key, None)
    apply_landlock(args.policy_json)
    os.execvp(args.command[1], args.command[1:])


if __name__ == "__main__":
    main()
