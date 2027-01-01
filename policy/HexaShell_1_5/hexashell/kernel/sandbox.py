"""Confinement of the worker process that runs the cells.

Three layers, put on before the process starts any thread (a lock holds for the thread that puts it on and for
those it starts later, not for its older ones):

* Landlock (Linux 5.13 and later, unprivileged): the process gives up file access outside a short list of read-only
  trees (the Python installation, this package, system libraries) and its own workspace (read and write).  This is the
  real boundary: the benchmark's files (layouts, task code) are out of reach whatever the cell does.
* seccomp: no sockets (Landlock blocks TCP on newer kernels only, and nowhere a connect to a Unix socket: Docker's
  would hand out the machine), no new programs or processes, no signals to, tracing or limiting of other processes,
  and none of the changes to files that Landlock lets pass (modes, owners, times, cutting them short).
* Python level: the cell's builtins carry an ``__import__`` that only admits a list of modules, and an ``open`` limited
  to the workspace.  These give clear error messages; they are not the boundary.

What stays possible: asking whether a path exists and how big it is, filling the disk through the workspace, and using
the processor for as long as the watchdogs of :mod:`.host` allow.
"""

from __future__ import annotations

import builtins
import ctypes
import os
import platform
from pathlib import Path

_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER = 22, 2


def confine(read_only: list[str], read_write: list[str]) -> tuple[bool, str]:
    """Put on both locks: whether they are in place (an old kernel or another processor may lack one), and a line on
    what was done.  Raises when the process has other threads already: the locks would not hold for them."""
    threads = len(os.listdir("/proc/self/task"))
    if threads != 1:
        raise RuntimeError(f"{threads} threads run already: the locks would hold for one of them only")
    files, files_note = landlock(read_only, read_write)
    calls, calls_note = seccomp()
    return files and calls, f"{files_note}; {calls_note}"


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


# -- Landlock ----------------------------------------------------------------------------------------
_CREATE_RULESET, _ADD_RULE, _RESTRICT_SELF = 444, 445, 446  # the same numbers on every machine
_CREATE_RULESET_VERSION = 1
_RULE_PATH_BENEATH = 1

FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13  # ABI 2
FS_TRUNCATE = 1 << 14  # ABI 3
NET_BIND_TCP = 1 << 0  # ABI 4
NET_CONNECT_TCP = 1 << 1

_FS_ALL = (1 << 13) - 1
_READ = FS_EXECUTE | FS_READ_FILE | FS_READ_DIR
_WRITE = (_READ | FS_WRITE_FILE | FS_REMOVE_DIR | FS_REMOVE_FILE | FS_MAKE_DIR | FS_MAKE_REG | FS_MAKE_SYM | FS_REFER
          | FS_TRUNCATE)
_FILE_ONLY = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def landlock(read_only: list[str], read_write: list[str]) -> tuple[bool, str]:
    """Limit this thread, and those it starts, to these files: whether that is in place, and a line on it."""
    libc = _libc()
    abi = libc.syscall(_CREATE_RULESET, None, ctypes.c_size_t(0), ctypes.c_uint32(_CREATE_RULESET_VERSION))
    if abi < 1:
        return False, "Landlock: not available on this kernel (it takes Linux 5.13 or later, with Landlock among its LSMs)"
    handled = _FS_ALL | (FS_REFER if abi >= 2 else 0) | (FS_TRUNCATE if abi >= 3 else 0)
    net = NET_BIND_TCP | NET_CONNECT_TCP if abi >= 4 else 0
    attr = _RulesetAttr(handled, net)
    size = ctypes.sizeof(_RulesetAttr) if abi >= 4 else 8
    ruleset = libc.syscall(_CREATE_RULESET, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if ruleset < 0:
        return False, f"Landlock: create_ruleset failed (errno {ctypes.get_errno()})"
    trees = 0
    try:
        for paths, access in ((read_only, _READ), (read_write, _WRITE)):
            for path in paths:
                if not os.path.exists(path):
                    continue
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    allowed = access if os.path.isdir(path) else access & _FILE_ONLY
                    rule = _PathBeneath(allowed & handled, fd)
                    if libc.syscall(_ADD_RULE, ctypes.c_int(ruleset), ctypes.c_int(_RULE_PATH_BENEATH),
                                    ctypes.byref(rule), ctypes.c_uint32(0)) == 0:
                        trees += 1
                finally:
                    os.close(fd)
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            return False, f"Landlock: no_new_privs failed (errno {ctypes.get_errno()})"
        if libc.syscall(_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0)) != 0:
            return False, f"Landlock: restrict_self failed (errno {ctypes.get_errno()})"
    finally:
        os.close(ruleset)
    return True, f"Landlock ABI {abi}: files limited to {trees} trees"


# -- seccomp (x86_64) ----------------------------------------------------------------------------------
_AUDIT_ARCH_X86_64 = 0xC000003E
_ALLOW, _ERRNO = 0x7FFF0000, 0x00050000
_EPERM, _ENOSYS = 1, 38
_CLONE_THREAD = 0x00010000

#: System calls that a cell has no use for, refused with EPERM whatever their arguments.
REFUSED = {
    # reaching other processes and machines; the pipe to the host is open already
    "socket": 41, "connect": 42, "accept": 43, "bind": 49, "listen": 50, "socketpair": 53, "accept4": 288,
    # programs and processes
    "fork": 57, "vfork": 58, "execve": 59, "execveat": 322,
    # signals to, looks into and limits on other processes
    "kill": 62, "ptrace": 101, "rt_sigqueueinfo": 129, "tkill": 200, "tgkill": 234, "rt_tgsigqueueinfo": 297,
    "process_vm_readv": 310, "process_vm_writev": 311, "kcmp": 312, "pidfd_send_signal": 424, "pidfd_open": 434,
    "pidfd_getfd": 438, "process_madvise": 440, "process_mrelease": 448, "setpriority": 141, "sched_setparam": 142,
    "sched_setscheduler": 144, "sched_setaffinity": 203, "ioprio_set": 251, "migrate_pages": 256, "move_pages": 279,
    "sched_setattr": 314,
    # memory, queues and semaphores shared by name with other processes, and files without a name
    "shmget": 29, "shmat": 30, "shmctl": 31, "semget": 64, "semop": 65, "semctl": 66, "msgget": 68, "msgsnd": 69,
    "msgrcv": 70, "msgctl": 71, "semtimedop": 220, "mq_open": 240, "mq_unlink": 241, "memfd_create": 319,
    "memfd_secret": 447,
    # changes to files that Landlock does not see: their modes, owners, attributes and times, cutting them short
    "truncate": 76, "chmod": 90, "fchmod": 91, "chown": 92, "fchown": 93, "lchown": 94, "utime": 132,
    "setxattr": 188, "lsetxattr": 189, "fsetxattr": 190, "removexattr": 197, "lremovexattr": 198, "fremovexattr": 199,
    "utimes": 235, "fchownat": 260, "futimesat": 261, "fchmodat": 268, "utimensat": 280, "fchmodat2": 452,
    # watching files, opening them by handle, special files
    "mknod": 133, "inotify_init": 253, "inotify_add_watch": 254, "mknodat": 259, "inotify_init1": 294,
    "fanotify_init": 300, "fanotify_mark": 301, "name_to_handle_at": 303, "open_by_handle_at": 304,
    # doors into the kernel: more of it to go wrong than a cell needs
    "syslog": 103, "modify_ldt": 154, "uselib": 134, "add_key": 248, "request_key": 249, "keyctl": 250,
    "perf_event_open": 298, "bpf": 321, "userfaultfd": 323, "io_uring_setup": 425, "io_uring_enter": 426,
    "io_uring_register": 427,
    # namespaces, mounts and what else only an administrator may do, should the host run as one
    "pivot_root": 155, "adjtimex": 159, "chroot": 161, "acct": 163, "settimeofday": 164, "mount": 165, "umount2": 166,
    "swapon": 167, "swapoff": 168, "reboot": 169, "sethostname": 170, "setdomainname": 171, "iopl": 172, "ioperm": 173,
    "init_module": 175, "delete_module": 176, "quotactl": 179, "clock_settime": 227, "kexec_load": 246, "unshare": 272,
    "clock_adjtime": 305, "setns": 308, "finit_module": 313, "kexec_file_load": 320, "open_tree": 428,
    "move_mount": 429, "fsopen": 430, "fsconfig": 431, "fsmount": 432, "fspick": 433, "mount_setattr": 442,
    "quotactl_fd": 443,
}
#: Answered "not implemented", so that the C library does it another way: these two take their flags from memory, where a
#: filter cannot read them; and every call newer than the ones looked at here.
_CLONE3, _OPENAT2, _NEWEST = 435, 437, 462
_OPEN, _IOCTL, _CLONE, _FCNTL, _OPENAT, _PRLIMIT64 = 2, 16, 56, 72, 257, 302
#: The requests that Python and the C library make of files: is it a terminal, its size, how much waits, (not)
#: blocking, (not) closing on exec.
_IOCTLS = (0x5401, 0x5413, 0x541B, 0x5421, 0x5450, 0x5451)
#: F_SETOWN, F_SETSIG, F_SETOWN_EX: whom a file sends signals to, which may be another process.
_FCNTLS = (8, 10, 15)


class _SockFilter(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint16), ("jt", ctypes.c_uint8), ("jf", ctypes.c_uint8), ("k", ctypes.c_uint32)]


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint16), ("filter", ctypes.POINTER(_SockFilter))]


def _program() -> list[tuple[int, int, int, int]]:
    load, both, equal, at_least, any_of, ret = 0x20, 0x54, 0x15, 0x35, 0x45, 0x06
    number, machine = 0, 4  # where seccomp_data has them; argument i (its lower half) is at 16 + 8 i
    refuse, unknown = _ERRNO | _EPERM, _ERRNO | _ENOSYS

    def call(nr: int, body: list) -> list:
        """What to do for one call; the body ends with an answer on every way through it."""
        return [(equal, 0, len(body), nr), *body]

    def arg(i: int) -> tuple:
        return load, 0, 0, 16 + 8 * i

    prog = [(load, 0, 0, machine), (equal, 1, 0, _AUDIT_ARCH_X86_64), (ret, 0, 0, refuse),  # i386 and others: nothing
            (load, 0, 0, number), (at_least, 0, 1, 0x40000000), (ret, 0, 0, refuse),  # the x32 numbers: nothing
            (at_least, 0, 1, _NEWEST + 1), (ret, 0, 0, unknown)]
    for nr in sorted(REFUSED.values()):
        prog += call(nr, [(ret, 0, 0, refuse)])
    for nr in (_CLONE3, _OPENAT2):
        prog += call(nr, [(ret, 0, 0, unknown)])
    # threads, but no processes
    prog += call(_CLONE, [arg(0), (any_of, 0, 1, _CLONE_THREAD), (ret, 0, 0, _ALLOW), (ret, 0, 0, refuse)])
    # its own limits only (pid 0: threads read the size of their stack so)
    prog += call(_PRLIMIT64, [arg(0), (equal, 0, 1, 0), (ret, 0, 0, _ALLOW), (ret, 0, 0, refuse)])
    n = len(_IOCTLS)
    prog += call(_IOCTL, [arg(1), *((equal, n - i, 0, k) for i, k in enumerate(_IOCTLS)), (ret, 0, 0, refuse),
                          (ret, 0, 0, _ALLOW)])
    n = len(_FCNTLS)
    prog += call(_FCNTL, [arg(1), *((equal, n - i, 0, k) for i, k in enumerate(_FCNTLS)), (ret, 0, 0, _ALLOW),
                          (ret, 0, 0, refuse)])
    # opening a file neither to read nor to write (access mode 3), or to read but cut short (O_TRUNC), is nothing that
    # an older Landlock asks about
    for nr, flags in ((_OPEN, arg(1)), (_OPENAT, arg(2))):
        prog += call(nr, [flags, (both, 0, 0, 0o3), (equal, 4, 0, 0o3), flags, (both, 0, 0, 0o1003), (equal, 1, 0, 0o1000),
                          (ret, 0, 0, _ALLOW), (ret, 0, 0, refuse)])
    return prog + [(ret, 0, 0, _ALLOW)]


def seccomp() -> tuple[bool, str]:
    """Filter the system calls of this thread and of those it starts: whether that is in place, and a line on it."""
    if platform.machine() != "x86_64":
        return False, f"seccomp: no filter for {platform.machine()} (x86_64 only)"
    libc = _libc()
    prog = _program()
    filters = (_SockFilter * len(prog))(*[_SockFilter(*ins) for ins in prog])
    fprog = _SockFprog(len(prog), filters)
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        return False, f"seccomp: no_new_privs failed (errno {ctypes.get_errno()})"
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0) != 0:
        return False, f"seccomp: filter refused (errno {ctypes.get_errno()})"
    return True, "seccomp: no sockets, programs, processes or signals"


# -- Python-level guards ---------------------------------------------------------------------------
ALLOWED_MODULES = frozenset({
    "numpy", "math", "cmath", "json", "re", "itertools", "functools", "collections", "statistics",
    "random", "dataclasses", "typing", "copy", "time", "heapq", "bisect", "operator", "string",
    "textwrap", "fractions", "decimal", "enum", "pprint", "cv2", "colorsys", "abc", "numbers",
    "contextlib", "datetime",
})


class SandboxError(ImportError):
    pass


def guarded_import(real_import):
    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        top = name.split(".")[0]
        if level != 0 or top not in ALLOWED_MODULES:
            raise SandboxError(
                f"import of '{name}' is not available in cells; available: "
                + ", ".join(sorted(ALLOWED_MODULES)))
        return real_import(name, globals, locals, fromlist, level)

    return _import


def guarded_open(workspace: Path, real_open):
    root = workspace.resolve()

    def _open(file, mode="r", *args, **kwargs):
        if isinstance(file, int):
            raise PermissionError("cells may open files only by name, inside the workspace")
        path = (root / os.fspath(file)).resolve()
        if path != root and root not in path.parents:
            raise PermissionError(f"cells may only open files inside the workspace ({root})")
        return real_open(path, mode, *args, **kwargs)

    return _open


def cell_builtins(workspace: Path) -> dict:
    out = dict(vars(builtins))
    out["__import__"] = guarded_import(builtins.__import__)
    out["open"] = guarded_open(workspace, builtins.open)
    for name in ("exit", "quit", "help", "breakpoint", "input", "copyright", "credits", "license"):
        out.pop(name, None)
    return out
