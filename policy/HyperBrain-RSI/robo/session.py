import contextlib
import importlib
import inspect
import io
import json
import keyword
import linecache
import os
import shutil
import site
import socket
import stat
import sys
import tempfile
import traceback
import types

from robo.client import Robo

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TOOLS_BASE = os.path.realpath(os.environ.get("HPP_OVERLAY") or REPO)
SYSTEM_READ = ("/dev/null", "/dev/urandom", "/proc/self", "/proc/cpuinfo", "/sys/devices/system/cpu",
               "/etc/localtime", "/usr/share/zoneinfo")
WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
PROCESS_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                  "os.forkpty", "pty.spawn")
REFUSED_EVENTS = ("cpython.remove_audit_hook", "gc.get_objects", "gc.get_referrers", "gc.get_referents",
                  "sqlite3.enable_load_extension", "sqlite3.load_extension", "socket.sethostname",
                  "os.chdir", "os.fchdir", "os.fwalk")
CHANGE_EVENTS = {"os.mkdir": ((0, 2),), "os.rmdir": ((0, 1),), "os.remove": ((0, 1),), "os.symlink": ((1, 2),),
                 "os.rename": ((0, 2), (1, 3)), "os.link": ((0, 2), (1, 3)), "os.truncate": ((0, None),),
                 "os.chmod": ((0, 2),), "os.chown": ((0, 3),), "os.utime": ((0, 3),), "os.chflags": ((0, None),),
                 "os.setxattr": ((0, None),), "os.removexattr": ((0, None),)}
LIST_EVENTS = ("os.listdir", "os.scandir", "os.getxattr", "os.listxattr")
NAME_EVENTS = ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr")
PEER_EVENTS = ("socket.connect", "socket.sendto", "socket.sendmsg")


def install_guard(work, robo_url):
    import _socket
    import ctypes  # noqa: F401
    import fcntl
    from urllib.parse import urlsplit

    run_dir = os.environ.get("HPP_RUN_DIR") or os.path.dirname(os.path.dirname(work))
    in_repo = lambda p: p == REPO or p.startswith(REPO + os.sep)
    reads = [sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, *site.getsitepackages(),
             *(p for p in sys.path if p and isinstance(p, str)), *filter(None, [sys.pycache_prefix]), work, *SYSTEM_READ]
    reads = [r for r in map(os.path.realpath, reads) if r != os.sep and not in_repo(r)]
    reads = [r for r in reads if r != TOOLS_BASE]
    task = os.environ.get("HPP_TASK", "")
    tool_dir = os.path.join(TOOLS_BASE, "tools")
    tool_roots = [os.path.join(tool_dir, "common")]
    if task.isidentifier() and not keyword.iskeyword(task):
        tool_roots.append(os.path.join(tool_dir, task))
    read_roots = tuple({*reads, os.path.join(REPO, "robo"), *tool_roots,
                        os.path.realpath(os.path.join(run_dir, "obs"))})
    tool_package = (tool_dir, os.path.join(tool_dir, "__init__.py"))
    write_roots = (os.path.realpath(work), os.path.realpath(os.devnull))
    url = urlsplit(robo_url)
    robo_host, robo_port = (url.hostname or "").lower(), url.port or 80
    lookup_hosts = frozenset({"127.0.0.1", "localhost", robo_host})
    peer_hosts = frozenset({robo_host, "127.0.0.1", "::1"} if robo_host == "localhost" else {robo_host})
    family_of = _socket.socket.__dict__["family"].__get__
    realpath, fspath, fsdecode, isabs, join, sep = (os.path.realpath, os.fspath, os.fsdecode, os.path.isabs,
                                                    os.path.join, os.sep)
    pid = os.getpid()
    violations = [0]
    tempfile_openers = (tempfile.NamedTemporaryFile.__code__, tempfile.TemporaryFile.__code__)
    tmpfile_openers = tuple(c for c in tempfile.TemporaryFile.__code__.co_consts if isinstance(c, types.CodeType))
    o_tmpfile = getattr(os, "O_TMPFILE", 0)
    rmtree_fd_locals = ({"rmtree": "dir_fd", "_rmtree_safe_fd": "topfd"} if sys.version_info < (3, 12)
                        else {"_rmtree_safe_fd": "dirfd", "_rmtree_safe_fd_step": "dirfd"})
    rmtree_openers = {fn.__code__: local for name, local in rmtree_fd_locals.items()
                      if (fn := getattr(shutil, name, None)) is not None}
    getframe = sys._getframe

    def host(name):
        return (name.decode("ascii", "replace") if isinstance(name, (bytes, bytearray)) else str(name)).lower()

    def fd_dir(fd):
        if hasattr(fcntl, "F_GETPATH"):
            return fsdecode(fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024)).split(b"\0", 1)[0])
        return os.readlink(f"/proc/self/fd/{fd}")

    def check_path(path, write, dir_fd=None):
        if path is None:
            return None
        if isinstance(path, int):
            return f"{'writing' if write else 'reading'} descriptor {path}"
        given = fsdecode(fspath(path))
        full = join(fd_dir(dir_fd), given) if dir_fd is not None and dir_fd >= 0 and not isabs(given) else given
        real = realpath(full)
        lexical = os.path.abspath(full)
        if not write and (real == tool_dir or real.startswith(tool_dir + sep)
                          or lexical == tool_dir or lexical.startswith(tool_dir + sep)):
            if real in tool_package or any(real == root or real.startswith(root + sep) for root in tool_roots):
                return None
            return f"reading {given}" + ("" if real == given else f" (= {real})")
        if any(real == root or real.startswith(root + sep) for root in (write_roots if write else read_roots)):
            return None
        return f"{'writing' if write else 'reading'} {given}" + ("" if real == given else f" (= {real})")

    def on_open(event, args):
        path, mode, flags = args
        write = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool((flags or 0) & WRITE_FLAGS)
        caller = getframe(2)
        cleanup = caller.f_code in rmtree_openers
        dir_fd = caller.f_locals.get(rmtree_openers[caller.f_code]) if cleanup else None
        tmpfile = bool(o_tmpfile) and caller.f_code in tmpfile_openers and ((flags or 0) & o_tmpfile) == o_tmpfile
        problem = None if isinstance(path, int) else check_path(path, write or cleanup, dir_fd)
        if problem:
            return problem
        if (mode is None and not cleanup and not tmpfile and not isinstance(path, int)
                and not isabs(fsdecode(fspath(path)))):
            return f"opening relative descriptor path {path!r}"
        try:
            info = os.fstat(path) if isinstance(path, int) else os.stat(path, dir_fd=dir_fd)
        except (FileNotFoundError, NotADirectoryError):
            pass
        else:
            if stat.S_ISDIR(info.st_mode):
                if cleanup:
                    return None
                if write and (caller.f_code in tempfile_openers or tmpfile):
                    return None
                return f"opening directory {path!r}"
        return None

    def on_change(event, args):
        for i, j in CHANGE_EVENTS[event]:
            problem = check_path(args[i], True, None if j is None else args[j])
            if problem:
                return problem
        return None

    def on_list(event, args):
        path = "." if args[0] is None else args[0]
        if isinstance(path, int):
            if event == "os.scandir" and getframe(2).f_code in rmtree_openers:
                return check_path(fd_dir(path), True)
            return f"{event} with descriptor {path}"
        if realpath(fsdecode(fspath(path))) == REPO:
            return None
        return check_path(path, False)

    def on_sqlite(event, args):
        database = fsdecode(fspath(args[0]))
        if database in ("", ":memory:"):
            return None
        return f"sqlite3 URI {database}" if database.startswith("file:") else check_path(database, True)

    def on_peer(event, args):
        sock, address = args[0], args[1]
        family = family_of(sock)
        if family == socket.AF_UNIX:
            return f"sending to Unix socket {address!r}" if event != "socket.connect" else f"connecting to Unix socket {address!r}"
        if address is None:
            return None
        if (family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple) and len(address) >= 2
                and host(address[0]) in peer_hosts and address[1] == robo_port):
            return None
        return f"sending to {address!r}" if event != "socket.connect" else f"connecting to {address!r}"

    def on_bind(event, args):
        sock, address = args[0], args[1]
        if family_of(sock) != socket.AF_UNIX:
            return f"binding to {address!r}"
        if isinstance(address, (str, bytes, bytearray)) and address[:1] in ("\0", b"\0"):
            return None
        return check_path(address, True)

    def on_name(event, args):
        name = args[0][0] if event == "socket.getnameinfo" else args[0]
        return None if name is None or host(name) in lookup_hosts else f"looking up {host(name)}"

    def on_kill(event, args):
        return None if event == "os.kill" and args[0] == pid else f"sending a signal to process {args[0]}"

    def refuse(event, args):
        return f"starting a process ({event})" if event in PROCESS_EVENTS else event

    handlers = {"open": on_open, "sqlite3.connect": on_sqlite, "socket.bind": on_bind,
                "socket.getnameinfo": on_name, "os.kill": on_kill, "os.killpg": on_kill}
    handlers.update(dict.fromkeys(CHANGE_EVENTS, on_change))
    handlers.update(dict.fromkeys(LIST_EVENTS, on_list))
    handlers.update(dict.fromkeys(NAME_EVENTS, on_name))
    handlers.update(dict.fromkeys(PEER_EVENTS, on_peer))
    handlers.update(dict.fromkeys(PROCESS_EVENTS + REFUSED_EVENTS, refuse))

    def hook(event, args):
        handler = handlers.get(event)
        if handler is None:
            if not event.startswith("ctypes."):
                return
            handler = refuse
        try:
            problem = handler(event, args)
        except Exception:
            problem = event
        if problem:
            violations[0] += 1
            raise PermissionError(f"robo session: {problem} is not allowed")

    sys.addaudithook(hook)
    return violations


def unix_call(method, path):
    folder, name = os.path.split(os.path.abspath(path))
    cwd = os.getcwd()
    os.chdir(folder)
    try:
        method(name)
    finally:
        os.chdir(cwd)


def read_all(conn):
    chunks = []
    while chunk := conn.recv(65536):
        chunks.append(chunk)
    return b"".join(chunks)


def load_tools(task):
    found = {}
    for pkg in ("common", task):
        folder = os.path.join(TOOLS_BASE, "tools", pkg)
        if not pkg.isidentifier() or keyword.iskeyword(pkg) or not os.path.isdir(folder):
            continue
        for stem in sorted(f[:-3] for f in os.listdir(folder) if f.endswith(".py")):
            if stem.startswith("_") and stem != "__init__":
                continue
            name = f"tools.{pkg}" if stem == "__init__" else f"tools.{pkg}.{stem}"
            try:
                module = importlib.import_module(name)
            except Exception:
                traceback.print_exc()
                continue
            found.update({k: v for k, v in vars(module).items()
                          if not k.startswith("_") and inspect.isfunction(v) and v.__module__ == name})
    return found


def run(code, n, env):
    filename = f"<exec {n}>"
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    out, err, error = io.StringIO(), io.StringIO(), None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            exec(compile(code, filename, "exec"), env)
        except BaseException:
            error = traceback.format_exc()
    return out.getvalue(), err.getvalue(), error


def main():
    if len(sys.argv) != 2:
        print("usage: python -m robo.session SOCKET_PATH", file=sys.stderr)
        sys.exit(2)
    path = sys.argv[1]
    work = os.getcwd()
    if TOOLS_BASE != REPO:
        sys.path.insert(0, TOOLS_BASE)
    robo = Robo()
    env = {"__name__": "__main__", "robo": robo}
    with contextlib.suppress(FileNotFoundError):
        os.unlink(path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    unix_call(server.bind, path)
    server.listen()
    sys.dont_write_bytecode = True
    violations = install_guard(work, robo._url)
    env.update(load_tools(os.environ.get("HPP_TASK", "")))
    n = 0
    while True:
        conn, _ = server.accept()
        record = None
        with conn:
            try:
                request = json.loads(read_all(conn))
                code, name = request["code"], request.get("name", "")
            except Exception:
                reply = {"ok": False, "exec": None, "stdout": "", "stderr": "",
                         "error": "bad request: " + traceback.format_exc(), "images": []}
            else:
                n += 1
                robo._take_images()
                stdout, stderr, error = run(code, n, env)
                images = robo._take_images()
                reply = {"ok": error is None, "exec": n, "stdout": stdout, "stderr": stderr, "error": error,
                         "images": images}
                record = {"n": n, "name": name, "code": code, "stdout": stdout, "stderr": stderr, "error": error,
                          "images": images, "violations": violations[0]}
            reply["violations"] = violations[0]
            with contextlib.suppress(Exception):
                reply.update(robo._peek())
            with contextlib.suppress(OSError):
                conn.sendall(json.dumps(reply).encode())
        if record is not None:
            with contextlib.suppress(Exception):
                robo._log(record)


if __name__ == "__main__":
    main()
