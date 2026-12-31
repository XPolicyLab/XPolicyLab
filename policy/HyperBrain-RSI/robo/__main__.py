import json
import os
import socket
import subprocess
import sys
import time

from robo.session import read_all, unix_call

USAGE = "usage: robo exec FILE|-   (FILE holds Python code; - reads it from stdin)"
START_WAIT_S = 15.0


def connect(path):
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        unix_call(sock.connect, path)
    except OSError:
        sock.close()
        return None
    return sock


def start_session(path):
    with open(path + ".log", "ab") as log:
        proc = subprocess.Popen([sys.executable, "-m", "robo.session", path],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log)
    deadline = time.monotonic() + START_WAIT_S
    while time.monotonic() < deadline:
        sock = connect(path)
        if sock is not None:
            return sock
        if proc.poll() is not None:
            break
        time.sleep(0.1)
    return None


def failure(message):
    return {"ok": False, "exec": None, "stdout": "", "stderr": "", "error": message}


def main(argv):
    if len(argv) != 2 or argv[0] != "exec":
        print(USAGE, file=sys.stderr)
        return 2
    source = argv[1]
    try:
        if source == "-":
            code = sys.stdin.read()
        else:
            with open(source, encoding="utf-8") as f:
                code = f.read()
    except OSError as exc:
        print(f"robo: cannot read {source}: {exc}", file=sys.stderr)
        return 2
    path = os.environ.get("ROBO_SESSION", "/tmp/robo-session.sock")
    try:
        sock = connect(path) or start_session(path)
    except OSError as exc:
        sock, reply = None, failure(f"could not start the robo session: {exc}")
    else:
        reply = failure(f"the robo session did not start within {START_WAIT_S:.0f} s; see {path}.log")
    if sock is not None:
        try:
            with sock:
                sock.sendall(json.dumps({"code": code, "name": "<stdin>" if source == "-" else source}).encode())
                sock.shutdown(socket.SHUT_WR)
                reply = json.loads(read_all(sock))
        except (OSError, ValueError) as exc:
            reply = failure(f"the robo session closed without a reply ({exc}); see {path}.log")
    print(json.dumps(reply), flush=True)
    return 0 if reply.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
