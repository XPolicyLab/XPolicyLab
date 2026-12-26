#!/bin/bash
# Print a free TCP port that no other evaluation on this machine has been given.
# A policy server opens its port only after it has loaded its model. Until then
# the port looks free, and an evaluation that starts meanwhile could get it too.
set -e

FREE_PORT=$(python3 - <<'PY'
import fcntl
import os
import socket
import time

# Holds an empty file for each port given out. In /tmp and not in $TMPDIR, which
# can differ between the evaluations.
FOLDER = "/tmp/xpolicylab_ports"
# Longer than any eval.sh waits for its server. By then the port is in use, or
# the evaluation has ended.
KEPT_S = 2 * 3600

os.umask(0)  # evaluations of other users write there too
try:
    os.mkdir(FOLDER, 0o777)
except FileExistsError:
    pass
folder = os.open(FOLDER, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
fcntl.flock(folder, fcntl.LOCK_EX)  # one at a time, until this process ends
for name in os.listdir(folder):
    if name.isdigit() and time.time() - os.stat(name, dir_fd=folder).st_mtime > KEPT_S:
        os.unlink(name, dir_fd=folder)

tried = []  # stay bound, so that the system offers another port each time
while True:
    tried.append(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    tried[-1].bind(("", 0))
    port = tried[-1].getsockname()[1]
    try:
        os.close(os.open(str(port), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666, dir_fd=folder))
    except FileExistsError:
        continue
    print(port)
    break
PY
)

echo -e "\033[33m[INFO] Using socket port: ${FREE_PORT}\033[0m" >&2
echo "${FREE_PORT}"
