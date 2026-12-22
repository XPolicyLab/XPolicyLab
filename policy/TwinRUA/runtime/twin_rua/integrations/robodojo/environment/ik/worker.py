"""Process-local, length-prefixed IK RPC over a private inherited pipe."""
import atexit
from contextlib import contextmanager
from multiprocessing.connection import Connection, Pipe
import os
from pathlib import Path
import subprocess
import sys
from threading import RLock

import numpy as np

from .curobo import Candidate, gpu_solver


_workers = set()


@atexit.register
def _close_workers():
    for worker in _workers.copy():
        worker.close()


class GPUWorker:
    def __init__(self, python, assets):
        self.lock = RLock()
        self.pipe, child = Pipe()
        env = {k: v for k, v in os.environ.items() if not any(x in k.upper() for x in ("KEY", "TOKEN", "SECRET"))}
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
        with child:
            self.process = subprocess.Popen(
                [str(Path(python).expanduser()), "-B", "-m", "environment.ik.worker",
                 str(child.fileno()), str(assets)],
                pass_fds=(child.fileno(),), env=env, stdin=subprocess.DEVNULL,
            )
        _workers.add(self)
        try:
            self._receive()
        except Exception:
            self.close()
            raise

    def _receive(self):
        try:
            ok, value = self.pipe.recv()
        except EOFError as error:
            raise RuntimeError("TwinRUA cuRobo GPU worker exited") from error
        if not ok:
            raise RuntimeError(value)
        return value

    def _call(self, method, *args, **kwargs):
        with self.lock:
            self.pipe.send((method, args, kwargs))
            return self._receive()

    @contextmanager
    def session(self):
        with self.lock:
            yield self

    def solve(self, native_pose, current, robot_origin, *, seeds=32):
        rows = self._call("solve", np.asarray(native_pose).tolist(), np.asarray(current).tolist(),
                          np.asarray(robot_origin).tolist(), seeds=seeds)
        return [Candidate(np.asarray(q, np.float32), *fields) for q, *fields in rows]

    def connection_feasibility(self, connections):
        return self._call("connection_feasibility", [np.asarray(path).tolist() for path in connections])

    def constraints(self, joints):
        valid, costs = self._call("constraints", np.asarray(joints).tolist())
        return np.asarray(valid, bool), np.asarray(costs, float)

    def constraint_costs(self, joints):
        return np.asarray(self._call("constraint_costs", np.asarray(joints).tolist()), float)

    def close(self):
        self.pipe.close()
        try:
            self.process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.0)
        _workers.discard(self)


def serve(pipe, assets):
    try:
        solver = gpu_solver(assets)
    except Exception as error:
        pipe.send((False, f"cuRobo GPU worker initialization failed: {error}"))
        return
    with solver.session():
        pipe.send((True, None))
        while True:
            try:
                method, args, kwargs = pipe.recv()
            except EOFError:
                return
            try:
                # Keep NumPy's version-specific pickle types off the wire.
                if method == "solve":
                    result = [(c.joints.tolist(), c.success, c.feasible, c.source, c.seed_index,
                               c.position_error_m, c.orientation_error_rad, c.converged)
                              for c in solver.solve(*args, **kwargs)]
                elif method == "constraints":
                    result = [array.tolist() for array in solver.constraints(*args)]
                elif method == "constraint_costs":
                    result = solver.constraint_costs(*args).tolist()
                elif method == "connection_feasibility":
                    result = solver.connection_feasibility(*args)
                else:
                    raise ValueError("Unknown IK operation")
            except Exception as error:
                pipe.send((False, f"cuRobo {method} failed: {error}"))
            else:
                pipe.send((True, result))


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        serve(channel, Path(sys.argv[2]))
