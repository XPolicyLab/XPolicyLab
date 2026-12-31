import json
import subprocess
import sys

SNIPPETS = [
    's = robo.status()\nprint(s)\n',
    'o = robo.obs()\nprint(o["result"]["images"] if o["ok"] else o)\n',
    'r = robo.move_joints("left", [0.2, 0, 0, 0, 0, 0])\nprint(r)\n',
    'g = robo.gripper("left", 0.0)\nprint(g)\n',
    'print("variables persist:", r["result"])\nrobo.subgoal("S1")\nh = robo.home()\nprint(h)\n',
    'robo.check("C1", False, "test drive")\nprint(robo.done())\n',
]


def main():
    for i, code in enumerate(SNIPPETS, 1):
        print(f"--- exec {i}", flush=True)
        proc = subprocess.run([sys.executable, "-m", "robo", "exec", "-"], input=code, text=True,
                              capture_output=True)
        if proc.stderr:
            print(proc.stderr, end="", flush=True)
        print(proc.stdout.strip(), flush=True)
        try:
            ok = proc.returncode == 0 and json.loads(proc.stdout)["ok"]
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            print(f"--- stopped at exec {i}", flush=True)
            return 1
    print("--- all execs ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
