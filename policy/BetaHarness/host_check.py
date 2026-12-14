"""Verify one complete qualified XPolicyLab profile; never mix file versions."""
import hashlib
from pathlib import Path
import sys


FROZEN = Path(__file__).resolve().parent / "frozen"


def check_host(root):
    root = Path(root).resolve(strict=True)
    failures = []
    for manifest in (FROZEN / "xpolicylab.sha256", FROZEN / "xpolicylab-evaluated.sha256"):
        mismatches = []
        for line in manifest.read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ImportError(f"XPolicyLab source outside deployment: {name}")
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                mismatches.append(name)
        if not mismatches:
            return manifest.name
        failures.append(mismatches)
    closest = min(failures, key=len)
    for name in closest:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing XPolicyLab source: {name}; see frozen/xpolicylab.json")
    raise ImportError("XPolicyLab source digest mismatch: " + ", ".join(closest)
                      + "; use the pinned checkout in frozen/xpolicylab.json")


if __name__ == "__main__":
    print("Verified XPolicyLab profile:", check_host(sys.argv[1]))
