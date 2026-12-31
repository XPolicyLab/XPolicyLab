"""Install the paired release or training initializer and shared official Wan assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parent
BUNDLE = "Logic-S0.5"
WAN = "Wan2.1-I2V-14B-480P"
WAN_REV = "6b73f84e66371cdfe870c72acd6826e1d61cf279"
MS_REPO = "garlicba/Logic_preview_revise"
VIDEO_INIT = "initialization/robodojo_his10k.pt"
VIDEO_SHA256 = "2d2490bd60272ec37423dabafaed4a889b2b2bf3760ac96d63d551d723ad2852"
BLOCK = 4 * 1024**2


def read_sums(name):
    return {path.lstrip("*"): digest for digest, path in
            (line.split(maxsplit=1) for line in (ROOT / name).read_text().splitlines())}


def matches(path, expected):
    if not path.is_file():
        return False
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            h.update(block)
    return h.hexdigest() == expected


def fetch(url, path, digest, token=None):
    if matches(path, digest):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    cmd = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "4",
           "--connect-timeout", "30", "--output", str(partial)]
    header = None
    if token:
        cmd += ["--header", "@-"]
        header = ("Authorization: Bearer " + token + "\n").encode()
    print("Downloading", path.name, flush=True)
    if partial.exists():
        resume = subprocess.run(cmd + ["--continue-at", "-", url], input=header)
        if resume.returncode == 0 and matches(partial, digest):
            partial.replace(path)
            return
    subprocess.run(cmd + [url], input=header, check=True)
    if not matches(partial, digest):
        partial.unlink()
        raise ValueError(f"SHA-256 mismatch for {path.name} from {url}")
    partial.replace(path)


def restore_bundle(parts, volume_names, directory, expected):
    """Stream the five independent archives into one verified checkpoint."""
    if volume_names != [f"weights.part{i:02}.tar.zst" for i in range(1, 6)]:
        raise ValueError("Unexpected checkpoint volume list")
    with (directory / "video.pt").open("xb") as video:
        for index, name in enumerate(volume_names, start=1):
            fragment = f"video.pt.part{index:02}"
            pending = {fragment}
            if index == 1:
                pending.update(("manifest.json", "dataset_stats.json", "action.pt"))
            # Read each volume once. Only write expected regular files, in staging.
            with subprocess.Popen(["zstd", "-dc", "--", str(parts / name)],
                                  stdout=subprocess.PIPE) as proc:
                with proc.stdout as stream:
                    with tarfile.open(fileobj=stream, mode="r|", bufsize=256 * 1024) as tar:
                        for item in tar:
                            if not item.isfile() or item.name not in pending:
                                raise ValueError(f"Unexpected member in {name}: {item.name}")
                            pending.remove(item.name)
                            with tar.extractfile(item) as source:
                                if item.name == fragment:
                                    shutil.copyfileobj(source, video, BLOCK)
                                else:
                                    with (directory / item.name).open("xb") as dest:
                                        shutil.copyfileobj(source, dest, BLOCK)
                    # Drain tar padding before checking the decompressor exit status.
                    while stream.read(BLOCK):
                        pass
                if proc.wait():
                    raise ValueError(f"Could not decompress {name}")
            if pending:
                raise ValueError(f"Missing members in {name}: {sorted(pending)}")
    for path, digest in expected.items():
        if not matches(directory / Path(path).name, digest):
            raise ValueError(f"Invalid checkpoint: {path}")


def install(args):
    volume_hash = read_sums("VOLUME_SHA256SUMS")
    files = read_sums("SHA256SUMS")
    training = args.stage == "train"
    if training:
        files = {k: v for k, v in files.items() if k.startswith(WAN + "/")}
        files[VIDEO_INIT] = VIDEO_SHA256
    weights = args.weights_dir.resolve()
    weights.mkdir(parents=True, exist_ok=True)
    if not os.access(weights, os.W_OK):
        for name, digest in files.items():
            if not matches(weights/name, digest):
                raise ValueError(f"Missing or incorrect file in read-only weight cache: {weights/name}")
        print("Verified read-only weight cache:", weights, flush=True)
        return
    with (weights/".install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if training:
            query = urlencode({"Revision": "master", "FilePath": f"checkpoints/{VIDEO_INIT}"})
            fetch(f"https://modelscope.cn/api/v1/models/haodong123/VPP2/repo?{query}",
                  weights / VIDEO_INIT, VIDEO_SHA256, os.getenv("MODELSCOPE_API_TOKEN"))
        for group in ((WAN,) if training else (BUNDLE, WAN)):
            required = {n: h for n, h in files.items() if n.startswith(group + "/")}
            if all(matches(weights/n, h) for n, h in required.items()):
                print("Verified installed files:", group, flush=True)
                continue
            with tempfile.TemporaryDirectory(dir=weights, prefix=".staging-") as work:
                directory = Path(work) / group
                directory.mkdir()
                if group == BUNDLE:
                    parts = args.parts_dir or (weights/".downloads")
                    def get_part(name):
                        if args.parts_dir:
                            if not matches(parts/name, volume_hash[name]):
                                raise ValueError(f"Incomplete or incorrect volume: {parts/name}")
                        else:
                            query = urlencode({"Revision": args.revision, "FilePath": name})
                            url = f"https://modelscope.cn/api/v1/models/{MS_REPO}/repo?{query}"
                            fetch(url, parts/name, volume_hash[name], os.getenv("MODELSCOPE_API_TOKEN"))
                    names = sorted(volume_hash)
                    with ThreadPoolExecutor(max_workers=5) as pool:
                        list(pool.map(get_part, names))
                    restore_bundle(parts, names, directory, required)
                else:
                    def get_wan(name):
                        rel = Path(name).relative_to(WAN)
                        out = directory/rel
                        out.parent.mkdir(parents=True, exist_ok=True)
                        if args.wan_dir:
                            src = args.wan_dir/rel
                            if not matches(src, required[name]):
                                raise ValueError(f"Incorrect official Wan asset: {src}")
                            shutil.copyfile(src, out)
                        else:
                            url = f"https://huggingface.co/Wan-AI/{WAN}/resolve/{WAN_REV}/{rel.as_posix()}"
                            cached = weights/".downloads"/WAN/rel
                            fetch(url, cached, required[name])
                            os.link(cached, out)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        list(pool.map(get_wan, required))
                target = weights/group
                if not target.exists():
                    directory.rename(target)
                else:
                    for name in required:
                        (weights/name).parent.mkdir(parents=True, exist_ok=True)
                        (Path(work)/name).replace(weights/name)
                print("Installed and verified", target, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("eval", "train"), default="eval",
                        help="eval: paired Logic-S0.5 checkpoint; train: VPP2 history-conditioned Video-10k")
    parser.add_argument("--revision", default=os.getenv("LOGIC_PREVIEW_MODEL_REVISION", "master"),
                        help="ModelScope revision; payload SHA-256 is checked for every revision")
    parser.add_argument("--weights-dir", type=Path, default=os.getenv("LOGIC_PREVIEW_WEIGHTS_DIR") or ROOT/"weights")
    parser.add_argument("--parts-dir", type=Path, help="Use five previously downloaded volumes")
    parser.add_argument("--wan-dir", type=Path, help="Use a local copy of the official Wan assets")
    install(parser.parse_args())
