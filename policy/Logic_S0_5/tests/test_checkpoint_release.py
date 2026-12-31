"""Exercise the revised ModelScope packaging without network access or model weights."""
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import download_checkpoints as downloader
import launch_policy


class CheckpointTests(unittest.TestCase):
    def test_release_settings_agree(self):
        root = downloader.ROOT
        bundle = downloader.BUNDLE
        self.assertEqual(bundle, launch_policy.DEFAULT_CKPT)
        self.assertEqual(bundle, yaml.safe_load((root / "deploy.yml").read_text())["ckpt_name"])
        self.assertIn(f"ckpt={bundle}\n", (root / "run_evaluation.sh").read_text())
        files = downloader.read_sums("SHA256SUMS")
        self.assertEqual(files[f"{bundle}/manifest.json"], launch_policy.RELEASES[bundle][1])
        self.assertEqual(len(files), 13)

    @unittest.skipUnless(shutil.which("zstd"), "needs zstd")
    def test_reassemble_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            parts = Path(tmp)
            names = sorted(downloader.read_sums("VOLUME_SHA256SUMS"))
            assets = {"manifest.json": b"{}", "dataset_stats.json": b"stats", "action.pt": b"actions"}
            for idx, archive in enumerate(names, 1):
                members = dict(assets) if idx == 1 else {}
                members[f"video.pt.part{idx:02}"] = bytes([idx])
                data = io.BytesIO()
                with tarfile.open(fileobj=data, mode="w") as tar:
                    for name, content in members.items():
                        item = tarfile.TarInfo(name)
                        item.size = len(content)
                        tar.addfile(item, io.BytesIO(content))
                (parts / archive).write_bytes(subprocess.check_output(["zstd", "-qc"], input=data.getvalue()))

            assets["video.pt"] = bytes(range(1, 6))
            expected = {f"{downloader.BUNDLE}/{key}": hashlib.sha256(value).hexdigest()
                        for key, value in assets.items()}
            out = parts / "out"
            out.mkdir()
            downloader.restore_bundle(parts, names, out, expected)
            self.assertEqual({p.name: p.read_bytes() for p in out.iterdir()}, assets)

            bad = parts / "bad"
            bad.mkdir()
            expected[f"{downloader.BUNDLE}/video.pt"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "Invalid checkpoint"):
                downloader.restore_bundle(parts, names, bad, expected)
