import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from noe_robotwin.config import (
    load_config,
    relocated_split_manifest,
    validate_runtime_paths,
)
from tools.download_assets import install_archive, install_checkpoint, validate_entry


PROJECT = Path(__file__).resolve().parents[1]


class PortabilityTests(unittest.TestCase):
    def test_previous_run_config_uses_current_policy_name(self):
        current = load_config(PROJECT / "configs/spaceaug_global.yaml")
        self.assertEqual(current["policy_name"], "Noe-0-Preview")
        with tempfile.TemporaryDirectory() as scratch:
            snapshot = Path(scratch) / "config.resolved.yaml"
            snapshot.write_text(json.dumps(dict(current, policy_name="Noe_RoboTwin")))
            self.assertEqual(load_config(snapshot), current)

    def test_config_paths_do_not_depend_on_working_directory(self):
        config_path = PROJECT / "configs/reference.yaml"
        expected = load_config(config_path)
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as scratch:
            try:
                os.chdir(scratch)
                self.assertEqual(load_config(config_path), expected)
            finally:
                os.chdir(previous)

    def test_mount_relocation_preserves_every_other_manifest_field(self):
        frozen = (PROJECT / "noe_robotwin/validation_split_manifest.json").read_bytes()
        with patch.dict(
            os.environ, {"NOE_ROBOTWIN_DATASET_ROOT": "/new/mount/robotwin"}
        ):
            config = load_config(PROJECT / "configs/reference.yaml")
        relocated = relocated_split_manifest(config)
        original = json.loads(frozen)
        for split in ("train", "validation_split"):
            for key in ("roots", "val_episodes"):
                for row in original[split].get(key, []):
                    if isinstance(row, dict) and "root" in row:
                        row["root"] = str(
                            Path("/new/mount/robotwin") / Path(row["root"]).name
                        )
        self.assertEqual(relocated, original)
        self.assertEqual(
            (PROJECT / "noe_robotwin/validation_split_manifest.json").read_bytes(),
            frozen,
        )
        config["datasets"]["vla_data"]["dataset_dirs"].pop()
        with self.assertRaises(ValueError):
            relocated_split_manifest(config)

    def test_required_checkpoint_is_not_silently_replaced(self):
        config = load_config(PROJECT / "configs/reference.yaml")
        with tempfile.TemporaryDirectory() as scratch:
            config["runtime"]["video_assets"] = scratch
            config["runtime"]["text_assets"] = scratch
            with self.assertRaisesRegex(ValueError, "Select a checkpoint"):
                validate_runtime_paths(config)
            with self.assertRaises(FileNotFoundError):
                validate_runtime_paths(config, checkpoint=Path(scratch) / "missing")

    def test_pinned_checkpoint_installation_and_retries(self):
        import torch

        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            source = root / "source.pt"
            contract = {"format": "open_wam_model_weights_v1", "update": 110000}
            torch.save({"contract": contract, "model": {}}, source)
            data = source.read_bytes()
            entry = {
                "filename": "pretrained-110k.pt",
                "bytes": len(data),
                "destination": "unused/model.pt",
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            manifest = {
                "model_repo": "test/release",
                "revision": "a" * 40,
                "assets": {"posttrain": entry},
            }
            parent = root / "parent"

            def download(repo, filename, *, revision, local_dir, endpoint):
                self.assertEqual(endpoint, "https://huggingface.co")
                self.assertEqual(
                    (repo, revision), ("test/release", manifest["revision"])
                )
                local_dir.mkdir(exist_ok=True)
                path = local_dir / filename
                path.write_bytes(data)
                return str(path)

            with (
                patch.dict(os.environ, {"NOE_PARENT_CHECKPOINT": str(parent)}),
                patch("huggingface_hub.hf_hub_download", side_effect=download) as fetch,
            ):
                installed = install_checkpoint(manifest, "posttrain")
                self.assertEqual(installed, parent / "model.pt")
                ready = parent / "READY"
                self.assertEqual(json.loads(ready.read_bytes())["contract"], contract)
                ready.unlink()
                install_checkpoint(manifest, "posttrain")
                self.assertTrue(ready.is_file())
                fetch.assert_called_once()
                installed.write_bytes(b"!" * len(data))
                with self.assertRaisesRegex(ValueError, "SHA256"):
                    install_checkpoint(manifest, "posttrain")

    def test_unpublished_assets_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "unpublished"):
            validate_entry({"url": None, "sha256": None})
        with self.assertRaisesRegex(ValueError, "SHA256"):
            validate_entry({"url": "https://example.org/weights.tar", "sha256": None})

    def test_archive_integrity_layout_and_traversal(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            archive = root / "archive.tar"
            with tarfile.open(archive, "w") as stream:
                member = tarfile.TarInfo("READY")
                member.size = 2
                stream.addfile(member, io.BytesIO(b"{}"))
            entry = {
                "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "destination": "checkpoints/test",
                "required_files": ["READY"],
            }
            bad = copy.deepcopy(entry)
            bad["sha256"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "SHA256"):
                install_archive(archive, bad, root)
            self.assertFalse((root / entry["destination"]).exists())
            self.assertTrue((install_archive(archive, entry, root) / "READY").is_file())
            with self.assertRaises(FileExistsError):
                install_archive(archive, entry, root)
            with tarfile.open(archive, "w") as stream:
                member = tarfile.TarInfo("../escape")
                member.size = 1
                stream.addfile(member, io.BytesIO(b"x"))
            entry["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
            entry["destination"] = "checkpoints/unsafe"
            with self.assertRaisesRegex(ValueError, "escapes"):
                install_archive(archive, entry, root)
            self.assertFalse((root / "escape").exists())


if __name__ == "__main__":
    unittest.main()
