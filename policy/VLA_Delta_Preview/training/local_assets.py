"""Resolve the two hard-coded Qwen references in the sibling Rex runtime."""
from contextlib import contextmanager
from importlib import import_module
import os
from pathlib import Path
from unittest.mock import patch


def processor_folder(location=None):
    import hashlib
    manifest = Path(__file__).resolve().parents[1] / "processor.sha256"
    files = dict(line.split()[::-1] for line in manifest.read_text().splitlines())
    location = os.environ.get("VLA_DELTA_PROCESSOR_PATH") or location
    if not location or location == "Qwen/Qwen3-VL-4B-Instruct":
        from huggingface_hub import snapshot_download
        location = snapshot_download("Qwen/Qwen3-VL-4B-Instruct",
                                     revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
                                     allow_patterns=list(files))
    folder = Path(location).expanduser().resolve()
    for name, expected in files.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Processor checksum mismatch for {name}")
    return folder


@contextmanager
def local_assets(location=None):
    folder = processor_folder(location)
    xr1 = import_module("mibot.models.VLA.xr1")
    custom_collate = import_module("mibot.data.collate.custom_collate")

    def local_loader(factory):
        class Local:
            @staticmethod
            def from_pretrained(name, *args, **kwargs):
                if name != "Qwen/Qwen3-VL-4B-Instruct":
                    raise ValueError(f"Unexpected model reference {name}")
                kwargs["local_files_only"] = True
                return factory.from_pretrained(str(folder), *args, **kwargs)
        return Local

    # Only redirect the two module-local imports while constructing the model.
    with patch.object(xr1, "Qwen3VLConfig", local_loader(xr1.Qwen3VLConfig)), \
         patch.object(custom_collate, "AutoProcessor", local_loader(custom_collate.AutoProcessor)):
        yield folder
