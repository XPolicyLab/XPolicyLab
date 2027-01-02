"""Build the FP16-storage Winograd operators for the active CUDA device."""

import hashlib
import os
import subprocess
import tempfile
from functools import cache
from importlib.metadata import distribution
from pathlib import Path

import torch


@cache
def load_winograd(device: torch.device) -> None:
    """Register the VAE weight, rotation and convolution operators for the active GPU architecture."""
    source = Path(__file__).with_name("winograd.cu")
    cuda = Path(distribution("nvidia-cuda-nvcc").locate_file("nvidia/cu13"))
    torch_dir = Path(torch.__file__).parent
    major, minor = torch.cuda.get_device_capability(device)
    arch = f"sm_{major}{minor}"
    # Use the toolchain in the uv environment, even when /usr/local/cuda differs.
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    base = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    cache_dir = base / "synworld" / f"{torch.__version__}-{arch}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    library = cache_dir / f"winograd-{key}.so"
    if not library.exists():
        with tempfile.TemporaryDirectory(dir=cache_dir) as tmp:
            output = Path(tmp) / "winograd.so"
            subprocess.run(
                [
                    str(cuda / "bin/nvcc"),
                    str(source),
                    "-o",
                    str(output),
                    "-O3",
                    "-std=c++20",
                    "--expt-relaxed-constexpr",
                    "-Xcompiler=-fPIC",
                    "--shared",
                    "--cudart=none",
                    f"-arch={arch}",
                    f"-I{torch_dir / 'include'}",
                    f"-L{torch_dir / 'lib'}",
                    f"-L{cuda / 'lib'}",
                    "-ltorch_cuda",
                    "-ltorch_cpu",
                    "-lc10_cuda",
                    "-lc10",
                    "-l:libcudart.so.13",
                    "-l:libcublas.so.13",
                ],
                check=True,
            )
            # Publish atomically so concurrent workers only load a complete shared library.
            output.replace(library)
    torch.ops.load_library(library)
