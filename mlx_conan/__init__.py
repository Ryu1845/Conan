"""Torch-free MLX inference package for Conan voice conversion."""

import os
from pathlib import Path

os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")
os.environ.setdefault("MLX_CUDA_CONV_CACHE_SIZE", "256")


if "CUDA_HOME" not in os.environ and "CUDA_PATH" not in os.environ:
    for _candidate in (Path("/usr"), Path("/usr/lib/cuda"), Path("/usr/local/cuda")):
        if (_candidate / "bin" / "nvcc").is_file() and (_candidate / "include" / "cuda_bf16.h").is_file():
            os.environ["CUDA_HOME"] = str(_candidate)
            break

__version__ = "0.1.0"
