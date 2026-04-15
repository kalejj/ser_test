"""Linux: prepend pip-installed NVIDIA shared libraries so CTranslate2 / faster-whisper find libcublas.so.12."""

from __future__ import annotations

import logging
import os
import site
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# Order: libraries faster-whisper / CUDA runtime typically resolve through the loader.
_NVIDIA_LIB_REL = (
    "nvidia/cublas/lib",
    "nvidia/cudnn/lib",
    "nvidia/cuda_runtime/lib",
    "nvidia/cufft/lib",
    "nvidia/curand/lib",
    "nvidia/cusolver/lib",
    "nvidia/cusparse/lib",
)


def prepend_nvidia_pip_to_ld_library_path() -> list[str]:
    """If `nvidia-*-cu12` wheels are installed, prepend their `lib` dirs to LD_LIBRARY_PATH.

    Returns list of prepended paths (for logging). No-op on non-Linux or if nothing found.
    """
    if sys.platform != "linux":
        return []

    bases: list[Path] = []
    try:
        bases.extend(Path(p) for p in site.getsitepackages())
    except Exception:
        pass
    try:
        usp = site.getusersitepackages()
        if usp:
            bases.append(Path(usp))
    except Exception:
        pass

    seen_dirs: set[Path] = set()
    ordered: list[Path] = []
    for base in bases:
        if not base.is_dir():
            continue
        for rel in _NVIDIA_LIB_REL:
            p = base / rel
            if p.is_dir() and p not in seen_dirs:
                seen_dirs.add(p)
                ordered.append(p)

    if not ordered:
        return []

    old = os.environ.get("LD_LIBRARY_PATH", "")
    prefix = ":".join(str(p) for p in ordered)
    os.environ["LD_LIBRARY_PATH"] = prefix + (":" + old if old else "")
    return [str(p) for p in ordered]
