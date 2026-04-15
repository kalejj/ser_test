"""Triton 등 JIT이 gcc로 확장을 빌드할 때 Python.h를 찾도록 환경 변수를 맞춤.

uv **관리형(standalone) CPython**에는 `include/` 가 같이 오므로, 시스템 `python3-dev` 없이
`CPATH`/`C_INCLUDE_PATH`만 잡아주면 되는 경우가 많습니다.
"""

from __future__ import annotations

import logging
import os
import sys
import sysconfig
from pathlib import Path

logger = logging.getLogger(__name__)


def _python_include_dirs() -> list[Path]:
    """Return dirs that contain Python.h (deduped, stable order)."""
    seen: set[Path] = set()
    out: list[Path] = []

    def add(p: Path) -> None:
        try:
            r = p.resolve()
        except OSError:
            r = p
        if r in seen:
            return
        if (p / "Python.h").is_file():
            seen.add(r)
            out.append(p)

    try:
        add(Path(sysconfig.get_path("include")))
    except Exception:
        pass

    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    for base in (Path(sys.prefix), Path(getattr(sys, "base_prefix", sys.prefix))):
        add(base / "include" / f"python{ver}")

    return out


def ensure_jit_python_headers() -> None:
    """Prepend CPATH / C_INCLUDE_PATH so JIT subprocesses find Python.h."""
    dirs = _python_include_dirs()
    if not dirs:
        logger.warning(
            "Python.h를 찾지 못했습니다. uv 관리형 Python으로 venv를 다시 만들면 해결되는 경우가 많습니다: "
            "rm -rf .venv && uv sync"
        )
        return
    joined = ":".join(str(p) for p in dirs)
    for key in ("CPATH", "C_INCLUDE_PATH"):
        prev = os.environ.get(key, "")
        os.environ[key] = joined + (":" + prev if prev else "")
    logger.info("JIT용 헤더 경로: %s", joined)
