"""
Op-namespace loader for the local CMake / PyPI build.
"""

from __future__ import annotations

import glob
import os
import sys

import torch

_NAMESPACE = "morphottention"


def _search_dirs() -> list[str]:
    """
    Directories that may hold the extension. An editable install keeps it apart from the Python sources.
    """
    dirs = [os.path.dirname(__file__)]
    pkg = sys.modules.get(_NAMESPACE)
    if pkg is not None:
        dirs.extend(getattr(pkg, "__path__", ()))
    return list(dict.fromkeys(dirs))


def _load_c_extension() -> None:
    for pkg_dir in _search_dirs():
        for pattern in ("_C*.so", "_C*.pyd", "_C*.dll"):
            matches = glob.glob(os.path.join(pkg_dir, pattern))
            if matches:
                torch.ops.load_library(matches[0])
                return
    raise ImportError(
        f"Could not find the compiled morphottention '_C' extension in {_search_dirs()}. "
        "Reinstall the package so the CUDA kernels are built."
    )


_load_c_extension()

ops = getattr(torch.ops, _NAMESPACE)


def add_op_namespace_prefix(op_name: str) -> str:
    return f"{_NAMESPACE}::{op_name}"
