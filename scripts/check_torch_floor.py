#!/usr/bin/env python3
"""
Check that every place stating the minimum supported torch agrees on one major.minor.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

# file and pattern whose first group is the torch major.minor
PLACES = (
    ("packages/morphottention/pyproject.toml", r'"torch>=(\d+\.\d+)"'),
    ("packages/morphottention/CMakeLists.txt", r'set\(MORPHO_TORCH_TARGET "(\d+\.\d+)"'),
    ("packages/morphottention/build.toml", r'(?m)^minver = "(\d+\.\d+)"'),
    ("packages/morphottention/build.toml", r'(?m)^cuda = "(\d+\.\d+)"'),
    ("attn-bench/pyproject.toml", r'"torch>=(\d+\.\d+)"'),
    (".github/workflows/release-wheels.yml", r'TORCH_BUILD: "torch==(\d+\.\d+)\.\*"'),
    ("README.md", r"`torch >= (\d+\.\d+)`"),
    ("packages/morphottention/README.md", r"`torch >= (\d+\.\d+)`"),
)


def main() -> int:
    floors: list[str | None] = []
    for path, pattern in PLACES:
        found = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"))
        floors.append(found.group(1) if found else None)
        print(f"{floors[-1] or 'not found':>10}  {path}")

    if None in floors or len(set(floors)) != 1:
        print("torch floor is not the same everywhere; raise it in all of the places above together", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
