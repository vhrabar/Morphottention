#!/usr/bin/env bash
#
# Fail if the compiled extension needs symbols outside the stable libtorch API, or the Python C API.
# Takes the library itself or a Linux wheel that contains it.

set -euo pipefail

target="${1:?usage: $0 <_C.so | wheel>}"
library="$target"
if [[ "$target" == *.whl ]]; then
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    uv run --no-project python -m zipfile -e "$target" "$tmp"
    library="$tmp/morphottention/_C.so"
fi

# A separate assignment, so that a missing or unreadable library stops the script.
undefined="$(nm -D --undefined-only --demangle "$library")"
if ! grep -q 'aoti_torch_' <<<"$undefined"; then
    echo "error: $target does not use the stable libtorch API, is it the right library?" >&2
    exit 1
fi
if grep -E '\b(at|c10|torch)::| _?Py[A-Z_]' <<<"$undefined"; then
    echo "error: $target needs the unstable symbols above" >&2
    exit 1
fi
echo "ok: $target only needs the stable libtorch API"
