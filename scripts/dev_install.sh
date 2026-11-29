#!/usr/bin/env bash
# Development setup: dependencies into .venv, the native module built next to the Python sources.
# Use PYTHONPATH=src (the Makefile does). Rerun after changing C++.
set -euo pipefail
cd "$(dirname "$0")/.."
py="${PYTHON:-python3}"
jobs="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
if [[ "$(uname)" == Darwin ]]; then
  export CC="${CC:-/usr/bin/clang}" CXX="${CXX:-/usr/bin/clang++}"
fi
[[ -x .venv/bin/python ]] || "$py" -m venv .venv
if [[ "${1:-}" != --native ]]; then
  .venv/bin/python -m pip install -q -r requirements.txt
fi
cmake -S cpp -B build/dev -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
  -Dpybind11_DIR="$(.venv/bin/python -m pybind11 --cmakedir)" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$PWD/src/alphaforge" >/dev/null
cmake --build build/dev -j "$jobs"
