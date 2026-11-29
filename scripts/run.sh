#!/usr/bin/env bash
# scripts/run.sh 05 06: run experiments by number.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONWARNINGS=ignore OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
for n in "$@"; do
  .venv/bin/python -m alphaforge.cli run configs/experiments/"$n"_*.toml
done
