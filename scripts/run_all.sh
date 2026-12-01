#!/usr/bin/env bash
# Install, type-check, test, run the evals (with the release gate) and write results/REPORT.md.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -q -r requirements-dev.txt
python3 -m mypy --strict src
python3 -m pytest -q
python3 scripts/run_eval.py --gate
