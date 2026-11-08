#!/usr/bin/env bash
# Create .venv with pinned dependencies and install the package in editable mode.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"
"$PYTHON" -m venv .venv
.venv/bin/pip install --quiet -r requirements-dev.txt
.venv/bin/pip install --quiet --no-deps -e .
echo "ready: source .venv/bin/activate && humanplay --help"
