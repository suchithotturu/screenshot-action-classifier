#!/bin/bash
set -eu
cd "$(dirname "$0")"
uvbin="$(command -v uv || true)"
[[ -x "$uvbin" ]] || uvbin="$HOME/Developer/tools/bin/uv"
[[ -x "$uvbin" ]] || { echo "Install uv from https://docs.astral.sh/uv and retry."; exit 1; }
export UV_CACHE_DIR="$PWD/.uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/.python"
[[ -x .venv/bin/python ]] || "$uvbin" venv --python 3.12.16
"$uvbin" pip sync --python .venv/bin/python requirements.lock
.venv/bin/python -m classifier.setup_runtime
echo "Start the app with .venv/bin/python -m classifier app"
