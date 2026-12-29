#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PATH="$HOME/.local/bin:$PATH"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "Only the aarch64 Jetson needs this script; elsewhere run uv sync." >&2
  exit 1
fi

if [[ "${1:-}" != "--no-sync" ]]; then
  uv sync --extra deploy
fi

SITE_PACKAGES="$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
cp jetson/_vbrl_jetson_preload.py "$SITE_PACKAGES/"
echo "import _vbrl_jetson_preload" > "$SITE_PACKAGES/zzz_vbrl_jetson_preload.pth"

uv pip install --no-deps \
  --index-url https://pypi.jetson-ai-lab.io/sbsa/cu130/+simple \
  "onnxruntime-gpu==${ONNXRUNTIME_VERSION:-1.24.0}"

uv run --no-sync python jetson/verify.py
