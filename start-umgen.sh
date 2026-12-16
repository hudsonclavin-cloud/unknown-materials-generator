#!/usr/bin/env bash
# Start umgen on macOS or Linux: installs what it needs the first time, then opens the explorer page with a
# Run button in your browser. Keep this window open while you use the page; Ctrl+C stops it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
bash scripts/setup.sh
exec .venv/bin/umgen serve --open "$@"
