#!/usr/bin/env bash
# Run by the GitHub Codespace each time it opens (see .devcontainer/devcontainer.json): starts the page with
# the Run button on port 8765, which the Codespace forwards to your browser (privately, to you only).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if curl -s -o /dev/null --max-time 2 http://127.0.0.1:8765/; then
  echo "umgen is already running: open the Ports tab and click the globe next to port 8765."
  exit 0
fi
bash scripts/setup.sh
exec .venv/bin/umgen serve --port 8765
