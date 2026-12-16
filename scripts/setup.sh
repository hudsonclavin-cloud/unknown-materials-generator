#!/usr/bin/env bash
# Installs umgen and everything it needs into one Python environment (about 2 GB, a few minutes the first
# time; a few seconds after that). Linux, macOS, Windows' WSL and GitHub Codespaces. Safe to run again.
#
#   bash scripts/setup.sh                     environment in .venv next to this folder
#   UMGEN_VENV=~/.umgen/venv bash scripts/setup.sh    somewhere else
#
# It uses uv (a fast installer for Python packages) and, when this computer has no Python 3.12 or newer,
# lets uv fetch one: MatterSim, the physics engine, needs Python 3.12+.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
venv="${UMGEN_VENV:-$here/.venv}"
stamp="$venv/.umgen-setup"
say() { printf '\n== %s\n' "$*"; }

want="$(cat "$here/pyproject.toml" "$here/scripts/setup.sh" | cksum | cut -d' ' -f1)"
if [ -x "$venv/bin/umgen" ] && [ -f "$stamp" ] && [ "$(cat "$stamp")" = "$want" ]; then
  echo "umgen is installed in $venv"
  exit 0
fi

find_uv() {
  if command -v uv >/dev/null 2>&1; then command -v uv; return; fi
  for c in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv"; do [ -x "$c" ] && { echo "$c"; return; }; done
  return 0
}
uv="$(find_uv)"
if [ -z "$uv" ]; then
  say "Installing uv, a fast installer for Python packages"
  if ! python3 -m pip install --user --quiet uv 2>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  fi
  uv="$(find_uv)"
  [ -n "$uv" ] || { echo "could not install uv; see https://docs.astral.sh/uv/" >&2; exit 1; }
fi

if [ ! -x "$venv/bin/python" ]; then
  say "Creating the Python environment in $venv"
  "$uv" venv "$venv" --python ">=3.12"
fi
py="$venv/bin/python"

say "Installing PyTorch (CPU build)"
if [ "$(uname -s)" = "Linux" ]; then
  # torch, torchvision and torchaudio from the same index, so that their builds match (a torchvision built
  # for another torch breaks the MatterSim import)
  "$uv" pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu torch torchvision torchaudio
else
  "$uv" pip install --python "$py" torch torchvision torchaudio
fi

say "Installing umgen, MatterSim, phonopy and the rest"
"$uv" pip install --python "$py" -e "$here[all]"

say "Checking the installation"
"$py" - <<'PY'
import importlib
for name in ("umgen", "torch", "mattersim.forcefield", "phonopy", "sklearn", "pymatgen.core"):
    importlib.import_module(name)
import torch, umgen
print(f"umgen {umgen.__version__}, torch {torch.__version__}: everything imports")
PY
echo "$want" > "$stamp"
echo "Installed. Start the page with:  $venv/bin/umgen serve --open"
