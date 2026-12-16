"""``python -m umgen`` runs the command-line interface (the local server starts jobs this way)."""
from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
