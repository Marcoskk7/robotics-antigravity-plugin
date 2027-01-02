"""Compatibility entry point for existing round directories."""
import sys
from pathlib import Path

from asset_loop.runner import run


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    run("dual", root / "generator.py", int(sys.argv[2]), root, 311, "eval")
