"""
cli.py — Entry point for ``periodicity-bench`` console script
=============================================================
"""

import subprocess
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    runner = root / "run_experiment.py"
    if not runner.exists():
        raise FileNotFoundError(f"Runner script not found at {runner}")
    cmd = [sys.executable, str(runner), *sys.argv[1:]]
    raise SystemExit(subprocess.call(cmd, cwd=str(root)))
