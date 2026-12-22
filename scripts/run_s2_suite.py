"""Thin entry: preview or run the fixed S2 sensitivity queue."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.business.experiments.sensitivity import cli

if __name__ == '__main__':
    cli()
