"""Reconnect once to stream the entire S2 queue, not an individual job."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.business.experiments.sensitivity import monitor_cli

if __name__ == '__main__':
    monitor_cli()
