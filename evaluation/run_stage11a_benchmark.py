"""Entry point for the Stage 11-A planner benchmark. One instance only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.stage11a_benchmark import run_all  # noqa: E402

if __name__ == "__main__":
    run_all()
