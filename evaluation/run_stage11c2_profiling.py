"""Entry point for Stage 11-C2 battery-regime profiling. Design-only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.stage11c2_profiling import run_profiling  # noqa: E402

if __name__ == "__main__":
    run_profiling()
