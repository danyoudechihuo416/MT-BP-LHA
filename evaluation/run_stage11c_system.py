"""Entry point for the Stage 11-C end-to-end system evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.stage11c_system import run_all  # noqa: E402

if __name__ == "__main__":
    run_all()
