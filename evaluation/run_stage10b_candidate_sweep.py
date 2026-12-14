"""Entry point for the Stage 10-B2 formal candidate sweep.

Kept as a thin launcher so the sweep's identity is a versioned file rather than
a shell line: one instance only, enforced by the lock inside `run_sweep`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.stage10b_candidate_sweep import run_sweep  # noqa: E402

if __name__ == "__main__":
    run_sweep()
