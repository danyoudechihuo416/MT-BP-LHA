import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from evaluation.stage10b_validation_run import preflight, reference
if __name__ == "__main__":
    budgets = preflight()
    reference({int(k): v for k, v in budgets.items()}, workers=4)
