"""Pytest configuration allowing Task 01, Task 02, and Task 03 src modules to coexist cleanly."""

import sys
from pathlib import Path

import pytest

TASK03_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TASK03_ROOT.parent
TASK02_ROOT = REPO_ROOT / "Task-02-Feature-Engineering"

for _r in (REPO_ROOT, TASK02_ROOT, TASK03_ROOT):
    if str(_r) not in sys.path:
        sys.path.append(str(_r))

import src

if hasattr(src, "__path__"):
    for _s in (REPO_ROOT / "src", TASK02_ROOT / "src", TASK03_ROOT / "src"):
        if _s.exists() and str(_s) not in src.__path__:
            src.__path__.append(str(_s))

from src.data_loader import _generate_offline_credit_fallback, _inject_mcar_missingness, normalize_dataframe_dtypes
from src.analysis import split_train_test


@pytest.fixture
def task03_credit_split():
    """Fast reproducible 80/20 split with realistic missingness for Task 03 unit tests."""
    df = _generate_offline_credit_fallback(seed=42, n_samples=160)
    df = _inject_mcar_missingness(df, target_col="default_risk", rate=0.06, seed=42)
    df = normalize_dataframe_dtypes(df, target_col="default_risk")
    return split_train_test(df, target_col="default_risk", test_size=0.20, random_state=42)
