"""Pytest configuration ensuring Task 02 src package resolves cleanly from any CWD."""

import sys
from pathlib import Path

import pytest

TASK02_ROOT = Path(__file__).resolve().parent.parent
TASK02_SRC = TASK02_ROOT / "src"
REPO_ROOT = TASK02_ROOT.parent
REPO_SRC = REPO_ROOT / "src"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(TASK02_ROOT) not in sys.path:
    sys.path.append(str(TASK02_ROOT))

import src

if hasattr(src, "__path__"):
    for _p in (str(REPO_SRC), str(TASK02_SRC)):
        if Path(_p).exists() and _p not in src.__path__:
            src.__path__.append(_p)

from src.data_loader import _generate_offline_credit_fallback, _inject_mcar_missingness, normalize_dataframe_dtypes


@pytest.fixture
def sample_credit_split():
    """Create a reproducible mixed numerical+categorical credit dataframe with missingness and 80/20 split."""
    df = _generate_offline_credit_fallback(seed=42, n_samples=200)
    df = _inject_mcar_missingness(df, target_col="default_risk", rate=0.08, seed=42)
    df = normalize_dataframe_dtypes(df, target_col="default_risk")

    from src.analysis import split_train_test

    return split_train_test(df, target_col="default_risk", test_size=0.20, random_state=42)
