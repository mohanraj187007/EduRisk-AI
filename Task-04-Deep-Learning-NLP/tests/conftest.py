"""Pytest configuration ensuring Task 01–04 `src` modules coexist cleanly."""

import sys
from pathlib import Path

import pytest

TASK04_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TASK04_ROOT.parent
TASK02_ROOT = REPO_ROOT / "Task-02-Feature-Engineering"
TASK03_ROOT = REPO_ROOT / "Task-03-Supervised-Modeling"

for _r in (REPO_ROOT, TASK02_ROOT, TASK03_ROOT, TASK04_ROOT):
    if _r.exists() and str(_r) not in sys.path:
        sys.path.append(str(_r))

import src

if hasattr(src, "__path__"):
    for _s in (
        REPO_ROOT / "src",
        TASK02_ROOT / "src",
        TASK03_ROOT / "src",
        TASK04_ROOT / "src",
    ):
        if _s.exists() and str(_s) not in src.__path__:
            src.__path__.append(str(_s))

from src.nlp_data import _generate_academic_feedback_fallback, create_stratified_splits


@pytest.fixture
def sample_nlp_splits():
    """Fast reproducible 3-class sentiment dataset splits for Task 04 tests."""
    df = _generate_academic_feedback_fallback(sample_size=180, seed=42)
    return create_stratified_splits(
        df,
        text_col="feedback_text",
        label_col="sentiment",
        test_size=0.15,
        val_size_of_remaining=0.17647,
        random_state=42,
    )
