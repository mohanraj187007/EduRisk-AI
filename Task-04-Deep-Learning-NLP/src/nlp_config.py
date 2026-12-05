"""
Configuration and Package Bridge for Task 04 (AI Student Feedback Sentiment Analyzer).
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

TASK04_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TASK04_ROOT.parent
TASK04_SRC = TASK04_ROOT / "src"
REPO_SRC = REPO_ROOT / "src"


def register_task04_packages() -> None:
    """Ensure Task 04 `src` modules resolve cleanly alongside Tasks 01–03."""
    for p in (REPO_ROOT, TASK04_ROOT):
        if str(p) not in sys.path:
            sys.path.append(str(p))

    import src

    if hasattr(src, "__path__"):
        for src_dir in (REPO_SRC, TASK04_SRC):
            if src_dir.exists() and str(src_dir) not in src.__path__:
                src.__path__.append(str(src_dir))


register_task04_packages()


def load_task04_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load Task 04 YAML configuration safely regardless of CWD."""
    resolved = Path(config_path) if config_path else (TASK04_ROOT / "config" / "task04_config.yaml")
    if not resolved.exists():
        raise FileNotFoundError(f"Task 04 configuration file not found at '{resolved}'")
    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_task04_path(relative_or_abs: str) -> Path:
    """Resolve a path relative to Task-04-Deep-Learning-NLP root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (TASK04_ROOT / p)
