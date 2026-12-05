"""
Configuration and Shared Task 02 Asset Bridge for Task 03.

Resolves Task 03 paths cleanly and imports Task 02's dataset loader,
stratified 80/20 split, and leak-free preprocessing pipeline design
without colliding with Task 01's root `src/` package.
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

TASK03_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TASK03_ROOT.parent
TASK02_ROOT = REPO_ROOT / "Task-02-Feature-Engineering"
TASK02_SRC = TASK02_ROOT / "src"
TASK03_SRC = TASK03_ROOT / "src"
REPO_SRC = REPO_ROOT / "src"


def register_project_packages() -> None:
    """Ensure Task 01, Task 02, and Task 03 `src` packages coexist cleanly."""
    for root_path in (REPO_ROOT, TASK02_ROOT, TASK03_ROOT):
        if str(root_path) not in sys.path:
            sys.path.append(str(root_path))

    import src

    if hasattr(src, "__path__"):
        for src_dir in (REPO_SRC, TASK02_SRC, TASK03_SRC):
            if src_dir.exists() and str(src_dir) not in src.__path__:
                src.__path__.append(str(src_dir))


register_project_packages()


def load_task03_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load Task 03 YAML configuration safely from any working directory."""
    resolved = Path(config_path) if config_path else (TASK03_ROOT / "config" / "task03_config.yaml")
    if not resolved.exists():
        raise FileNotFoundError(f"Task 03 configuration file not found at '{resolved}'")
    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_task03_path(relative_or_abs: str) -> Path:
    """Resolve a path relative to Task-03-Supervised-Modeling root."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else (TASK03_ROOT / p)
