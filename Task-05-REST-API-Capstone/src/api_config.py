"""
Configuration & Cross-Task Package Registration for Task 05 REST API.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

TASK05_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = TASK05_ROOT.parent
TASK02_ROOT = REPO_ROOT / "Task-02-Feature-Engineering"
TASK03_ROOT = REPO_ROOT / "Task-03-Supervised-Modeling"


def register_task05_packages() -> None:
    """Ensure root, Task 02 (DomainFeatureEngineer), Task 03, and Task 05 modules resolve cleanly."""
    for root_dir in (REPO_ROOT, TASK02_ROOT, TASK03_ROOT, TASK05_ROOT):
        if root_dir.exists() and str(root_dir) not in sys.path:
            sys.path.append(str(root_dir))

    import src

    if hasattr(src, "__path__"):
        for src_dir in (
            REPO_ROOT / "src",
            TASK02_ROOT / "src",
            TASK03_ROOT / "src",
            TASK05_ROOT / "src",
        ):
            if src_dir.exists() and str(src_dir) not in src.__path__:
                src.__path__.append(str(src_dir))


register_task05_packages()


def load_api_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load Task 05 API YAML configuration."""
    resolved = Path(config_path) if config_path else (TASK05_ROOT / "config" / "api_config.yaml")
    if not resolved.exists():
        raise FileNotFoundError(f"Task 05 API config not found at '{resolved}'")
    with open(resolved, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_champion_paths(config: Dict[str, Any]) -> Dict[str, Path]:
    """Resolve serialized Task 03 champion model and metadata paths (supports env var overrides)."""
    art_cfg = config.get("model_artifacts", {})

    env_model = os.getenv("EDURISK_CHAMPION_MODEL_PATH")
    env_summary = os.getenv("EDURISK_MODELING_SUMMARY_PATH")

    model_path = (
        Path(env_model)
        if env_model
        else (TASK05_ROOT / art_cfg["champion_pipeline_path"]).resolve()
    )
    summary_path = (
        Path(env_summary)
        if env_summary
        else (TASK05_ROOT / art_cfg["modeling_summary_path"]).resolve()
    )
    return {"champion_pipeline_path": model_path, "modeling_summary_path": summary_path}
