"""Writable benchmark data locations, independent of the installed package."""
import os
from pathlib import Path


def data_home():
    if os.environ.get("OWB_DATA_HOME"):
        return Path(os.environ["OWB_DATA_HOME"]).expanduser().resolve()
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return (base / "open-world-bench").expanduser().resolve()


def checkpoint_root():
    if os.environ.get("OWB_CHECKPOINT_ROOT"):
        return Path(os.environ["OWB_CHECKPOINT_ROOT"]).expanduser().resolve()
    # Preserve existing source-checkout banks unless the user selects a data home.
    checkout = Path(__file__).resolve().parents[2]
    legacy = checkout / "assets" / "evaluation" / "checkpoint-bank"
    if not os.environ.get("OWB_DATA_HOME") and (checkout / "pyproject.toml").is_file() and legacy.is_dir():
        return legacy
    return data_home() / "checkpoint-bank"
