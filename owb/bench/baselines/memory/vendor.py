"""Importing released baseline repositories at pinned commits.

Repositories are located under ``$OWB_BASELINES`` (falling back to ``$MDB_BASELINES``,
``<repo>/.cache/baselines``, or ``<repo>/../database-memory/.cache/baselines``).
Some released modules import cloud SDKs at module load time (Vertex AI, google-genai,
anthropic) that local runs never call; :func:`stub` installs inert stand-ins that raise
if ever invoked.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[4]
_ENV_DIR = os.environ.get("OWB_BASELINES") or os.environ.get("MDB_BASELINES")
VENDOR = Path(_ENV_DIR) if _ENV_DIR else (REPO_ROOT / ".cache" / "baselines")
_FALLBACK_VENDOR = REPO_ROOT.parent / "database-memory" / ".cache" / "baselines"

# Calls released modules make at import time (ReasoningBank's memory_management.py:35-37).
SETUP_CALLS = {"vertexai.init", "google.genai.Client"}


def vendor(name: str) -> Path:
    for root in (VENDOR, _FALLBACK_VENDOR):
        path = root / name
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"{VENDOR / name}: clone the method's repository there (or set OWB_BASELINES / MDB_BASELINES)"
    )


def load_file(path: Path, name: str) -> ModuleType:
    """Import one file of a vendored repository without running its package __init__."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Inert:
    def __init__(self, name: str) -> None:
        self._name = name

    def __getattr__(self, attr: str) -> "_Inert":
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Inert(f"{self._name}.{attr}")

    def __call__(self, *a, **k):
        if self._name in SETUP_CALLS:
            return _Inert(f"{self._name}()")
        raise RuntimeError(f"stubbed {self._name} was called: this run does not use it")

    def __mro_entries__(self, bases):
        return (object,)


class _StubModule(types.ModuleType):
    def __getattr__(self, attr: str):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Inert(f"{self.__name__}.{attr}")


def stub(*names: str) -> None:
    """Install inert modules for ``names`` unless they import for real."""
    for name in names:
        try:
            importlib.import_module(name)
            continue
        except ImportError:
            pass
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub in sys.modules:
                continue
            try:
                importlib.import_module(sub)
                continue
            except ImportError:
                pass
            mod = _StubModule(sub)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[sub] = mod
            if i > 1:
                setattr(sys.modules[".".join(parts[:i - 1])], parts[i - 1], mod)


def on_path(root: Path) -> None:
    root_str = str(Path(root).resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
