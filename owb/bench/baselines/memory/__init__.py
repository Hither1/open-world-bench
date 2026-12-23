"""Published memory baselines on Open-World Bench (env-agnostic, zero cross-baseline coupling).

    python -m owb.bench.baselines.memory --method rbank --world redpine --task a --seed 7 \\
        --account-home ~/.codex-profile --output <dir>

Each published method runs as released on the shared memory-free per-decision actor
(:class:`owb.bench.baselines.model_policy.ModelPolicy`) or, for harness methods
(``prolong`` and ``vista``), replaces the per-decision actor with the same env-agnostic
interface across Redpine Patrol, Rivetcliff Freight, Sparshoal Survey, Lemon Tart,
Guest Dessert, and Minecraft.
"""
from __future__ import annotations

import importlib

METHODS = {
    "none": None,
    "rbank": "owb.bench.baselines.memory.rbank",
    "ace": "owb.bench.baselines.memory.ace",
    "dc": "owb.bench.baselines.memory.dc",
    "mem0": "owb.bench.baselines.memory.mem0",
    "amem": "owb.bench.baselines.memory.amem",
    "sash": "owb.bench.baselines.memory.sash",
    "mirix": "owb.bench.baselines.memory.mirix",
    "vista": "owb.bench.baselines.memory.vista",
    "prolong": "owb.bench.baselines.memory.prolong",
}

#: Methods that replace the per-decision actor instead of adding memory hooks to it.
HARNESSES = ("vista", "prolong")


def get(name: str, model: str):
    from .policy import Method
    if METHODS[name] is None:
        return Method()
    return importlib.import_module(METHODS[name]).METHOD(model)
