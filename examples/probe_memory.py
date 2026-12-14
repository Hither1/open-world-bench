"""Example pluggable Tier-2 probe memory adapter.

Run with::

    python -B -m owb.bench.probe_runner --family spatial --knob route=5 --instances 0 1 2 \\
        --memory-method examples.probe_memory:SpatialPlaceMemory \\
        --memory-config '{"max_entries": 64}' \\
        --transport codex --account-home ~/.codex-eval --output runs/spatial-place-mem

External memory systems (Mem0, A-Mem, ACE, ReasoningBank, Dynamic Cheatsheet,
custom spatial maps) follow the same :class:`owb.bench.probe_memory.ProbeMemory`
interface: implement ``retrieve`` and ``update`` (plus optional ``reset``,
``on_episode_start``, ``on_episode_end``, ``stats``, ``snapshot``, ``guide_note``).
Only allowlisted sensor observations are passed; evaluator state is never exposed.
"""
from __future__ import annotations

from owb.bench.probe_memory import ProbeMemory


class SpatialPlaceMemory(ProbeMemory):
    """Minimal structured observation log keyed by position and observation text."""

    name = 'example_spatial_place_memory'

    def __init__(self, config: dict | None = None):
        self.max_entries = int((config or {}).get('max_entries', 64))
        self.entries: list[dict] = []

    def reset(self, episode: dict) -> None:
        self.entries.clear()

    def guide_note(self) -> str:
        return (
            'MEMORY FORMAT: payload.memory lists previously observed tour events with their '
            'recorded [x, y, z] coordinates and observation text.'
        )

    def retrieve(self, observation: dict, *, phase: str, decision: int):
        if phase == 'guided':
            return ''
        return list(self.entries[-self.max_entries:])

    def update(self, observation: dict, *, action: dict, phase: str, decision: int,
               next_observation: dict) -> None:
        text = observation.get('text', '')
        # Store notable guided moments (arrivals, plaques, stashes, readings, demonstrations).
        if phase == 'guided' and 'leads you along the road' not in text:
            p = observation.get('proprio', {})
            pos = [p.get('x'), p.get('y'), p.get('z')]
            self.entries.append(dict(decision=decision, pos=pos, text=text))
            if len(self.entries) > self.max_entries:
                self.entries = self.entries[-self.max_entries:]

    def stats(self) -> dict:
        return dict(memory_llm_calls=0, store_items=len(self.entries))

    def snapshot(self):
        return list(self.entries)
