"""Tier-2 memory probe families: one per memory dimension (docs/memory-dimensions.md).

This module is environment-independent. It names each family's memory dimension,
its difficulty knobs (default and calibrated levels), its primary score and the
rule that keeps a probe inside its dimension. Environments build the fixtures and
the guided exposure; see ``owb.env.wildlands_probes`` for the Wildlands version.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json

# Decisions of recent history the shared model runners show verbatim (history_steps).
# A working-memory probe must sit inside it; an episodic probe must reach beyond it.
RECENT_WINDOW = 6


@dataclass(frozen=True)
class Family:
    name: str
    dimension: str
    question: str                      # what the probe asks the agent to do with memory
    knobs: dict                        # defaults
    levels: dict                       # calibrated sweep values per knob
    primary: str                       # primary score field in the probe summary
    window: str                        # 'inside', 'beyond' or 'any' relative to RECENT_WINDOW
    control: str                       # what the matched control condition adds at the test site
    notes: str = ''
    sweep: tuple = field(default=())   # knobs swept in the standard calibration


FAMILIES = {f.name: f for f in (
    Family('working', 'working',
           'Hold a freshly read code for a short walk and key it in, sometimes transformed.',
           knobs=dict(load=4, transform='hold', gap=1),
           levels=dict(load=(2, 3, 4, 5, 6, 7), transform=('hold', 'reverse'), gap=(1, 2)),
           primary='first_attempt_correct', window='inside',
           control='a copy of the dispatch board stands beside the keypad',
           sweep=('load', 'transform')),
    Family('episodic', 'episodic',
           'Recall what happened where, or in which order, on a guided tour, after a delay.',
           knobs=dict(events=4, delay=8, query='what', lure=0),
           levels=dict(events=(3, 4, 6, 8), delay=(0, 8, 24, 48), query=('what', 'where', 'order'),
                       lure=(0, 1)),
           primary='correct', window='beyond',
           control='a courier log listing every event stands beside the answer posts',
           sweep=('delay', 'events', 'query')),
    Family('spatial', 'spatial',
           'Return to an identical-looking cache seen once on a tour, from where the tour ended.',
           knobs=dict(route=3, delay=0, decoys=1),
           levels=dict(route=(1, 2, 3, 5), delay=(0, 8, 24), decoys=(0, 1)),
           primary='first_cache_correct', window='any',
           control='a tall beacon marks the stash cache',
           sweep=('route', 'decoys')),
    Family('semantic', 'semantic',
           'Abstract a device-family rule (lever colour -> effect) from several instances; apply it to a new one.',
           knobs=dict(roles=3, exposures=2, delay=8, conflict=0, queries=2),
           levels=dict(roles=(2, 3, 4, 5), exposures=(0, 1, 2, 3), delay=(0, 8, 24), conflict=(0, 1),
                       queries=(1, 2, 3)),
           primary='query_accuracy', window='any',
           control='a legend plate on the test box lists every lever',
           notes='The rule is fixed per world, not per episode: with exposures=0 it is only '
                 'available to an agent whose memory persists across episodes.',
           sweep=('exposures', 'roles', 'conflict')),
    Family('procedural', 'procedural',
           'Watch a machine started, then start a changed instance: shuffled levers, possibly a different branch.',
           knobs=dict(steps=3, branch=0, delay=8, practice=0, interference=0),
           levels=dict(steps=(2, 3, 4, 5), branch=(0, 1), delay=(0, 8, 24), practice=(0, 1),
                       interference=(0, 1)),
           primary='first_attempt_correct', window='any',
           control='a placard on the test machine lists the start procedure',
           sweep=('steps', 'branch', 'interference')),
)}

DIMENSIONS = ('working', 'episodic', 'spatial', 'semantic', 'procedural')


def knobs_for(family: str, overrides: dict | None = None) -> dict:
    """The family's defaults with overrides applied; unknown knobs and values are errors."""
    spec = FAMILIES[family]
    out = dict(spec.knobs)
    for key, value in (overrides or {}).items():
        if key not in spec.knobs:
            raise ValueError(f'{family} has no knob {key!r}; knobs: {sorted(spec.knobs)}')
        if value not in spec.levels[key]:
            raise ValueError(f'{family}.{key}={value!r} is not a calibrated level {spec.levels[key]}')
        out[key] = value
    return out


def knob_key(knobs: dict) -> str:
    return json.dumps(knobs, sort_keys=True, separators=(',', ':'))


def validity(family: str, delay_keyframes: int | None) -> dict:
    """Whether the measured delay keeps the probe inside its memory dimension."""
    rule = FAMILIES[family].window
    if delay_keyframes is None:
        return dict(rule=rule, window=RECENT_WINDOW, valid=None)
    inside = delay_keyframes <= RECENT_WINDOW
    valid = True if rule == 'any' else inside if rule == 'inside' else not inside
    return dict(rule=rule, window=RECENT_WINDOW, delay_keyframes=int(delay_keyframes), valid=bool(valid))
