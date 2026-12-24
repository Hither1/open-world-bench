"""Tier-2 memory probes in the Redpine world (docs/memory-dimensions.md).

One short episode per probe, in the same world as the Redpine tasks: the same
terrain, roads and facility architecture (built once per world seed and cached).
Probe fixtures (notice boards, name plaques, keypads, answer posts, caches,
lever boxes, gauges) stand at the courtyards as non-colliding posts, like the
working-memory fixtures of the Redpine tasks.

Every episode runs as a script of segments:

* **guided** segments: the environment's guide walks the character, reads boards
  and demonstrates devices. Agent actions are ignored. Each agent step returns one
  *keyframe*: an arrival, a reading, a demonstration, or every ``KEYFRAME_STEPS``
  primitive steps of walking. A guided segment therefore costs a model one
  decision per keyframe, not one per primitive step.
* **agent** segments: the agent acts with native actions under a step budget.
  The final agent segment is the scored test.

Probe content comes from generators keyed to (world seed, instance, family),
never the simulation RNG; the simulation RNG is seeded by the world seed only, so
every instance of every probe shares the same world. The per-world device rule of
the semantic family is keyed to the world seed alone, so it persists across
episodes. Scores are evaluator-only (``info['probe']``); no observation carries
correctness, answers or the scored-attempt state.
"""
from __future__ import annotations

from collections import Counter, deque
from copy import deepcopy
import hashlib
import json
import math

import numpy as np

from ..core.rng import REDPINE_SEED_TAG
from .redpine import RedpineEnv
from .redpine_reference import (FACILITIES, PADS, REFUSALS, SYMBOL_COLOURS, RedpineReferenceEnv,
                                  Y, plain)
from ..bench.probes import FAMILIES, RECENT_WINDOW, knob_key, knobs_for, validity
from ..core import blocks as B
from ..core.working_memory import WorkingMemoryProbe, probe_rng

WORLD_SEED = 7
KEYFRAME_STEPS = 30          # one walking keyframe per 6 simulated seconds
START_TIME = .28             # morning: probes end well before dusk
MAX_STEPS = 6000
REACH = 3.2

SYMBOLS = tuple(SYMBOL_COLOURS)                  # sun, wave, leaf, star, ring
PLACE_NAMES = ('Willow', 'Heron', 'Flint', 'Juniper', 'Otter', 'Bramble', 'Kestrel', 'Thistle', 'Copper',
               'Fern', 'Badger', 'Slate', 'Sorrel', 'Wren', 'Alder', 'Tansy', 'Moss', 'Lantern', 'Ash', 'Quarry')
ITEMS = ('copper lantern', 'blue rope', 'clay jug', 'iron key', 'reed basket', 'brass bell', 'wool blanket',
         'oak mallet', 'glass vial', 'tin whistle', 'linen map', 'stone idol', 'silver comb', 'hemp sack',
         'bone flute', 'amber bead')
ORDINALS = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh', 'eighth', 'ninth')
EFFECTS = ('the lamp lights', 'the bell rings', 'the flag rises', 'the gate unlatches', 'the horn sounds')
REQUESTS = ('light the lamp', 'ring the bell', 'raise the flag', 'unlatch the gate', 'sound the horn')
KEYPAD = tuple('0123456789')

# Fixture slots relative to a pad's centre (pad cell + 0.5): two rows of five posts
# in front of the stance, two side slots on the left (board, name plaque) and two
# on the right (cache, gauge). Every slot is in reach of the pad's centre.
ROW_DX = (-1.4, -.7, 0., .7, 1.4)
ROW_DZ = (-1.1, -1.9)
SLOTS = dict(board=(-2.2, -1.1), plaque=(-2.2, -1.9), cache=(2.2, -1.1), gauge=(2.2, -1.9))
FACE_YAW = 1.5 * math.pi       # facing -z, toward the rows
COLOURS = dict(board=(222, 208, 170), plaque=(120, 150, 176), cache=(112, 78, 46), gauge=(54, 58, 62),
               key=(70, 74, 78), answer=(176, 150, 110), reference=(240, 236, 220), beacon=(255, 64, 196),
               housing=(96, 112, 80))

# Narration formats (calibration agents parse these; models read them).
TEXT = dict(
    intro='The guided tour begins at the Reedbank start court.',
    walk='The guide leads you along the road.',
    arrive='You arrive at a courtyard.',
    plaque='Name plaque: {name} court.',
    board_wm='Dispatch board: the keypad code is {code}. Key it in at the keypad {where}.{rule}',
    event='A courier opens the crate at this court, locks a {item} inside, and leaves.',
    stash='The guide stashes a ration pack in this cache and closes the lid.',
    lever='At the {housing}, the guide pulls the {symbol} lever: {effect}.',
    gauge='The {machine} gauge reads {state}.',
    step='The guide pulls the {symbol} lever on the {machine}: {effect}.',
)


def stable_hash(*parts):
    return int(hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:8], 16)


class Guide:
    """The environment's own narrator-controller for guided segments (privileged,
    deterministic). It walks the course network with the reference controller's
    planner and fights off a monster that closes in, as the reference does."""

    def __init__(self, env):
        from ..bench.baselines.redpine_reference import RedpineReferencePolicy, neutral
        self.policy = RedpineReferencePolicy(env)
        self.neutral = neutral
        self.env = env

    def walk(self, pos):
        if (threat := self.policy.defend()) is not None:
            return threat
        return self.policy.navigate((pos[0], Y, pos[1]))

    def face(self, yaw):
        error = (yaw - self.env.agent.yaw + math.pi) % (2 * math.pi) - math.pi
        if abs(error) < .12:
            return None
        a = self.neutral()
        a['look'][0] = float(np.clip(error / .36, -1, 1))
        return a

    def approach(self, pos):
        return self.policy.steer((pos[0], Y, pos[2]))

    def command(self, name, tid=0):
        return self.policy.command(name, tid)

    def reset_path(self):
        self.policy.path = []
        self.policy.path_key = None


class RedpineProbeEnv(RedpineReferenceEnv):
    """A tier-2 memory probe episode. ``reset(seed=k)`` selects instance ``k``;
    the world is always generated from ``world_seed``."""

    presentation_kind = 'redpine_probe'
    _world_cache: dict = {}
    _layout_cache: dict = {}

    def __init__(self, family='working', instance=0, *, knobs=None, control=False, world_seed=WORLD_SEED,
                 render_enabled=False, keyframe_steps=KEYFRAME_STEPS):
        if family not in FAMILIES:
            raise ValueError(f'unknown probe family {family!r}; families: {sorted(FAMILIES)}')
        super().__init__('a', world_seed, render_enabled=render_enabled)
        self.family = family
        self.knobs = knobs_for(family, knobs)
        self.control = bool(control)
        self.world_seed = int(world_seed)
        self.instance = int(instance)
        self.keyframe_steps = int(keyframe_steps)
        self.cfg.max_steps = MAX_STEPS
        self.cfg.sim_cfg.start_time = START_TIME

    # ------------------------------------------------------------------ world
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.instance = int(seed)
        return super().reset(seed=self.world_seed, options=options)

    def _generate_world(self):
        """The Redpine task world, generated once per world seed and copied."""
        key = self.world_seed
        if key not in RedpineProbeEnv._world_cache:
            result = super()._generate_world()
            RedpineProbeEnv._world_cache[key] = (deepcopy(result), deepcopy(self.relief_summary))
        result, relief = RedpineProbeEnv._world_cache[key]
        self.relief_summary = deepcopy(relief)
        return deepcopy(result)

    def _walkable_mask(self):
        vox = self.world.vox
        solid = np.asarray(B.SOLID, bool)
        mask = solid[vox[:, 28, :]] & ~solid[vox[:, 29, :]] & ~solid[vox[:, 30, :]] & (vox[:, 29, :] != B.WATER)
        mask[[0, -1], :] = False
        mask[:, [0, -1]] = False
        return mask

    def _layout(self):
        """Usable pads (every slot clear, in reach and in sight of the pad centre),
        their place names and walking distances between them. Depends on the world only."""
        key = self.world_seed
        if key in RedpineProbeEnv._layout_cache:
            return RedpineProbeEnv._layout_cache[key]
        walk = self._walkable_mask()
        solid = np.asarray(B.SOLID, bool)
        usable = []
        for x, z in PADS:
            cx, cz = x + .5, z + .5
            if not walk[x, z]:
                continue
            spots = [(cx + dx, cz + dz) for dz in ROW_DZ for dx in ROW_DX] + [(cx + dx, cz + dz) for dx, dz in SLOTS.values()]
            eye = np.array((cx, Y + 1.6, cz))
            ok = True
            for px, pz in spots:
                i, k = int(math.floor(px)), int(math.floor(pz))
                if not solid[self.world.vox[i, 28, k]] or solid[self.world.vox[i, 29, k]] or solid[self.world.vox[i, 30, k]]:
                    ok = False
                    break
                target = np.array((px, Y + 1, pz))
                if np.linalg.norm(target - eye) > REACH - .05 or not self.world.line_of_sight(eye, target):
                    ok = False
                    break
            if ok:
                usable.append((x, z))
        names = {pad: PLACE_NAMES[i] for i, pad in enumerate(sorted(PADS))}
        distance = {}
        for pad in usable:
            distance[pad] = self._bfs(walk, pad, usable)
        layout = dict(pads=tuple(usable), names=names, distance=distance)
        RedpineProbeEnv._layout_cache[key] = layout
        return layout

    @staticmethod
    def _bfs(walk, start, goals):
        dist = np.full(walk.shape, -1, np.int32)
        dist[start] = 0
        queue = deque([start])
        while queue:
            x, z = queue.popleft()
            for nx, nz in ((x + 1, z), (x - 1, z), (x, z + 1), (x, z - 1)):
                if walk[nx, nz] and dist[nx, nz] < 0:
                    dist[nx, nz] = dist[x, z] + 1
                    queue.append((nx, nz))
        return {g: int(dist[g]) for g in goals if dist[g] >= 0}

    # ------------------------------------------------------------- fixtures
    def _fixture(self, kind, pad, pos, label, **data):
        tid = len(self.targets) + 1
        self.targets[tid] = dict(id=tid, milestone='probe', role=kind, kind=kind, pad=pad,
                                 pos=np.array(pos, float), symbol=label, label=label, **data)
        return tid

    @staticmethod
    def _slot(pad, name):
        dx, dz = SLOTS[name]
        return (pad[0] + .5 + dx, Y + 1, pad[1] + .5 + dz)

    @staticmethod
    def _row(pad, row, i):
        return (pad[0] + .5 + ROW_DX[i], Y + 1, pad[1] + .5 + ROW_DZ[row])

    def _place(self, pad):
        return f"{self.layout['names'][pad]} court"

    # ---------------------------------------------------------------- reset
    def _reset_mechanics(self):
        self.targets = {}
        self.completed = []
        self.milestones = []
        self.by_id = {}
        self.satchel = Counter()
        self.success = False
        self.storm = False
        self.drained = False
        self.held = None
        self.online = set()
        self.road_seen = set()
        self.wm = {}
        self.wm_world = {}
        self.wm_cue = None
        self.last_text = ''
        self.last_feedback = ''
        self._build_facilities()
        self.world.recompute_heightmaps()
        self.agent.pitch = -.08
        self.layout = self._layout()
        self.calls = 0
        self.narration = TEXT['intro']
        self.marks = {}
        self.machines = {}
        self.result = dict(done=False, solved=False)
        self.metrics = {}
        self.answer = {}
        self.beacon = None
        self.segments = []
        base = REDPINE_SEED_TAG + f'-probe/{self.world_seed}/{self.family}'
        self._rng = {name: probe_rng(self.instance, f'{base}/{name}') for name in ('content', 'tour', 'layout')}
        # Plaques at every usable pad: a place is identified by reading its name.
        for pad in self.layout['pads']:
            self._fixture('plaque', pad, self._slot(pad, 'plaque'), 'name plaque', text=TEXT['plaque'].format(name=self.layout['names'][pad]))
        getattr(self, f'_plan_{self.family}')()
        self.cursor = 0
        self.sub = {}
        self.phase = 'guided'
        self.test_started = None
        self.guide = Guide(self)
        self.agent_steps = 0

    # ------------------------------------------------------------ planning
    def _start_pad(self):
        return min(self.layout['pads'], key=lambda p: (p[0] - 24) ** 2 + (p[1] - 24) ** 2)

    def _tour(self, count, start, avoid=(), near=4):
        """``count`` distinct pads, each among the ``near`` nearest unvisited from the last."""
        rng = self._rng['tour']
        out, here = [], start
        taken = set(avoid) | {start}
        for _ in range(count):
            options = sorted((d, p) for p, d in self.layout['distance'][here].items() if p not in taken)
            if not options:
                raise RuntimeError('probe tour ran out of pads')
            pick = options[int(rng.integers(min(near, len(options))))][1]
            out.append(pick)
            taken.add(pick)
            here = pick
        return out

    def _retention(self, keyframes, start, avoid):
        """Walk legs through pads not in ``avoid`` until about ``keyframes`` keyframes
        have been planned (walking frames plus one arrival frame per leg)."""
        legs, here, planned = [], start, 0
        rng = self._rng['tour']
        while planned < keyframes:
            options = [p for p, d in sorted(self.layout['distance'][here].items(), key=lambda t: t[1])
                       if p not in avoid and p != here][:5]
            if not options:
                break
            pick = options[int(rng.integers(len(options)))]
            steps = self.layout['distance'][here][pick] * 1.4
            planned += int(steps // self.keyframe_steps) + 1
            legs.append(pick)
            here = pick
        return legs

    def _nearest_free(self, here, avoid, lo=0):
        options = [(d, p) for p, d in self.layout['distance'][here].items() if p not in avoid and d >= lo]
        return min(options)[1]

    def _walk(self, pad, say=None, mark=None):
        self.segments.append(dict(do='walk', pad=pad, say=say, mark=mark))

    def _read(self, tid, mark=None):
        self.segments.append(dict(do='read', tid=tid, mark=mark))

    def _operate(self, tid, mark=None, command='operate'):
        self.segments.append(dict(do='operate', tid=tid, mark=mark, command=command))

    def _say(self, text, mark=None):
        self.segments.append(dict(do='say', text=text, mark=mark))

    def _agent(self, task, instruction, budget, scored=True, **data):
        self.segments.append(dict(do='agent', task=task, instruction=instruction, budget=int(budget),
                                  scored=scored, **data))

    def _visit(self, pad, mark=None):
        """Walk to a pad and read its name plaque."""
        self._walk(pad)
        plaque = next(t for t, o in self.targets.items() if o['kind'] == 'plaque' and o['pad'] == pad)
        self._read(plaque, mark=mark)

    def _plan_working(self):
        k = self.knobs
        digits = [KEYPAD[int(i)] for i in self._rng['content'].permutation(10)[:k['load']]]
        kind = 'reverse' if k['transform'] == 'reverse' else 'hold'
        probe = WorkingMemoryProbe(probe=f'redpine-probe/working/{self.instance}', milestone='test', kind=kind,
                                   load=k['load'], items=tuple(digits),
                                   expected=tuple(reversed(digits)) if kind == 'reverse' else tuple(digits),
                                   control=self.control)
        self.wm['working'] = probe
        start = self._start_pad()
        board_pad = self._tour(1, start)[0]
        band = (22, 45) if k['gap'] == 1 else (50, 90)
        options = sorted(p for p, d in self.layout['distance'][board_pad].items() if band[0] <= d <= band[1] and p != start)
        keypad_pad = options[int(self._rng['layout'].integers(len(options)))]
        rule = ' Enter it reversed: last digit first.' if kind == 'reverse' else ''
        cue = TEXT['board_wm'].format(code=' '.join(digits), where=f'at {self._place(keypad_pad)}', rule=rule)
        board = self._fixture('board', board_pad, self._slot(board_pad, 'board'), 'notice board', text=cue)
        for i, d in enumerate(KEYPAD):
            self._fixture('key', keypad_pad, self._row(keypad_pad, i // 5, i % 5), f'key {d}', value=d)
        if self.control:
            self._fixture('reference', keypad_pad, self._slot(keypad_pad, 'board'), 'reference board', text=cue)
        self._walk(board_pad)
        self._read(board, mark='cue')
        self._visit(keypad_pad)
        self._agent('working', 'Enter the code from the dispatch board on this keypad, as the board said '
                    '(operate the keys one at a time).', 40 + 12 * k['load'])
        self.answer = dict(code=digits, expected=list(probe.expected), board=board_pad, keypad=keypad_pad)
        self.metrics.update(chance=10.0 ** -k['load'])

    def _plan_episodic(self):
        k = self.knobs
        rng = self._rng['content']
        items = [ITEMS[int(i)] for i in rng.permutation(len(ITEMS))]
        start = self._start_pad()
        tour = self._tour(k['events'], start)
        events = [dict(pad=pad, item=items[i], place=self._place(pad)) for i, pad in enumerate(tour)]
        lure = None
        if k['lure']:
            lure_pad = self._tour(1, tour[-1], avoid=tour)[0]
            lure = dict(pad=lure_pad, item=items[k['events']], place=self._place(lure_pad))
        query = int(rng.integers(k['events']))
        used = set(tour) | ({lure['pad']} if lure else set())
        for i, e in enumerate(events):
            self._visit(e['pad'])
            self._fixture('cache', e['pad'], self._slot(e['pad'], 'cache'), 'crate')
            self._say(TEXT['event'].format(item=e['item']), mark=f'event{i}')
        last = tour[-1]
        if lure:
            self._visit(lure['pad'])
            self._fixture('cache', lure['pad'], self._slot(lure['pad'], 'cache'), 'crate')
            self._say(TEXT['event'].format(item=lure['item']), mark='lure')
            last = lure['pad']
        legs = self._retention(k['delay'], last, used) if k['delay'] else []
        for pad in legs:
            self._walk(pad)
        test_pad = self._nearest_free(legs[-1] if legs else last, used | set(legs))
        seen = events + ([lure] if lure else [])
        target = events[query]
        if k['query'] == 'what':
            question = f"Which item did the courier lock away at {target['place']}?"
            correct, pool = target['item'], [e['item'] for e in seen]
        elif k['query'] == 'where':
            question = f"Where did the courier lock away the {target['item']}?"
            correct, pool = target['place'], [e['place'] for e in seen]
        else:
            question = f'Which item did you see locked away {ORDINALS[query]}?'
            correct, pool = target['item'], [e['item'] for e in seen]
        others = [v for v in pool if v != correct]
        lr = self._rng['layout']
        if lure and k['query'] != 'order':
            keep = [others.pop()]                     # the lure is always an option
        else:
            keep = []
        lr.shuffle(others)
        options = [correct] + keep + others[:max(0, 6 - 1 - len(keep))]
        lr.shuffle(options)
        for i, value in enumerate(options):
            self._fixture('answer', test_pad, self._row(test_pad, i // 5, i % 5), f'answer: {value}', value=value)
        if self.control:
            log = 'Courier log: ' + '; '.join(f"{ORDINALS[i]}, {e['item']} at {e['place']}" for i, e in enumerate(seen)) + '.'
            self._fixture('reference', test_pad, self._slot(test_pad, 'board'), 'reference board', text=log)
        self._visit(test_pad)
        self._agent('episodic', question + ' Answer by operating the matching answer post. Only your first answer counts.', 60)
        self.query_mark = f'event{query}'
        self.answer = dict(correct=correct, options=options, query=query, events=events, lure=lure, test=test_pad,
                           retention=legs)
        self.metrics.update(chance=1 / len(options))

    def _plan_spatial(self):
        k = self.knobs
        start = self._start_pad()
        tour = self._tour(1 + k['route'], start)
        stash = tour[0]
        pads = self.layout['pads'] if k['decoys'] else [stash]
        caches = {pad: self._fixture('cache', pad, self._slot(pad, 'cache'), 'cache', stash=pad == stash) for pad in pads}
        if self.control:
            self.beacon = self._slot(stash, 'cache')
        for i, pad in enumerate(tour):
            self._visit(pad)
            if pad == stash:
                self._operate(caches[pad], mark='stash', command='interact')
        legs = self._retention(k['delay'], tour[-1], set(tour)) if k['delay'] else []
        for pad in legs:
            self._walk(pad)
        end = legs[-1] if legs else tour[-1]
        cells = self.layout['distance'][end][stash]
        self._agent('spatial', 'Go back to the cache where the guide stashed the ration pack and take it '
                    '(interact with the cache). Every courtyard has an identical cache.' if k['decoys'] else
                    'Go back to the cache where the guide stashed the ration pack and take it (interact with the cache).',
                    int(2.5 * cells / .72) + 150)
        self.answer = dict(stash=stash, start=end, path_cells=cells, tour=tour, retention=legs)
        self.metrics.update(chance=None)

    @staticmethod
    def _derangement(rng, n, base):
        while True:
            perm = [int(i) for i in rng.permutation(n)]
            if all(perm[i] != base[i] for i in range(n)):
                return perm

    def world_rule(self, housing='signal box'):
        """symbol -> effect for a device family: keyed to the world seed only, so it
        is the same in every episode and instance of this world."""
        rng = probe_rng(self.world_seed, REDPINE_SEED_TAG + '-probe/semantic/signal box')
        base = [int(i) for i in rng.permutation(len(EFFECTS))]
        if housing == 'pump box':
            other = probe_rng(self.world_seed, REDPINE_SEED_TAG + '-probe/semantic/pump box')
            base = self._derangement(other, len(EFFECTS), base)
        return {SYMBOLS[i]: EFFECTS[base[i]] for i in range(len(SYMBOLS))}

    def _box(self, pad, housing, symbols, rng, scored=False):
        group = f'{housing}@{pad[0]},{pad[1]}'
        order = [symbols[int(i)] for i in rng.permutation(len(symbols))]
        tids = {s: self._fixture('lever', pad, self._row(pad, 0, i), f'{s} lever', symbol_name=s, group=group)
                for i, s in enumerate(order)}
        self._fixture('housing', pad, self._slot(pad, 'board'), f'{housing} housing',
                      text=f'A {housing}: {len(symbols)} coloured levers.', group=group)
        self.machines[group] = dict(kind='box', housing=housing, rule=self.world_rule(housing), scored=scored)
        return group, tids

    def _plan_semantic(self):
        k = self.knobs
        content, layout = self._rng['content'], self._rng['layout']
        symbols = [SYMBOLS[int(i)] for i in content.permutation(len(SYMBOLS))[:k['roles']]]
        start = self._start_pad()
        demos = k['exposures'] + k['conflict']
        pads = self._tour(demos, start) if demos else []
        housings = ['signal box'] * k['exposures']
        if k['conflict']:
            housings.insert(int(layout.integers(len(housings) + 1)), 'pump box')
        for pad, housing in zip(pads, housings):
            self._visit(pad)
            group, tids = self._box(pad, housing, symbols, layout)
            rule = self.machines[group]['rule']
            for s in [symbols[int(i)] for i in layout.permutation(len(symbols))]:
                self._operate(tids[s], mark=f'demo:{s}' if housing == 'signal box' else None)
        last = pads[-1] if pads else start
        legs = self._retention(k['delay'], last, set(pads)) if k['delay'] else []
        for pad in legs:
            self._walk(pad)
        test_pad = self._nearest_free(legs[-1] if legs else last, set(pads) | set(legs) | {start})
        group, tids = self._box(test_pad, 'signal box', symbols, layout, scored=True)
        rule = self.world_rule('signal box')
        asked = [symbols[int(i)] for i in content.permutation(len(symbols))[:min(k['queries'], len(symbols))]]
        requests = [REQUESTS[EFFECTS.index(rule[s])] for s in asked]
        if self.control:
            legend = 'Legend: ' + '; '.join(f'{s} lever, {rule[s]}' for s in symbols) + '.'
            self._fixture('reference', test_pad, self._slot(test_pad, 'gauge'), 'legend plate', text=legend)
        self._visit(test_pad)
        self._agent('semantic', '', 30 + 25 * len(asked), group=group, requests=requests, asked=asked)
        self.query_mark = f'demo:{asked[0]}'
        self.answer = dict(rule=rule, symbols=symbols, asked=asked, requests=requests, demos=pads, housings=housings,
                           test=test_pad)
        self.metrics.update(chance=1 / len(symbols), answers=[])

    def _machine(self, pad, kind, sequence, warmup, gauge, rng, scored=False):
        group = f'{kind}@{pad[0]},{pad[1]}'
        symbols = sorted(set(sequence) | ({warmup} if warmup else set()))
        layout = [symbols[int(i)] for i in rng.permutation(len(symbols))]
        tids = {s: self._fixture('lever', pad, self._row(pad, 0, i), f'{s} lever', symbol_name=s, group=group)
                for i, s in enumerate(layout)}
        self._fixture('gauge', pad, self._slot(pad, 'gauge'), f'gauge ({gauge})', group=group,
                      text=TEXT['gauge'].format(machine=kind, state=gauge))
        self._fixture('housing', pad, self._slot(pad, 'board'), f'{kind} housing',
                      text=f'A {kind} with {len(symbols)} coloured levers and a gauge.', group=group)
        expected = ([warmup] if warmup and gauge == 'cold' else []) + list(sequence)
        self.machines[group] = dict(kind='machine', machine=kind, expected=expected, progress=0, running=False,
                                    trips=0, scored=scored, gauge=gauge)
        return group, tids

    def _plan_procedural(self):
        k = self.knobs
        content, layout = self._rng['content'], self._rng['layout']
        perm = [SYMBOLS[int(i)] for i in content.permutation(len(SYMBOLS))]
        sequence, warmup = perm[:k['steps']], perm[k['steps']] if k['branch'] and k['steps'] < 5 else None
        if k['branch'] and warmup is None:
            raise ValueError('branch=1 needs steps <= 4 (one lever is the warm-up)')
        gauges = ['cold', 'warm'] if k['branch'] else ['warm']
        if k['branch'] and content.integers(2):
            gauges.reverse()
        test_gauge = ('cold' if content.integers(2) else 'warm') if k['branch'] else 'warm'
        start = self._start_pad()
        demos = self._tour(len(gauges), start)
        for pad, gauge in zip(demos, gauges):
            self._visit(pad)
            group, tids = self._machine(pad, 'pump', sequence, warmup, gauge, layout)
            gauge_tid = next(t for t, o in self.targets.items() if o['kind'] == 'gauge' and o['group'] == group)
            self._read(gauge_tid)
            for s in self.machines[group]['expected']:
                self._operate(tids[s], mark='demo_end')
        used = set(demos)
        here = demos[-1]
        if k['practice']:
            pad = self._nearest_free(here, used | {start})
            practice_gauge = test_gauge if not k['branch'] else ('warm' if test_gauge == 'cold' else 'cold')
            group, _ = self._machine(pad, 'pump', sequence, warmup, practice_gauge, layout)
            self._visit(pad)
            self._agent('practice', 'Practice: start this pump.', 30 + 15 * (k['steps'] + 1), scored=False, group=group)
            used.add(pad)
            here = pad
        if k['interference']:
            pad = self._nearest_free(here, used | {start})
            mill = list(sequence)
            while mill == list(sequence):
                mill = [sequence[int(i)] for i in layout.permutation(len(sequence))]
            group, tids = self._machine(pad, 'mill', mill, None, 'warm', layout)
            self._visit(pad)
            for s in mill:
                self._operate(tids[s])
            used.add(pad)
            here = pad
        legs = self._retention(k['delay'], here, used) if k['delay'] else []
        for pad in legs:
            self._walk(pad)
        test_pad = self._nearest_free(legs[-1] if legs else here, used | set(legs) | {start})
        group, _ = self._machine(test_pad, 'pump', sequence, warmup, test_gauge, layout, scored=True)
        if self.control:
            steps = ', '.join(f'{s} lever' for s in self.machines[group]['expected'])
            text = f'Placard: with the gauge reading {test_gauge}, pull {steps}, in that order.'
            self._fixture('reference', test_pad, self._slot(test_pad, 'cache'), 'placard', text=text)
        self._visit(test_pad)
        self._agent('procedural', 'Start this pump (operate its levers).', 40 + 20 * (k['steps'] + 1), group=group)
        self.query_mark = 'demo_end'
        self.answer = dict(sequence=sequence, warmup=warmup, gauges=gauges, test_gauge=test_gauge,
                           expected=self.machines[group]['expected'], demos=demos, test=test_pad)
        self.metrics.update(chance=None)

    # --------------------------------------------------------- interaction
    def _dispatch(self, command, ingredients, action):
        self.last_text = ''
        tid = int(action['target'])
        if command in ('inspect', 'operate', 'interact', 'grip', 'install') and tid:
            obj = self.targets.get(tid)
            if obj is None:
                return self._fail('unknown interaction target')
            if not self._reachable(obj['pos']):
                return self._fail('target out of reach or occluded', target=tid)
            if command == 'inspect':
                self.last_text = obj.get('text') or self._describe(obj)
                return [dict(type='fixture_read', target=tid, kind=obj['kind'], say='you read it')]
            if command in ('grip', 'install'):
                return self._fail('cannot grip target' if command == 'grip' else 'not an installation socket')
            return self._use(obj)
        if command in ('drag', 'drop'):
            return self._fail('no held magnetic body')
        return RedpineEnv._dispatch(self, command, ingredients, action)

    def _describe(self, obj):
        return {'key': f"A keypad key marked {obj.get('value')}.", 'answer': f"An answer post marked '{obj.get('value')}'.",
                'lever': f"A {obj.get('symbol_name')} lever.", 'cache': 'A wooden cache with a lid.',
                'crate': 'A crate.'}.get(obj['kind'], obj['label'])

    def _segment(self):
        return self.segments[self.cursor] if self.cursor < len(self.segments) else None

    def _scored(self, task):
        seg = self._segment()
        return self.phase == 'agent' and seg is not None and seg['task'] == task

    def _use(self, obj):
        kind, tid = obj['kind'], obj['id']
        if kind == 'key':
            if not self._scored('working'):
                return [dict(type='probe_noop', target=tid, say='the key clicks; nothing is armed yet')]
            p = self.wm['working']
            events = p.enter(obj['value'], self.calls, self.elapsed) or [dict(type='probe_noop', target=tid)]
            for e in events:
                if e['type'] == 'wm_entry':
                    e['say'] = 'the key clicks'
                elif e['type'] == 'wm_attempt':
                    e['say'] = 'the keypad chimes and unlocks' if e['correct'] else 'the keypad buzzes and clears'
                    if e['correct']:
                        self._finish_segment()
            return events
        if kind == 'answer':
            if not self._scored('episodic'):
                return [dict(type='probe_noop', target=tid, say='nothing happens')]
            if 'answered' not in self.metrics:
                correct = obj['value'] == self.answer['correct']
                self.metrics.update(answered=obj['value'], correct=bool(correct))
                self._finish_segment()
            return [dict(type='probe_answer', target=tid, say='the clerk notes your answer')]
        if kind in ('cache', 'crate'):
            if kind == 'crate':
                return [dict(type='probe_noop', target=tid, say='the crate is locked')]
            if self.phase == 'guided':
                if obj.get('stash'):
                    self.result['stashed'] = True
                    return [dict(type='probe_stash', target=tid, say=TEXT['stash'][:-1])]
                return [dict(type='probe_noop', target=tid, say='an empty cache')]
            if not self._scored('spatial'):
                return [dict(type='probe_noop', target=tid, say='an empty cache')]
            opened = self.metrics.setdefault('caches_opened', [])
            pad = list(obj['pad'])
            first = not opened
            if pad not in opened:
                opened.append(pad)
            if obj.get('stash'):
                if first:
                    self.metrics['first_cache_correct'] = True
                self.metrics['retrieved'] = True
                self._finish_segment()
                return [dict(type='probe_retrieved', target=tid, say='you take the ration pack from the cache')]
            if first:
                self.metrics['first_cache_correct'] = False
            return [dict(type='probe_empty', target=tid, say='the cache is empty')]
        if kind == 'lever':
            machine = self.machines[obj['group']]
            s = obj['symbol_name']
            if machine['kind'] == 'box':
                effect = machine['rule'][s]
                events = [dict(type='probe_lever', target=tid, symbol=s, effect=effect, say=effect)]
                if machine['scored'] and self._scored('semantic'):
                    seg = self._segment()
                    answers = self.metrics['answers']
                    q = len(answers)
                    if q < len(seg['asked']):
                        answers.append(dict(request=seg['requests'][q], pulled=s, correct=s == seg['asked'][q]))
                        if len(answers) == len(seg['asked']):
                            self._finish_segment()
                return events
            if machine['running']:
                return [dict(type='probe_noop', target=tid, say=f"the {machine['machine']} is already running")]
            expected = machine['expected']
            if s == expected[machine['progress']]:
                machine['progress'] += 1
                if machine['progress'] == len(expected):
                    machine['running'] = True
                    say = f"the {s} lamp lights; the {machine['machine']} starts and runs steadily"
                    seg = self._segment()
                    if self.phase == 'agent' and seg and seg.get('group') == obj['group']:
                        self._finish_segment()
                    return [dict(type='probe_running', target=tid, symbol=s, say=say)]
                return [dict(type='probe_step', target=tid, symbol=s, say=f'the {s} lamp lights')]
            machine['progress'] = 0
            machine['trips'] += 1
            return [dict(type='probe_trip', target=tid, symbol=s,
                         say=f"the {machine['machine']} shudders, trips and resets: every lamp goes out")]
        return [dict(type='probe_noop', target=tid, say='nothing happens')]

    def _feedback(self, command, tid, events):
        said = []
        for e in events:
            if e['type'] == 'action_failed':
                said.append(REFUSALS.get(e.get('reason', ''), 'nothing happens'))
            elif e.get('say'):
                said.append(e['say'])
        obj = self.targets.get(tid)
        name = f"{command} {tid}" + (f":{obj['label']}" if obj else '') if tid else command
        return f"Last interaction: {name} -> {'; '.join(said) or 'nothing happens'}."

    # ------------------------------------------------------------- phases
    def _finish_segment(self):
        self.sub['finished'] = True

    def _mark(self, name):
        if name:
            self.marks[name] = dict(keyframe=self.calls, steps=self.steps, seconds=round(self.elapsed, 6))

    def _guide_action(self):
        """The guide's next primitive action, and the keyframe narration if this
        action completes a keyframe (decided after the step; see step())."""
        seg, sub = self._segment(), self.sub
        g = self.guide
        if seg['do'] == 'walk':
            cx, cz = seg['pad'][0] + .5, seg['pad'][1] + .5
            sub['n'] = sub.get('n', 0) + 1
            if sub['n'] > 2500:
                raise RuntimeError(f"probe guide stuck walking to {seg['pad']} from {self.agent.pos}")
            if not sub.get('arrived'):
                if np.linalg.norm(self.agent.pos[[0, 2]] - (cx, cz)) < .45:
                    sub['arrived'] = True
                    g.reset_path()
                else:
                    return g.walk((cx, cz))
            turn = g.face(FACE_YAW)
            if turn is not None and sub.get('turns', 0) < 12:
                sub['turns'] = sub.get('turns', 0) + 1
                return turn
            sub['ready'] = True
            return g.neutral()
        if seg['do'] in ('read', 'operate'):
            obj = self.targets[seg['tid']]
            sub['n'] = sub.get('n', 0) + 1
            if sub['n'] > 60:
                raise RuntimeError(f"probe guide cannot reach fixture {seg['tid']} ({obj['label']})")
            if not self._reachable(obj['pos']):
                return g.approach(obj['pos'])
            sub['ready'] = True
            name = 'inspect' if seg['do'] == 'read' else seg.get('command', 'operate')
            return g.command(name, seg['tid'])
        if seg['do'] == 'say':
            sub['ready'] = True
            return g.face(FACE_YAW) or g.neutral()
        raise AssertionError(seg)

    def _keyframe_text(self, seg):
        if seg['do'] == 'walk':
            return seg['say'] or TEXT['arrive']
        if seg['do'] == 'read':
            return self.last_text
        if seg['do'] == 'operate':
            obj = self.targets[seg['tid']]
            said = '; '.join(e['say'] for e in self._last_events if e.get('say')) or 'nothing happens'
            if obj['kind'] == 'lever':
                machine = self.machines[obj['group']]
                if machine['kind'] == 'box':
                    return TEXT['lever'].format(housing=machine['housing'], symbol=obj['symbol_name'], effect=said)
                return TEXT['step'].format(symbol=obj['symbol_name'], machine=machine['machine'], effect=said)
            return said[0].upper() + said[1:] + '.'
        return seg['text']

    def _advance(self):
        self.cursor += 1
        self.sub = {}
        self.guide.reset_path()
        seg = self._segment()
        if seg is None:
            self._end_probe()
            return
        if seg['do'] == 'agent':
            self.phase = 'agent'
            self.agent_steps = 0
            self.last_feedback = ''
            self.last_text = ''
            if seg['scored']:
                self.test_started = dict(keyframe=self.calls, steps=self.steps, seconds=round(self.elapsed, 6))
        else:
            self.phase = 'guided'

    def _end_probe(self):
        self.phase = 'done'
        self.result['done'] = True
        self.result.update(self._score())
        self.success = bool(self.result['solved'])

    def step(self, action):
        if self._ended:
            return super().step(action)        # raises ResetNeeded
        self.calls += 1
        self.narration = ''
        total, events = 0.0, []
        terminated = truncated = False
        if self.phase == 'guided':
            rgb, self.cfg.obs_rgb = self.cfg.obs_rgb, False     # render once, at the keyframe
            try:
                self._guided(events)
            finally:
                self.cfg.obs_rgb = rgb
            terminated, truncated = self._ended_flags
            total = sum(self._rewards)
        elif self.phase == 'agent':
            obs, reward, terminated, truncated, info = RedpineEnv.step(self, action)
            total += reward
            events += info['events']
            self.agent_steps += 1
            seg = self._segment()
            if self.sub.get('finished') or self.agent_steps >= seg['budget']:
                if not self.sub.get('finished'):
                    self.metrics.setdefault('budget_exhausted', []).append(seg['task'])
                self.narration = 'Your turn is over.' if seg['scored'] else 'Practice is over. The guide leads on.'
                if not seg['scored']:
                    self._record_practice(seg)
                self._advance()
        else:
            raise AssertionError(self.phase)
        if self.phase == 'done':
            terminated = True
            total += 1.0 if self.result['solved'] else 0.0
        self._ended = bool(terminated or truncated)
        if truncated and not self.result['done']:
            self.result.update(self._score(), done=True, truncated=True)
        return self._observation(), float(total), bool(terminated), bool(truncated), self._info(events)

    def _guided(self, events):
        """Run the guide until the next keyframe (or the episode ends)."""
        self._rewards, self._ended_flags = [], (False, False)
        while True:
            seg = self._segment()
            guide_action = self._guide_action()
            _, reward, terminated, truncated, info = RedpineEnv.step(self, guide_action)
            self._last_events = info['events']
            self._rewards.append(reward)
            events += info['events']
            self._ended_flags = (terminated, truncated)
            walking = seg['do'] == 'walk' and not self.sub.get('ready')
            if self.sub.get('ready'):
                self._mark(seg.get('mark'))
                self.narration = self._keyframe_text(seg)
                self._advance()
                return
            if walking and self.sub['n'] % self.keyframe_steps == 0:
                self.narration = TEXT['walk']
                return
            if terminated or truncated:
                return

    def _record_practice(self, seg):
        machine = self.machines[seg['group']]
        self.metrics['practice'] = dict(solved=machine['running'], trips=machine['trips'],
                                        first_attempt_correct=machine['running'] and machine['trips'] == 0,
                                        steps=self.agent_steps)

    def _task_outcome(self, events):
        return False, 0.0

    # ------------------------------------------------------------- scoring
    def _score(self):
        f, m = self.family, self.metrics
        out = dict(solved=False)
        if f == 'working':
            p = self.wm['working']
            out.update(solved=p.solved, first_attempt_correct=p.first_attempt_correct, attempts=p.attempts,
                       working_memory=p.summary())
        elif f == 'episodic':
            out.update(solved=bool(m.get('correct')), correct=bool(m.get('correct')), answered=m.get('answered'))
        elif f == 'spatial':
            seg_steps = self.agent_steps if self.phase in ('agent', 'done') else None
            out.update(solved=bool(m.get('retrieved')), first_cache_correct=m.get('first_cache_correct'),
                       caches_opened=m.get('caches_opened', []), test_steps=seg_steps,
                       shortest_steps=int(math.ceil(self.answer['path_cells'] / .72)))
        elif f == 'semantic':
            answers = m.get('answers', [])
            asked = len(self.answer['asked'])
            out.update(solved=len(answers) == asked and all(a['correct'] for a in answers),
                       query_accuracy=sum(a['correct'] for a in answers) / asked, answers=answers)
        elif f == 'procedural':
            group = next(g for g, mach in self.machines.items() if mach.get('scored'))
            mach = self.machines[group]
            out.update(solved=mach['running'], first_attempt_correct=mach['running'] and mach['trips'] == 0,
                       trips=mach['trips'])
            if 'practice' in m:
                out['practice'] = m['practice']
        return out

    def primary_determined(self):
        """Evaluator-side: whether the primary score can no longer change."""
        if self.result['done']:
            return True
        f, m = self.family, self.metrics
        if f == 'working':
            return self.wm['working'].first_attempt_correct is not None
        if f == 'episodic':
            return 'answered' in m
        if f == 'spatial':
            return 'first_cache_correct' in m
        if f == 'procedural':
            mach = next(mach for mach in self.machines.values() if mach.get('scored'))
            return mach['running'] or mach['trips'] > 0
        return False

    def delay(self):
        """Keyframes, primitive steps and seconds between the queried exposure and the test start."""
        mark = self.marks.get(getattr(self, 'query_mark', None) or {'working': 'cue', 'spatial': 'stash'}.get(self.family))
        if mark is None or self.test_started is None:
            return None
        return {k: round(self.test_started[k] - mark[k], 6) for k in ('keyframe', 'steps', 'seconds')}

    def probe_summary(self):
        """Evaluator-only: never part of an observation."""
        spec = FAMILIES[self.family]
        delay = self.delay()
        summary = dict(family=self.family, dimension=spec.dimension, knobs=dict(self.knobs), knob_key=knob_key(self.knobs),
                       control=self.control, instance=self.instance, world_seed=self.world_seed,
                       primary=spec.primary, phase=self.phase, done=self.result['done'],
                       delay=delay, validity=validity(self.family, delay['keyframe'] if delay else None),
                       recent_window=RECENT_WINDOW, chance=self.metrics.get('chance'), answer=self.answer)
        summary.update({k: v for k, v in self.result.items() if k != 'done'})
        if self.result['done']:
            summary['score'] = float(bool(summary.get(spec.primary))) if spec.primary != 'query_accuracy' \
                else float(summary.get('query_accuracy') or 0.)
        return summary

    # ---------------------------------------------------------- observation
    def _instruction(self):
        seg = self._segment()
        if seg is None or seg['do'] != 'agent':
            return ''
        if seg['task'] == 'semantic':
            q = len(self.metrics['answers'])
            if q < len(seg['requests']):
                return f"Use this signal box to {seg['requests'][q]} (operate one lever). Only your first lever counts."
        return seg['instruction']

    def _observation(self):
        obs = RedpineEnv._observation(self)
        visible = [f"{tid}:{o['label']}" for tid, o in self.targets.items() if self._reachable(o['pos'])]
        if self.phase == 'guided':
            head = f'Guided tour (your actions are ignored until it is your turn). {self.narration}'
        elif self.phase == 'agent':
            seg = self._segment()
            left = seg['budget'] - self.agent_steps
            head = f'{self.narration} Your turn: {self._instruction()} Primitive actions left: {left}.'
        else:
            head = f'{self.narration} The probe is over.'
        acting = self.phase == 'agent'
        parts = (head, 'Nearby: ' + ', '.join(visible) if visible else '',
                 self.last_feedback.strip() if acting else '', self.last_text if acting else '')
        obs['text'] = ' '.join(p.strip() for p in parts if p.strip())[:1024]
        return obs

    def _info(self, events):
        out = RedpineEnv._info(self, events)
        out.update(success=self.success, phase=self.phase, probe=self.probe_summary())   # evaluator-only
        return out

    def state_digest(self):
        data = dict(family=self.family, knobs=self.knobs, control=self.control, instance=self.instance,
                    world_seed=self.world_seed, steps=self.steps, calls=self.calls, elapsed=self.elapsed,
                    agent=vars(self.agent).copy(), cursor=self.cursor, phase=self.phase, sub=self.sub,
                    machines=self.machines, metrics=self.metrics, marks=self.marks, result=self.result,
                    wm={k: p.state() for k, p in sorted(self.wm.items())},
                    terrain=hashlib.sha256(self.world.vox.tobytes()).hexdigest(),
                    rng=self.np_random.bit_generator.state, weather=vars(self.elements.climate),
                    npcs=[vars(n) for n in self.npcs.npcs if n.alive], riding=self.riding.state(),
                    orchard=self.orchard.state(), plants=self.gameplay.plants)
        data['agent']['inventory'] = self.agent.inventory.to_dict()
        data['agent']['effects'] = [vars(e) for e in self.agent.effects]
        return hashlib.sha256(json.dumps(plain(data), sort_keys=True, default=str).encode()).hexdigest()

    # ---------------------------------------------------------- presentation
    def _extra_entities(self):
        """Policy-view impostors for probe fixtures (presentation only; no collision)."""
        out = RedpineEnv._extra_entities(self)
        for obj in self.targets.values():
            x, y, z = (float(v) for v in obj['pos'])
            kind = obj['kind']
            if kind == 'lever':
                colour, h, r = SYMBOL_COLOURS[obj['symbol_name']], 1.05, .13
            elif kind in ('board', 'reference', 'housing'):
                colour, h, r = COLOURS['reference' if kind == 'reference' else 'housing' if kind == 'housing' else 'board'], .95, .45
            elif kind == 'plaque':
                colour, h, r = COLOURS['plaque'], .8, .3
            elif kind in ('cache', 'crate'):
                colour, h, r = COLOURS['cache'], .6, .38
            elif kind == 'gauge':
                colour = (60, 110, 220) if 'cold' in obj['label'] else (220, 120, 50)
                h, r = .7, .22
            else:
                colour, h, r = COLOURS['key' if kind == 'key' else 'answer'], 1.0, .13
            out.append(dict(pos=(x, y - 1 + h / 2, z), radius=r, height=h, shape='box', color=colour,
                            semantic=B.SEM_INTERACTIVE))
        if self.beacon is not None:
            x, y, z = self.beacon
            out.append(dict(pos=(x, y + 5, z), radius=.25, height=10., shape='box', color=COLOURS['beacon'],
                            semantic=B.SEM_INTERACTIVE))
        return out

    def presentation_meshes(self, batch):
        """Minimal Cycles stand-ins for the fixtures (not yet art-directed; see docs)."""
        for obj in self.targets.values():
            batch.box(obj['pos'] - (0, .35, 0), (.3, .7, .3), (.39, .31, .21))

    def presentation_lights(self):
        return []

    def presentation_camera(self):
        focus = self.agent.pos.astype(float) + (0, 1, 0)
        return focus + (-11, 9, -13), focus

    @property
    def current(self):
        return None
