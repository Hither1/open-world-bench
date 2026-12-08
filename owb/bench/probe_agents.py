"""Scripted calibration agents for the tier-2 memory probes (docs/memory-dimensions.md).

They are not models and not baselines to rank against. Each has an explicit,
controlled memory over the observations it was shown, and otherwise acts
competently, so a probe can be checked before any model runs:

* ``perfect``   keeps every observation: the probe must be solvable (score near 1).
* ``none``      keeps nothing but the current observation: the score must sit at chance.
* ``window:k``  keeps the last k observations, like a recent-context window: scores
                should fall once the measured delay exceeds k.
* ``span:k``    keeps every observation but at most k content items (code digits,
                events, lever facts, procedure steps; the oldest are dropped first):
                scores should fall once the load exceeds k.

Memory content comes only from observation text and the position sensor at each
observation. The spatial agent walks to a remembered position with the privileged
reference path planner: navigation is not what these agents calibrate.
"""
from __future__ import annotations

import re

import numpy as np

from ..core.working_memory import probe_rng
from ..env.wildlands_probes import EFFECTS, ORDINALS, REQUESTS
from ..env.wildlands_reference import COMMANDS, Y

NEARBY = re.compile(r'(\d+):(.+?)(?=, \d+:|$)')
CODE = re.compile(r'Dispatch board: the keypad code is ([\d ]+)\. Key it in')
PLAQUE = re.compile(r'Name plaque: (.+? court)\.')
EVENT = re.compile(r'locks an? (.+?) inside')
LEVER = re.compile(r'At the (signal box|pump box), the guide pulls the (\w+) lever: (.+?)\.')
GAUGE = re.compile(r'The (\w+) gauge reads (\w+)\.')
STEP = re.compile(r'The guide pulls the (\w+) lever on the (\w+): ')


def nearby(text):
    part = text.split('Nearby: ', 1)
    if len(part) < 2:
        return {}
    body = re.split(r' Last interaction:', part[1])[0]
    return {int(tid): label.strip() for tid, label in NEARBY.findall(body)}


class MemoryAgent:
    def __init__(self, env, memory='perfect', seed=0):
        self.env = env
        self.memory = memory
        kind, _, size = memory.partition(':')
        if kind not in ('perfect', 'none', 'window', 'span'):
            raise ValueError(memory)
        self.kind, self.size = kind, int(size) if size else None
        self.log = []                      # (text, position) per observation, in order
        self.rng = probe_rng(seed, f'calibration-agent/{memory}')
        self.plan = []
        self.state = {}

    # ------------------------------------------------------------ memory
    def observe(self, obs):
        self.log.append((obs['text'], np.asarray(obs['proprio'][:3], float).copy()))

    def recalled(self):
        """The observations this agent can still use (always including the current one)."""
        if self.kind in ('perfect', 'span'):
            return self.log
        if self.kind == 'none':
            return self.log[-1:]
        return self.log[-self.size:]

    def _capped(self, items):
        return items[-self.size:] if self.kind == 'span' else items

    # ------------------------------------------------------------ acting
    def act(self, obs):
        self.observe(obs)
        text = obs['text']
        if 'Your turn:' not in text:
            return self._none()
        handler = getattr(self, f'_{self.env.family}')
        return handler(text)

    def _none(self):
        from .baselines.wildlands_reference import neutral
        return neutral()

    def _command(self, name, tid):
        a = self._none()
        a['command'] = COMMANDS.index(name)
        a['target'] = int(tid)
        return a

    def _choice(self, values):
        values = list(values)
        return values[int(self.rng.integers(len(values)))]

    # working memory -------------------------------------------------------
    def _working(self, text):
        if 'sequence' not in self.state:
            code = None
            for t, _ in self.recalled():
                if (m := CODE.search(t)):
                    code = m.group(1).split()
                    if 'reversed' in t:
                        code = code[::-1]
            if code is not None and self.kind == 'span':
                code = code[:self.size] + [self._choice('0123456789') for _ in code[self.size:]]
            self.state['sequence'] = code or []
            self.state['i'] = 0
        keys = {label[4:]: tid for tid, label in nearby(text).items() if label.startswith('key ')}
        seq, i = self.state['sequence'], self.state['i']
        digit = seq[i] if i < len(seq) else self._choice(sorted(keys))
        self.state['i'] = i + 1
        return self._command('operate', keys[digit])

    # episodic ------------------------------------------------------------
    def _events(self):
        """(place, item) pairs in the order seen; a place is the last plaque read before the event."""
        place, events = None, []
        for t, _ in self.recalled():
            if (m := PLAQUE.search(t)):
                place = m.group(1)
            if (m := EVENT.search(t)) and 'Guided tour' in t:
                events.append((place, m.group(1)))
        return self._capped(events), len(self.recalled()) == len(self.log)

    def _episodic(self, text):
        options = {label[len('answer: '):]: tid for tid, label in nearby(text).items() if label.startswith('answer: ')}
        events, complete = self._events()
        answer = None
        if (m := re.search(r'lock away at (.+? court)\?', text)):
            answer = next((item for place, item in events if place == m.group(1)), None)
        elif (m := re.search(r'lock away the (.+?)\?', text)):
            answer = next((place for place, item in events if item == m.group(1)), None)
        elif (m := re.search(r'locked away (\w+)\?', text)):
            n = ORDINALS.index(m.group(1))
            # Ordinal position is only known if the memory still reaches back to the first event.
            if complete and self.kind != 'span' and n < len(events):
                answer = events[n][1]
        if answer not in options:
            answer = self._choice(sorted(options))
        return self._command('operate', options[answer])

    # spatial -------------------------------------------------------------
    def _spatial(self, text):
        caches = [tid for tid, label in nearby(text).items() if label == 'cache']
        tried = self.state.setdefault('tried', set())
        if 'goal' not in self.state:
            goal = None
            recalled = self.recalled()
            for t, pos in recalled:
                if 'stashes a ration pack' in t:
                    goal = pos
            if goal is None:
                # Guess among courtyards this agent remembers reading; otherwise any courtyard.
                seen = [pos for t, pos in recalled if PLAQUE.search(t) and 'Your turn' not in t]
                pads = [np.array((x + .5, Y, z + .5)) for x, z in self.env.layout['pads']]
                goal = self._choice(seen) if seen else self._choice(pads)
            self.state['goal'] = goal
            from .baselines.wildlands_reference import WildlandsReferencePolicy
            self.state['nav'] = WildlandsReferencePolicy(self.env)
        here = self.env.agent.pos
        goal = self.state['goal']
        gap = np.linalg.norm((here - goal)[[0, 2]])
        fresh = [tid for tid in caches if tid not in tried]
        if gap < 1.5 and fresh:
            tried.add(fresh[0])
            return self._command('interact', fresh[0])
        if gap < .6:
            # Wrong place: fall back to another remembered or random courtyard.
            pads = [np.array((x + .5, Y, z + .5)) for x, z in self.env.layout['pads']]
            self.state['goal'] = self._choice([p for p in pads if np.linalg.norm((p - goal)[[0, 2]]) > 2])
            self.state['nav'].path = []
            self.state['nav'].path_key = None
        return self.state['nav'].navigate(self.state['goal'])

    # semantic ------------------------------------------------------------
    def _semantic(self, text):
        m = re.search(r'Use this signal box to (.+?) \(operate', text)
        levers = {label[:-len(' lever')]: tid for tid, label in nearby(text).items() if label.endswith(' lever')}
        facts = []
        for t, _ in self.recalled():
            for housing, symbol, effect in LEVER.findall(t):
                if housing == 'signal box':
                    facts.append((symbol, effect))
        facts = self._capped(facts)
        known = {effect: symbol for symbol, effect in facts}
        if m is None:
            return self._none()
        effect = EFFECTS[REQUESTS.index(m.group(1))]
        symbol = known.get(effect)
        if symbol not in levers:
            symbol = self._choice(sorted(levers))
        return self._command('operate', levers[symbol])

    # procedural ----------------------------------------------------------
    def _procedures(self):
        """gauge state -> lever sequence, from demonstrations of the named machine."""
        seqs, gauge, current = {}, None, []
        steps = []
        for t, _ in self.recalled():
            if 'Guided tour' not in t:
                continue
            if (m := GAUGE.search(t)) and m.group(1) == 'pump':
                gauge, current = m.group(2), []
            if (m := STEP.search(t)) and m.group(2) == 'pump' and gauge:
                current.append(m.group(1))
                steps.append((gauge, m.group(1)))
                if 'starts and runs' in t:
                    seqs[gauge] = list(current)
        if self.kind == 'span':
            kept = steps[-self.size:]
            seqs = {}
            for g, s in kept:
                seqs.setdefault(g, []).append(s)
        return seqs

    def _procedural(self, text):
        labels = nearby(text)
        levers = {label[:-len(' lever')]: tid for tid, label in labels.items() if label.endswith(' lever')}
        gauge = next((label[7:-1] for label in labels.values() if label.startswith('gauge (')), 'warm')
        machine = text.split('Your turn: ')[1][:30]
        if self.state.get('machine') != machine:
            self.state = dict(machine=machine, prefix=[], tried={}, plan=self._procedures().get(gauge))
        if 'trips and resets' in text and self.state.get('pending'):
            # The last lever was wrong at this position: remember that and restart.
            pos, symbol = self.state.pop('pending')
            self.state['tried'].setdefault(pos, set()).add(symbol)
            self.state['plan'] = None
            self.state['done'] = []
        done = self.state.setdefault('done', [])
        if 'lamp lights' in text and self.state.get('pending'):
            pos, symbol = self.state.pop('pending')
            if len(self.state['prefix']) == pos:
                self.state['prefix'].append(symbol)
        pos = len(done)
        plan = self.state.get('plan')
        if plan and pos < len(plan) and plan[pos] in levers:
            symbol = plan[pos]
        elif pos < len(self.state['prefix']):
            symbol = self.state['prefix'][pos]
        else:
            untried = [s for s in sorted(levers) if s not in self.state['tried'].get(pos, set()) and s not in done]
            symbol = self._choice(untried or sorted(levers))
        done.append(symbol)
        self.state['pending'] = (pos, symbol)
        return self._command('operate', levers[symbol])
