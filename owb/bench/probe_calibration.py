"""Calibrate the tier-2 memory probes with controlled-memory scripted agents.

For each family, each swept knob level (other knobs at their defaults) and each
instance, the guided exposure runs once; every calibration agent then takes the
test from a snapshot of the same episode. A probe family is calibrated when:

* ``perfect`` memory scores near 1 at every level (the probe is solvable),
* ``none`` scores near chance (the probe needs memory), and
* the bounded memories fall where their bound is exceeded (the knob works).

    python -B -m owb.bench.probe_calibration --instances 12 --workers 16 --output DIR

Writes ``rows.jsonl`` (one row per agent episode), ``calibration.json`` (aggregates)
and ``calibration.md`` (tables).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from .probes import FAMILIES, knobs_for
# Imported before any worker forks, so a run uses one consistent copy of the code
# even if the working tree changes while it runs (sources are hashed into the output).
from ..env import wildlands_probes as _env  # noqa: F401
from . import probe_agents as _agents  # noqa: F401
from .baselines import wildlands_reference as _reference  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ('owb/bench/probes.py', 'owb/bench/probe_agents.py', 'owb/bench/probe_calibration.py',
           'owb/env/wildlands_probes.py', 'owb/env/wildlands_reference.py', 'owb/env/wildlands.py',
           'owb/core/working_memory.py', 'owb/bench/baselines/wildlands_reference.py')

AGENTS = ('perfect', 'none', 'window:6', 'window:24', 'span:3')


def configs(families=None):
    out = []
    for name in families or FAMILIES:
        fam = FAMILIES[name]
        seen = set()
        for knob in fam.sweep:
            for level in fam.levels[knob]:
                knobs = knobs_for(name, {knob: level})
                if name == 'procedural' and knobs['branch'] and knobs['steps'] > 4:
                    continue
                key = json.dumps(knobs, sort_keys=True)
                out.append(dict(family=name, knob=knob, level=level, knobs=knobs, duplicate=key in seen))
                seen.add(key)
    return out


def run_episode(job):
    """One guided exposure, then each agent's test from a snapshot. Returns rows."""
    from ..env.wildlands_probes import WildlandsProbeEnv
    from .baselines.wildlands_reference import neutral
    from .probe_agents import MemoryAgent
    family, knobs, instance, agents = job['family'], job['knobs'], job['instance'], job['agents']
    started = time.time()
    env = WildlandsProbeEnv(family, instance, knobs=knobs)
    obs, _ = env.reset(seed=instance)
    seen = [obs]
    while env.phase == 'guided':
        obs, *_ = env.step(neutral())
        seen.append(obs)
    guided = dict(keyframes=env.calls, steps=env.steps, seconds=round(env.elapsed, 3))
    snapshot = deepcopy(env)
    rows = []
    for name in agents:
        e = deepcopy(snapshot)
        agent = MemoryAgent(e, name, seed=instance)
        for o in seen[:-1]:
            agent.observe(o)
        o = seen[-1]
        while not e._ended and not e.primary_determined():
            o, *_ = e.step(agent.act(o))
        if not e.result['done']:
            e.result.update(e._score(), done=True, stopped_when_determined=True)
        s = e.probe_summary()
        rows.append(dict(family=family, knob=job['knob'], level=job['level'], knobs=knobs, instance=instance,
                         agent=name, score=s['score'], primary=s['primary'], chance=s['chance'],
                         delay=s['delay'], valid=s['validity']['valid'], guided=guided,
                         test_steps=e.agent_steps, wall_seconds=round(time.time() - started, 2)))
    return rows


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r['family'], r['knob'], json.dumps(r['level']), r['agent'])].append(r)
    out = []
    for (family, knob, level, agent), rs in sorted(groups.items()):
        scores = np.array([r['score'] for r in rs], float)
        delays = [r['delay']['keyframe'] for r in rs if r['delay']]
        chance = [r['chance'] for r in rs if r['chance'] is not None]
        out.append(dict(family=family, knob=knob, level=json.loads(level), agent=agent, n=len(rs),
                        mean=round(float(scores.mean()), 3),
                        se=round(float(scores.std(ddof=1) / np.sqrt(len(rs))), 3) if len(rs) > 1 else None,
                        chance=float(np.mean(chance)) if chance else None,
                        delay_keyframes=round(float(np.mean(delays)), 1) if delays else None,
                        valid=round(float(np.mean([bool(r['valid']) for r in rs if r['valid'] is not None])), 3)
                        if any(r['valid'] is not None for r in rs) else None))
    return out


def table(agg, agents):
    lines = []
    for family in FAMILIES:
        rows = [a for a in agg if a['family'] == family]
        if not rows:
            continue
        lines += [f'### {family} ({FAMILIES[family].dimension}; primary: `{FAMILIES[family].primary}`)', '',
                  '| knob | level | delay (keyframes) | valid | chance | ' + ' | '.join(agents) + ' |',
                  '|---|---|---:|---:|---:|' + '---:|' * len(agents)]
        keys = sorted({(a['knob'], json.dumps(a['level'])) for a in rows},
                      key=lambda k: (FAMILIES[family].sweep.index(k[0]), FAMILIES[family].levels[k[0]].index(json.loads(k[1]))))
        for knob, level in keys:
            cell = {a['agent']: a for a in rows if a['knob'] == knob and json.dumps(a['level']) == level}
            any_row = next(iter(cell.values()))
            chance = '' if any_row['chance'] is None else f"{any_row['chance']:.3g}"
            valid = '' if any_row['valid'] is None else f"{any_row['valid']:.2f}"
            scores = ' | '.join(f"{cell[a]['mean']:.2f}" if a in cell else '' for a in agents)
            lines.append(f"| {knob} | {json.loads(level)} | {any_row['delay_keyframes']} | {valid} | {chance} | {scores} |")
        lines.append('')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--families', nargs='+', choices=sorted(FAMILIES))
    p.add_argument('--instances', type=int, default=12)
    p.add_argument('--first-instance', type=int, default=0)
    p.add_argument('--agents', nargs='+', default=list(AGENTS))
    p.add_argument('--workers', type=int, default=1)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sources = {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in SOURCES}
    jobs = [dict(c, instance=i, agents=args.agents) for c in configs(args.families) if not c['duplicate']
            for i in range(args.first_instance, args.first_instance + args.instances)]
    # Duplicated configurations (a knob's default level appears in every sweep) are
    # run once and reported under each knob.
    dupes = [c for c in configs(args.families) if c['duplicate']]
    print(f'{len(jobs)} episodes x {len(args.agents)} agents', flush=True)
    rows = []
    with (args.output / 'rows.jsonl').open('w') as stream:
        pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
        results = pool.map(run_episode, jobs) if pool else map(run_episode, jobs)
        for k, rs in enumerate(results, 1):
            for r in rs:
                stream.write(json.dumps(r) + '\n')
            stream.flush()
            rows += rs
            if k % 10 == 0 or k == len(jobs):
                print(f'{k}/{len(jobs)} episodes', flush=True)
        if pool:
            pool.shutdown()
    for d in dupes:
        for r in [r for r in rows if r['family'] == d['family'] and r['knobs'] == d['knobs'] and r['knob'] != d['knob']]:
            if any(x['knob'] == d['knob'] and x['level'] == d['level'] and x['instance'] == r['instance']
                   and x['agent'] == r['agent'] for x in rows):
                continue
            rows.append(dict(r, knob=d['knob'], level=d['level']))
    agg = aggregate(rows)
    (args.output / 'calibration.json').write_text(json.dumps(dict(
        agents=args.agents, instances=args.instances, first_instance=args.first_instance,
        world_seed=_env.WORLD_SEED, keyframe_steps=_env.KEYFRAME_STEPS, sources=sources,
        aggregates=agg), indent=2) + '\n')
    (args.output / 'calibration.md').write_text(table(agg, args.agents) + '\n')
    print(table(agg, args.agents))


if __name__ == '__main__':
    main()
