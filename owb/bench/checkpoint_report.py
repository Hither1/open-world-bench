"""Summarise model runs by information condition, checkpoint start and memory condition.

    python -B -m owb.scripts.checkpoint_report runs/NAME [runs/OTHER ...]

Reads every episode folder (config.json + summary.json + verification.json) under the
given run directories and writes ``checkpoint-report.json`` and ``checkpoint-report.md``
into the first one. Episodes whose replay did not verify, or that stopped on an
infrastructure error before acting, are listed but not scored.

Per episode: ``gained`` = milestones completed by the model itself after its start
checkpoint, and ``next`` = whether it completed the first milestone it was handed.
Per (world, task, condition, memory) group: the fraction of starts whose next milestone
was completed and the mean milestones gained. These segment-level numbers are what
checkpoint starts exist for; they are not full-episode success rates.

Search metrics (``search.json``, evaluator-only; runs from 2026-11-24 onward) split the
handed segment into search (until first within reach of the objective's own targets) and
execution. The ladder table puts the memory-ladder conditions side by side for each
(world, task, model, memory): perception oracle -> perfect recall is the memory gap,
perfect recall -> goal location is the memory-guided exploration gap (docs/memory-ladder.md).
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from .local_eval import aggregate_local_eval
from .milestones import aggregate_milestone_efficiency, format_duration, format_num, format_tokens

LADDER = ('observation_only', 'perception_oracle', 'perfect_recall', 'goal_location')


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episodes(directories):
    for root in directories:
        for config in sorted(Path(root).glob('**/config.json')):
            folder = config.parent
            if not (folder / 'summary.json').exists():
                continue
            yield folder, json.loads(config.read_text()), json.loads((folder / 'summary.json').read_text())


def row(folder, config, summary):
    verification = folder / 'verification.json'
    vdata = json.loads(verification.read_text()) if verification.exists() else {}
    verified = bool(vdata.get('replay_verified', False))
    mpath = folder / 'milestones.json'
    if verified and 'milestones_sha256' in vdata:
        verified = mpath.is_file() and _sha(mpath) == vdata['milestones_sha256']
    lpath = folder / 'local_eval.json'
    if verified and 'local_eval_sha256' in vdata:
        verified = lpath.is_file() and _sha(lpath) == vdata['local_eval_sha256']
    start = config.get('start_milestone', 0)
    checkpoint = config.get('checkpoint') or {}
    gained = summary.get('milestones_gained', summary['milestones_completed'] - start)
    segment = checkpoint.get('reference_segment_actions') or []
    target = config.get('stop_after_milestones')
    search = folder / 'search.json'
    first = (json.loads(search.read_text())['segments'] or [None])[0] if search.exists() else None
    mdata = json.loads(mpath.read_text()) if mpath.is_file() else None
    ldata = json.loads(lpath.read_text()).get('summary') if lpath.is_file() else summary.get('local_eval')
    m_entries = (mdata.get('entries') if mdata else summary.get('milestone_trace')) or []
    inp = summary.get('input_tokens')
    out = summary.get('output_tokens')
    tot = summary.get('total_tokens')
    if tot is None and (inp is not None or out is not None):
        tot = (inp or 0) + (out or 0)
    m_totals = (mdata.get('totals') if mdata else None) or dict(
        steps=summary.get('primitive_actions'),
        decisions=summary.get('model_decisions'),
        wall_seconds=summary.get('elapsed_wall_seconds'),
        simulated_seconds=summary.get('simulated_seconds'),
        input_tokens=inp,
        output_tokens=out,
        total_tokens=tot,
        memory_llm_calls=None,
        memory_input_tokens=None,
        memory_output_tokens=None,
        memory_total_tokens=None,
        all_tokens=tot,
    )
    m_summary = (mdata.get('summary') if mdata else summary.get('milestone_efficiency')) or {}
    first_ms = (m_entries[0]['cumulative'] if m_entries else None)
    return dict(folder=str(folder), world=config.get('world', 'wildlands'), task=config['task'], seed=config['seed'],
                model=config['model'], condition=config.get('information_condition', 'observation_only'),
                memory=checkpoint.get('memory', 'own') if start else 'own', start=start,
                handed=checkpoint.get('next_milestone'), target=target, gained=gained, next=gained >= 1,
                reached_target=bool(target) and gained >= target, success=summary['success'],
                model_actions=summary['primitive_actions'], decisions=summary['model_decisions'],
                wall_seconds=m_totals.get('wall_seconds'), simulated_seconds=m_totals.get('simulated_seconds'),
                input_tokens=m_totals.get('input_tokens'), output_tokens=m_totals.get('output_tokens'),
                total_tokens=m_totals.get('total_tokens'), all_tokens=m_totals.get('all_tokens'),
                memory_llm_calls=m_totals.get('memory_llm_calls'),
                reference_actions_for_target=sum(segment[:target]) if target else sum(segment),
                stop=summary['stop_reason'],
                scored=verified and summary.get('score_available', True),
                # The handed segment only: was its site seen before, was it reached, at what cost.
                first_kind=first and first['kind'], first_reached=first and first['reached_step'] is not None,
                first_search_actions=first and first['search_actions'],
                first_execution_actions=first and first['execution_actions'],
                first_revisit_fraction=first and first['revisit_fraction'],
                # Per-milestone efficiency trace and summary.
                first_milestone_steps=first_ms and first_ms.get('steps'),
                first_milestone_wall_seconds=first_ms and first_ms.get('wall_seconds'),
                first_milestone_tokens=first_ms and first_ms.get('all_tokens'),
                milestone_efficiency=m_summary or None,
                milestone_totals=m_totals,
                milestone_trace=m_entries,
                harmful_events=ldata.get('harmful_events') if ldata else None,
                harm_free=ldata.get('harm_free') if ldata else None,
                fatal_events=ldata.get('fatal_events') if ldata else None,
                repeated_harm_events=ldata.get('repeated_harm_events') if ldata else None,
                health_lost=ldata.get('health_lost') if ldata else None,
                control_error_events=ldata.get('control_error_events') if ldata else None,
                local_eval=ldata)


def table(rows):
    lines = ['| World | Task | Condition | Memory | Start | Gained | Next done | Model actions | Ref. actions | Decisions | Wall | Tokens | Harmful | Ctrl err | Stop '
             '| Site | Reached | Search act. | Exec. act. | Revisit |',
             '| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | ---: | ---: | ---: |']
    for r in sorted(rows, key=lambda r: (r['world'], r['task'], r['condition'], r['memory'], r['start'])):
        gained = r['gained'] if r['scored'] else 'n/a'
        lines.append(f"| {r['world']} | {r['task']} | {r['condition']} | {r['memory']} | {r['start']} | {gained}"
                     f"{'/' + str(r['target']) if r['target'] else ''} | {'yes' if r['next'] and r['scored'] else 'no'}"
                     f" | {r['model_actions']} | {r['reference_actions_for_target']} | {r['decisions']}"
                     f" | {format_duration(r.get('wall_seconds'))} | {format_tokens(r.get('all_tokens'))}"
                     f" | {format_num(r.get('harmful_events'), 0)} | {format_num(r.get('control_error_events'), 0)} | {r['stop']} |"
                     + (f" {r['first_kind']} | {'yes' if r['first_reached'] else 'no'} | {r['first_search_actions']} |"
                        f" {r['first_execution_actions']} | {r['first_revisit_fraction']} |" if r['first_kind'] else
                        ' n/a | n/a | n/a | n/a | n/a |'))
    return '\n'.join(lines)


def aggregate(rows):
    groups = defaultdict(list)
    for r in rows:
        if r['scored']:
            groups[(r['world'], r['task'], r['model'], r['condition'], r['memory'])].append(r)
    out = []
    for (world, task, model, condition, memory), rs in sorted(groups.items()):
        eff = aggregate_milestone_efficiency([
            dict(entries=r.get('milestone_trace') or [], totals=r.get('milestone_totals') or {}) for r in rs
        ])
        loc = aggregate_local_eval([r.get('local_eval') for r in rs])
        per_ms = eff.get('mean_per_milestone') or {}
        totals = eff.get('episode_totals') or {}
        out.append(dict(world=world, task=task, model=model, condition=condition, memory=memory, starts=len(rs),
                        next_milestone_rate=round(sum(r['next'] for r in rs) / len(rs), 3),
                        mean_gained=round(sum(r['gained'] for r in rs) / len(rs), 3),
                        reach_rate=rate([r['first_reached'] for r in rs if r['first_kind']]),
                        mean_search_actions=avg([r['first_search_actions'] for r in rs if r['first_kind']]),
                        mean_wall_seconds=totals.get('wall_seconds'),
                        mean_simulated_seconds=totals.get('simulated_seconds'),
                        mean_actions=totals.get('steps'),
                        mean_decisions=totals.get('decisions'),
                        mean_all_tokens=totals.get('all_tokens'),
                        mean_steps_per_milestone=per_ms.get('steps'),
                        mean_wall_per_milestone=per_ms.get('wall_seconds'),
                        mean_tokens_per_milestone=per_ms.get('all_tokens'),
                        harm_free_rate=loc.get('harm_free_rate') if loc else None,
                        mean_harmful_events=loc.get('mean_harmful_events') if loc else None,
                        mean_control_error_events=loc.get('mean_control_error_events') if loc else None,
                        efficiency=eff,
                        local_eval=loc,
                        start_points=sorted(r['start'] for r in rs)))
    return out


def rate(xs):
    return round(sum(map(bool, xs)) / len(xs), 3) if xs else None


def avg(xs):
    return round(sum(xs) / len(xs), 1) if xs else None


def ladder(groups):
    """One line per (world, task, model, memory) with each ladder rung's next-milestone and reach rates."""
    cells = defaultdict(dict)
    for g in groups:
        if g['condition'] in LADDER:
            cells[(g['world'], g['task'], g['model'], g['memory'])][g['condition']] = g
    if not any(len(c) > 1 for c in cells.values()):
        return ''

    def fmt(g):
        if not g:
            return '–'
        reach = 'n/a' if g['reach_rate'] is None else f"{g['reach_rate']:.2f}"
        return f"{g['next_milestone_rate']:.2f} / {reach} (n={g['starts']})"

    def gap(c, hi, lo):
        return (f"{c[hi]['next_milestone_rate'] - c[lo]['next_milestone_rate']:+.2f}"
                if hi in c and lo in c and c[hi]['start_points'] == c[lo]['start_points'] else '–')
    lines = ['Ladder: next-milestone rate / reach rate of the handed segment. Gaps compare identical start sets only.', '',
             '| World | Task | Model | Memory | ' + ' | '.join(LADDER) + ' | Memory gap | Exploration gap |',
             '| --- | --- | --- | --- |' + ' --- |' * len(LADDER) + ' ---: | ---: |']
    for key, c in sorted(cells.items()):
        lines.append('| ' + ' | '.join(map(str, key)) + ' | ' + ' | '.join(fmt(c.get(k)) for k in LADDER)
                     + f" | {gap(c, 'perfect_recall', 'perception_oracle')} | {gap(c, 'goal_location', 'perfect_recall')} |")
    return '\n'.join(lines) + '\n\n'



def milestone_table(groups):
    """Per-milestone cumulative and delta efficiency across scored groups."""
    rows_md = []
    for g in groups:
        eff = g.get('efficiency') or {}
        for rank, stats in (eff.get('to_milestone') or {}).items():
            cum = stats['mean_cumulative']
            delta = stats['mean_delta']
            ratio = stats.get('mean_step_ratio_to_reference')
            rows_md.append(
                f"| {g['world']} | {g['task']} | {g['model']} | {g['condition']} | {g['memory']} | +{rank}"
                f" | {stats['reached_episodes']}/{g['starts']}"
                f" | {format_num(cum.get('steps'), 1)} | {format_num(cum.get('decisions'), 1)}"
                f" | {format_duration(cum.get('wall_seconds'))} | {format_duration(cum.get('simulated_seconds'))}"
                f" | {format_tokens(cum.get('all_tokens'))}"
                f" | {format_num(delta.get('steps'), 1)} | {format_duration(delta.get('wall_seconds'))}"
                f" | {format_tokens(delta.get('all_tokens'))}"
                f" | {f'{ratio:.2f}x' if ratio is not None else 'n/a'} |"
            )
    if not rows_md:
        return ''
    header = [
        'Milestone attainment efficiency (cumulative means among episodes reaching +k milestones, plus per-milestone delta):',
        '',
        '| World | Task | Model | Condition | Memory | Milestone | Reached | Cum. steps | Cum. dec. | Cum. wall | Cum. sim | Cum. tokens | Δ steps | Δ wall | Δ tokens | Step/ref |',
        '| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
    ]
    return '\n'.join(header + rows_md) + '\n\n'


def local_eval_table(groups):
    """Per-group local action quality and harmful-action breakdown."""
    rows_md = []
    for g in groups:
        loc = g.get('local_eval')
        if not loc:
            continue
        cats = loc.get('mean_by_category') or {}
        top = ', '.join(f"{k}:{v}" for k, v in (loc.get('top_harm_events') or {}).items()) or 'none'
        rows_md.append(
            f"| {g['world']} | {g['task']} | {g['model']} | {g['condition']} | {g['memory']}"
            f" | {100 * loc['harm_free_rate']:.1f}%"
            f" | {format_num(loc.get('mean_harmful_events'), 1)}"
            f" | {format_num(cats.get('survival_harm'), 1)}"
            f" | {format_num(cats.get('resource_harm'), 1)}"
            f" | {format_num(cats.get('mechanism_harm'), 1)}"
            f" | {format_num(loc.get('mean_fatal_events'), 1)}"
            f" | {format_num(loc.get('mean_repeated_harm_events'), 1)}"
            f" | {format_num(loc.get('mean_health_lost'), 1)}"
            f" | {format_num(loc.get('mean_control_error_events'), 1)}"
            f" | {top} |"
        )
    if not rows_md:
        return ''
    header = [
        'Local action quality and harmful-action breakdown (per-episode means):',
        '',
        '| World | Task | Model | Condition | Memory | Harm-free | Harmful | Survival | Resource | Mechanism | Fatal | Repeated | Health lost | Ctrl err | Top harm events |',
        '| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    return '\n'.join(header + rows_md) + '\n\n'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', type=Path)
    a = p.parse_args()
    rows = [row(*e) for e in episodes(a.runs)]
    if not rows:
        raise SystemExit('No finished episodes found')
    groups = aggregate(rows)
    def pct(v):
        return 'n/a' if v is None else f'{100 * v:.1f}%'
    summary = ['| World | Task | Model | Condition | Memory | Starts | Next-milestone rate | Mean gained | Mean wall | Mean tokens | Steps/ms | Wall/ms | Tokens/ms | Harmful | Harm-free |',
               '| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    summary += [f"| {g['world']} | {g['task']} | {g['model']} | {g['condition']} | {g['memory']} | {g['starts']} | "
                f"{g['next_milestone_rate']:.2f} | {g['mean_gained']:.2f} | "
                f"{format_duration(g.get('mean_wall_seconds'))} | {format_tokens(g.get('mean_all_tokens'))} | "
                f"{format_num(g.get('mean_steps_per_milestone'), 1)} | "
                f"{format_duration(g.get('mean_wall_per_milestone'))} | "
                f"{format_tokens(g.get('mean_tokens_per_milestone'))} | "
                f"{format_num(g.get('mean_harmful_events'), 1)} | "
                f"{pct(g.get('harm_free_rate'))} |" for g in groups]
    unscored = [r['folder'] for r in rows if not r['scored']]
    text = ('\n'.join(summary) + '\n\n' + ladder(groups) + milestone_table(groups)
            + local_eval_table(groups) + table(rows) + '\n')
    if unscored:
        text += '\nNot scored (replay unverified or no actions):\n' + '\n'.join(f'- {u}' for u in unscored) + '\n'
    (a.runs[0] / 'checkpoint-report.md').write_text(text)
    (a.runs[0] / 'checkpoint-report.json').write_text(json.dumps(dict(groups=groups, episodes=rows), indent=2) + '\n')
    print(text)


if __name__ == '__main__':
    main()
