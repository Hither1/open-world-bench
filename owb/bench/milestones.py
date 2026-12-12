"""Shared per-milestone efficiency tracking and aggregation across OWB runners.

Records both cumulative-from-start and per-milestone delta costs (wall time,
simulated time, primitive steps, model decisions, memory LLM calls, and tokens)
every time a milestone completes. Writes a standalone ``milestones.json`` and
supplies matching summary fields for ``summary.json`` and grouped reports.

Fields that are not metered by an agent or runner stay ``None`` (never coerced
to zero) so unmetered baselines are never confused with zero-token runs.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json

FORMAT_VERSION = 1

METRIC_KEYS = (
    "steps",
    "decisions",
    "wall_seconds",
    "simulated_seconds",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "memory_llm_calls",
    "memory_input_tokens",
    "memory_output_tokens",
    "memory_total_tokens",
    "all_tokens",
)

_FLOAT_KEYS = {"wall_seconds", "simulated_seconds"}


def _opt_int(value):
    return None if value is None else int(value)


def _opt_float(value):
    return None if value is None else round(float(value), 3)


def _sum_opt(*values):
    present = [v for v in values if v is not None]
    return sum(present) if present else None


def _avg(values, decimals=2):
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), decimals)


def extract_completed_milestones(events):
    """Return completed milestone IDs in order from an environment event list."""
    out = []
    for event in events or ():
        if isinstance(event, dict) and event.get("type") == "milestone_complete":
            milestone = event.get("milestone")
            if milestone is not None:
                out.append(str(milestone))
    return out


def latched_milestones(flags):
    """Latched milestone IDs, in the dict's order, from a ``{name: bool}`` milestone state."""
    return [str(name) for name, flag in (flags or {}).items() if flag]


def latch_events(flags, before=()):
    """``milestone_complete`` events for the milestones latched in ``flags`` that are not in
    ``before``: tasks that report a ``{name: bool}`` milestone state instead of events (the
    kitchen tasks) feed MilestoneTracker this way."""
    seen = set(before)
    return [dict(type="milestone_complete", milestone=name) for name in latched_milestones(flags)
            if name not in seen]


def env_milestone_info(env):
    """Inspect a BenchmarkEnv or native env for required/completed milestones and sim time."""
    native = getattr(env, "native", env)
    required = None
    completed = []
    if hasattr(native, "milestones"):
        required = len(native.milestones)
        completed = [str(m) for m in getattr(native, "completed", ())]
    elif hasattr(native, "campaign") and hasattr(native.campaign, "milestones"):
        required = len(native.campaign.milestones)
        completed = [str(m) for m in getattr(native.campaign, "completed", ())]
    elif isinstance(getattr(native, "info", None), dict) and isinstance(native.info.get("milestones"), dict):
        # the RoboCasa kitchen tasks (lemon tart, guest dessert): a name -> latched dict
        flags = native.info["milestones"]
        required = len(flags)
        completed = latched_milestones(flags)
    simulated = None
    if hasattr(env, "adapter") and hasattr(env.adapter, "elapsed"):
        simulated = float(env.adapter.elapsed())
    elif hasattr(native, "elapsed"):
        simulated = float(native.elapsed)
    elif hasattr(native, "world") and hasattr(native.world, "elapsed"):
        simulated = float(native.world.elapsed)
    return required, completed, simulated


def extract_usage(agent=None, *, decisions=None, input_tokens=None, output_tokens=None,
                  memory_llm_calls=None, memory_input_tokens=None, memory_output_tokens=None):
    """Collect optional decision/token/memory-call usage from an agent or explicit counters.

    Custom agents may expose a ``usage()`` method returning a dict with any subset of
    ``decisions``, ``input_tokens``, ``output_tokens``, ``memory_llm_calls``,
    ``memory_input_tokens``, ``memory_output_tokens``, or expose ``metadata()`` /
    matching attributes (as OWB model baselines do).
    """
    source = {}
    if agent is not None:
        usage_fn = getattr(agent, "usage", None)
        if callable(usage_fn):
            raw = usage_fn()
            if isinstance(raw, dict):
                source.update(raw)
        else:
            meta_fn = getattr(agent, "metadata", None)
            if callable(meta_fn):
                raw = meta_fn()
                if isinstance(raw, dict):
                    source.update(raw)
        for key in ("calls", "decisions", "model_decisions", "input_tokens", "output_tokens",
                    "memory_llm_calls", "memory_input_tokens", "memory_output_tokens"):
            if key not in source and hasattr(agent, key):
                val = getattr(agent, key)
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    source[key] = val

    def pick(explicit, *keys):
        if explicit is not None:
            return _opt_int(explicit)
        for k in keys:
            if k in source and source[k] is not None:
                return _opt_int(source[k])
        return None

    dec = pick(decisions, "decisions", "model_decisions", "calls")
    inp = pick(input_tokens, "input_tokens")
    out = pick(output_tokens, "output_tokens")
    mem_calls = pick(memory_llm_calls, "memory_llm_calls")
    mem_in = pick(memory_input_tokens, "memory_input_tokens")
    mem_out = pick(memory_output_tokens, "memory_output_tokens")

    total = _sum_opt(inp, out)
    mem_total = _sum_opt(mem_in, mem_out)
    all_tok = _sum_opt(total, mem_total)
    return dict(
        decisions=dec,
        input_tokens=inp,
        output_tokens=out,
        total_tokens=total,
        memory_llm_calls=mem_calls,
        memory_input_tokens=mem_in,
        memory_output_tokens=mem_out,
        memory_total_tokens=mem_total,
        all_tokens=all_tok,
    )


def vista_token_usage(usage_reports):
    """Aggregate (input_tokens, output_tokens) from VISTA backend usage reports, if present."""
    if not usage_reports:
        return None, None
    inp = out = 0
    found = False
    for report in usage_reports:
        if not isinstance(report, dict):
            continue
        data = report.get("usage") if isinstance(report.get("usage"), dict) else report
        has_in = any(k in data for k in ("total_input_tokens", "input_tokens",
                                         "cache_read_input_tokens", "cache_creation_input_tokens"))
        has_out = "output_tokens" in data
        if has_in or has_out:
            found = True
            if "total_input_tokens" in data:
                inp += int(data.get("total_input_tokens") or 0)
            else:
                inp += (int(data.get("input_tokens") or 0)
                        + int(data.get("cache_read_input_tokens") or 0)
                        + int(data.get("cache_creation_input_tokens") or 0))
            out += int(data.get("output_tokens") or 0)
    return (inp, out) if found else (None, None)


def reference_segments_from_checkpoint(checkpoint):
    """Extract reference per-segment action counts from a checkpoint provenance dict."""
    if not checkpoint:
        return []
    actions = checkpoint.get("reference_segment_actions") or []
    return [dict(actions=int(a), seconds=None) for a in actions]


def reference_segments_from_bank(bank_dir, start_milestone, initial_digest):
    """Load per-segment reference (actions, seconds) from a verified checkpoint bank if available."""
    from . import checkpoints
    try:
        index = checkpoints.load(bank_dir)
    except (FileNotFoundError, RuntimeError):
        return []
    if index.get("initial_digest") != initial_digest:
        return []
    entries = index.get("checkpoints") or []
    out = []
    for entry in entries[start_milestone:-1]:
        out.append(dict(
            actions=int(entry.get("segment_actions", 0)),
            seconds=_opt_float(entry.get("segment_seconds")),
        ))
    return out


def _snapshot(*, steps, wall_seconds, simulated_seconds, usage):
    u = usage or {}
    return dict(
        steps=int(steps),
        decisions=_opt_int(u.get("decisions")),
        wall_seconds=_opt_float(wall_seconds),
        simulated_seconds=_opt_float(simulated_seconds),
        input_tokens=_opt_int(u.get("input_tokens")),
        output_tokens=_opt_int(u.get("output_tokens")),
        total_tokens=_opt_int(u.get("total_tokens")),
        memory_llm_calls=_opt_int(u.get("memory_llm_calls")),
        memory_input_tokens=_opt_int(u.get("memory_input_tokens")),
        memory_output_tokens=_opt_int(u.get("memory_output_tokens")),
        memory_total_tokens=_opt_int(u.get("memory_total_tokens")),
        all_tokens=_opt_int(u.get("all_tokens")),
    )


def _delta(current, previous):
    out = {}
    for key in METRIC_KEYS:
        cur, prev = current.get(key), previous.get(key)
        if cur is None:
            out[key] = None
        elif prev is None:
            out[key] = cur
        elif key in _FLOAT_KEYS:
            out[key] = round(max(0.0, float(cur) - float(prev)), 3)
        else:
            out[key] = max(0, int(cur) - int(prev))
    return out


def _zero_like(snapshot):
    return {k: (0.0 if k in _FLOAT_KEYS else 0) if snapshot.get(k) is not None else None for k in METRIC_KEYS}


class MilestoneTracker:
    """Tracks cumulative and per-milestone delta efficiency for one episode."""

    def __init__(self, *, required=None, start_milestone=0, base_steps=0,
                 base_simulated_seconds=0.0, reference_segments=None, prior_entries=None):
        self.required = None if required is None else int(required)
        self.start_milestone = int(start_milestone)
        self.base_steps = int(base_steps)
        self.base_simulated_seconds = float(base_simulated_seconds or 0.0)
        self.reference_segments = list(reference_segments or [])
        self.entries = [dict(e) for e in (prior_entries or ())]
        self._seen = {e["milestone"] for e in self.entries}
        self._prev = dict(self.entries[-1]["cumulative"]) if self.entries else None

    @classmethod
    def from_resume(cls, directory, **kwargs):
        """Restore prior milestone entries from a previous run folder if present."""
        path = Path(directory) / "milestones.json"
        prior = []
        if path.is_file():
            data = json.loads(path.read_text())
            prior = data.get("entries") or []
        return cls(prior_entries=prior, **kwargs)

    def _rel_sim(self, simulated_seconds):
        if simulated_seconds is None:
            return None
        return max(0.0, float(simulated_seconds) - self.base_simulated_seconds)

    def record_step(self, *, events, steps, wall_seconds, simulated_seconds=None,
                    decisions=None, usage=None):
        """Record any milestones completed on the latest step.

        ``steps`` is total env steps (``base_steps`` is subtracted automatically).
        ``simulated_seconds`` is total env simulated time (``base_simulated_seconds``
        is subtracted automatically).
        """
        completed = extract_completed_milestones(events)
        if not completed:
            return []
        u = dict(usage) if usage is not None else {}
        if decisions is not None and u.get("decisions") is None:
            u["decisions"] = int(decisions)
        added = []
        rel_steps = max(0, int(steps) - self.base_steps)
        rel_sim = self._rel_sim(simulated_seconds)
        for milestone in completed:
            if milestone in self._seen:
                continue
            self._seen.add(milestone)
            cum = _snapshot(steps=rel_steps, wall_seconds=wall_seconds,
                            simulated_seconds=rel_sim, usage=u)
            prev = self._prev if self._prev is not None else _zero_like(cum)
            delta = _delta(cum, prev)
            gained_index = len(self.entries) + 1
            entry = dict(
                index=self.start_milestone + gained_index,
                gained_index=gained_index,
                milestone=milestone,
                cumulative=cum,
                delta=delta,
            )
            seg_idx = gained_index - 1
            if seg_idx < len(self.reference_segments):
                ref = self.reference_segments[seg_idx]
                ref_actions = ref.get("actions") if isinstance(ref, dict) else int(ref)
                ref_seconds = ref.get("seconds") if isinstance(ref, dict) else None
                entry["reference_segment_actions"] = ref_actions
                entry["reference_segment_seconds"] = ref_seconds
                entry["step_ratio_to_reference"] = (
                    round(delta["steps"] / ref_actions, 3) if ref_actions and ref_actions > 0 else None
                )
            self.entries.append(entry)
            self._prev = cum
            added.append(entry)
        return added

    def finish(self, *, steps, wall_seconds, simulated_seconds=None, decisions=None,
               usage=None, completed_ids=None):
        """Return the complete milestones.json payload for the finished episode."""
        u = dict(usage) if usage is not None else {}
        if decisions is not None and u.get("decisions") is None:
            u["decisions"] = int(decisions)
        rel_steps = max(0, int(steps) - self.base_steps)
        rel_sim = self._rel_sim(simulated_seconds)
        totals = _snapshot(steps=rel_steps, wall_seconds=wall_seconds,
                           simulated_seconds=rel_sim, usage=u)
        ids = list(completed_ids) if completed_ids is not None else [e["milestone"] for e in self.entries]
        mean_per_milestone = None
        if self.entries:
            mean_per_milestone = {
                key: _avg([e["delta"].get(key) for e in self.entries], 3 if key in _FLOAT_KEYS else 2)
                for key in METRIC_KEYS
            }
        ratios = [e.get("step_ratio_to_reference") for e in self.entries
                  if e.get("step_ratio_to_reference") is not None]
        summary = dict(
            milestones_completed=len(ids) if completed_ids is not None else self.start_milestone + len(self.entries),
            milestones_gained=len(self.entries),
            required=self.required,
            first_milestone=self.entries[0]["cumulative"] if self.entries else None,
            last_milestone=self.entries[-1]["cumulative"] if self.entries else None,
            mean_per_milestone=mean_per_milestone,
            mean_step_ratio_to_reference=_avg(ratios, 3),
        )
        return dict(
            format_version=FORMAT_VERSION,
            required=self.required,
            start_milestone=self.start_milestone,
            completed_count=summary["milestones_completed"],
            gained_count=summary["milestones_gained"],
            completed_ids=ids,
            entries=self.entries,
            totals=totals,
            summary=summary,
        )


def aggregate_milestone_efficiency(episode_records):
    """Aggregate per-milestone efficiency across a group of verified episodes.

    Each element of ``episode_records`` is a dict with optional keys ``entries``
    (list of milestone entries) and ``totals`` (episode totals snapshot).
    """
    n = len(episode_records)
    if not n:
        return dict(episodes=0, episode_totals={}, mean_per_milestone=None,
                    to_milestone={}, by_milestone_id={})
    totals_list = [r.get("totals") or {} for r in episode_records]
    episode_totals = {
        key: _avg([t.get(key) for t in totals_list], 3 if key in _FLOAT_KEYS else 2)
        for key in METRIC_KEYS
    }
    all_deltas = [e["delta"] for r in episode_records for e in (r.get("entries") or ())]
    mean_per_milestone = (
        {key: _avg([d.get(key) for d in all_deltas], 3 if key in _FLOAT_KEYS else 2) for key in METRIC_KEYS}
        if all_deltas else None
    )
    all_ratios = [e.get("step_ratio_to_reference") for r in episode_records
                  for e in (r.get("entries") or ()) if e.get("step_ratio_to_reference") is not None]

    by_rank = defaultdict(list)
    by_id = defaultdict(list)
    for rec in episode_records:
        for entry in rec.get("entries") or ():
            rank = int(entry.get("gained_index", entry.get("index", 0)))
            if rank > 0:
                by_rank[rank].append(entry)
            mid = entry.get("milestone")
            if mid is not None:
                by_id[str(mid)].append(entry)

    def _agg_entries(items):
        cum = {key: _avg([e["cumulative"].get(key) for e in items], 3 if key in _FLOAT_KEYS else 2)
               for key in METRIC_KEYS}
        delta = {key: _avg([e["delta"].get(key) for e in items], 3 if key in _FLOAT_KEYS else 2)
                 for key in METRIC_KEYS}
        ratios = [e.get("step_ratio_to_reference") for e in items if e.get("step_ratio_to_reference") is not None]
        return dict(
            reached_episodes=len(items),
            reached_fraction=round(len(items) / n, 3),
            mean_cumulative=cum,
            mean_delta=delta,
            mean_step_ratio_to_reference=_avg(ratios, 3),
        )

    return dict(
        episodes=n,
        episode_totals=episode_totals,
        mean_per_milestone=mean_per_milestone,
        mean_step_ratio_to_reference=_avg(all_ratios, 3),
        to_milestone={str(rank): _agg_entries(by_rank[rank]) for rank in sorted(by_rank)},
        by_milestone_id={mid: _agg_entries(by_id[mid]) for mid in by_id},
    )


def format_duration(seconds):
    if seconds is None:
        return "n/a"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}m"
    return f"{seconds / 3600:.2f}h"


def format_tokens(count):
    if count is None:
        return "n/a"
    count = float(count)
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.1f}k"
    return f"{int(round(count))}"


def format_num(value, decimals=1):
    if value is None:
        return "n/a"
    if float(value).is_integer() and decimals == 0:
        return str(int(value))
    return f"{float(value):.{decimals}f}"
