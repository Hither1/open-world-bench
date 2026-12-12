"""Local-level evaluation of harmful actions, hazards, mechanism trips, and control errors.

Evaluates step-level action quality strictly from ground-truth simulator events,
health changes, and schema/control rejections — independent of whether a long-horizon
milestone was reached.

Two severity tiers are kept strictly separate so definitely-harmful actions are never
diluted by minor no-ops:

- **Harmful actions** (``harmful``):
  - ``survival_harm``: death, void-out, drowning, fall damage, fire/lava burns,
    temperature hazards (freezing/overheating), electric shock, combat/cold hits.
  - ``resource_harm``: burned gear/objects, broken items, explosions, spooked mounts.
  - ``mechanism_harm``: tripped brakes/pressure/calibration/drafts/probes, wrong
    working-memory or probe entries that clear/reset state.
- **Control errors** (``control_errors``):
  - Failed/unavailable actions, stamina-depleted climb/glide fails, blocked motion,
    inactive control no-ops, and rejected model actions.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

FORMAT_VERSION = 1

SURVIVAL_HARM_EVENTS = frozenset({
    "death",
    "voided_out",
    "drowning",
    "fall_damage",
    "burning",
    "ignite_agent",
    "freezing",
    "overheating",
    "water_shock",
    "player_hit",
})

RESOURCE_HARM_EVENTS = frozenset({
    "gear_burned",
    "body_burned",
    "item_broke",
    "explosion",
    "horse_spooked",
})

MECHANISM_HARM_EVENTS = frozenset({
    "brake_trip",
    "pressure_trip",
    "calibration_trip",
    "draft_blocked",
    "draft_failed",
    "probe_trip",
})

CONTROL_ERROR_EVENTS = frozenset({
    "action_failed",
    "action_unavailable",
    "climb_fail",
    "glide_fail",
    "motion_blocked",
    "wm_noop",
    "probe_noop",
    "rejected_action",
})

FATAL_EVENTS = frozenset({"death", "voided_out"})
HARM_CATEGORIES = ("survival_harm", "resource_harm", "mechanism_harm")


def classify_event(event):
    """Classify a single simulator event dict (or event name string).

    Returns ``(tier, category, event_type, detail)`` where ``tier`` is
    ``'harmful'``, ``'control_error'``, or ``None``.
    """
    if isinstance(event, str):
        etype, data = event, {}
    elif isinstance(event, dict):
        etype = event.get("type")
        data = event
    else:
        return None, None, None, None
    if not etype:
        return None, None, None, None

    if etype in SURVIVAL_HARM_EVENTS:
        return "harmful", "survival_harm", etype, _detail(data)
    if etype == "shocked" and data.get("target") in (None, "agent"):
        return "harmful", "survival_harm", etype, _detail(data)
    if etype in RESOURCE_HARM_EVENTS:
        return "harmful", "resource_harm", etype, _detail(data)
    if etype in MECHANISM_HARM_EVENTS:
        return "harmful", "mechanism_harm", etype, _detail(data)
    if etype in ("wm_attempt", "probe_answer") and data.get("correct") is False:
        return "harmful", "mechanism_harm", f"{etype}_wrong", _detail(data)
    if etype in CONTROL_ERROR_EVENTS:
        return "control_error", "control_error", etype, _detail(data)
    return None, None, None, None


def _detail(data):
    out = {}
    for key in ("reason", "cause", "source", "command", "button", "control", "target",
                "milestone", "probe", "item", "object", "entity", "amount", "damage", "severity"):
        if key in data and data[key] is not None:
            out[key] = data[key]
    return out


def _signature(category, etype, detail):
    key_part = (detail.get("milestone") or detail.get("probe") or detail.get("target")
                or detail.get("reason") or detail.get("source") or detail.get("entity")
                or detail.get("item") or "")
    return f"{category}:{etype}:{key_part}"


def env_health(env):
    """Read current agent health from BenchmarkEnv or a native simulator, if present."""
    native = getattr(env, "native", env)
    agent = getattr(native, "agent", None)
    if agent is not None and hasattr(agent, "health"):
        return float(agent.health)
    char = getattr(native, "char", None)
    if char is not None and hasattr(char, "hp"):
        return float(char.hp)
    return None


def _avg(values, decimals=2):
    present = [v for v in values if v is not None]
    return round(sum(present) / len(present), decimals) if present else None


class LocalActionEvaluator:
    """Tracks step-level harmful actions, health loss, and control errors across an episode."""

    def __init__(self, *, base_steps=0, base_simulated_seconds=0.0, initial_health=None,
                 prior_state=None):
        self.base_steps = int(base_steps)
        self.base_simulated_seconds = float(base_simulated_seconds or 0.0)
        self._last_health = None if initial_health is None else float(initial_health)
        self.harmful_events = 0
        self.harmful_steps = 0
        self.fatal_events = 0
        self.control_error_events = 0
        self.control_error_steps = 0
        self.rejected_actions = 0
        self.health_lost = 0.0
        self.by_category = {cat: 0 for cat in HARM_CATEGORIES}
        self.by_event = Counter()
        self.control_by_event = Counter()
        self.by_milestone = {}
        self.incidents = []
        self._seen_signatures = set()
        self.repeated_harm_events = 0
        if prior_state:
            self._restore(prior_state)

    def _restore(self, data):
        summary = data.get("summary") or {}
        self.harmful_events = int(summary.get("harmful_events", 0))
        self.harmful_steps = int(summary.get("harmful_steps", 0))
        self.fatal_events = int(summary.get("fatal_events", 0))
        self.control_error_events = int(summary.get("control_error_events", 0))
        self.control_error_steps = int(summary.get("control_error_steps", 0))
        self.rejected_actions = int(summary.get("rejected_actions", 0))
        self.health_lost = float(summary.get("health_lost", 0.0))
        self.repeated_harm_events = int(summary.get("repeated_harm_events", 0))
        for cat in HARM_CATEGORIES:
            self.by_category[cat] = int((summary.get("by_category") or {}).get(cat, 0))
        self.by_event.update(summary.get("by_event") or {})
        self.control_by_event.update(summary.get("control_by_event") or {})
        for mid, stats in (data.get("by_milestone") or {}).items():
            self.by_milestone[mid] = dict(stats)
        self.incidents = [dict(inc) for inc in (data.get("incidents") or ())]
        for inc in self.incidents:
            self._seen_signatures.add(_signature(inc["category"], inc["event"], inc.get("detail") or {}))

    @classmethod
    def from_resume(cls, directory, **kwargs):
        path = Path(directory) / "local_eval.json"
        prior = json.loads(path.read_text()) if path.is_file() else None
        return cls(prior_state=prior, **kwargs)

    def _bucket(self, milestone):
        key = str(milestone) if milestone else "_none"
        return self.by_milestone.setdefault(key, dict(
            harmful_events=0, survival_harm=0, resource_harm=0, mechanism_harm=0,
            control_error_events=0, health_lost=0.0,
        ))

    def record_rejected(self, *, decision=None, reason=None, milestone=None):
        """Record a runner-level rejected model action (invalid schema/repeat/command)."""
        self.rejected_actions += 1
        self.control_error_events += 1
        self.control_by_event["rejected_action"] += 1
        self._bucket(milestone)["control_error_events"] += 1

    def record_step(self, *, events, steps, simulated_seconds=None, decision=None,
                    milestone=None, health=None):
        """Inspect one executed environment step for harmful events, health loss, and errors."""
        rel_steps = max(0, int(steps) - self.base_steps)
        rel_sim = (round(max(0.0, float(simulated_seconds) - self.base_simulated_seconds), 3)
                   if simulated_seconds is not None else None)
        bucket = self._bucket(milestone)

        step_harm = False
        step_ctrl = False
        for event in events or ():
            tier, category, etype, detail = classify_event(event)
            if tier == "harmful":
                step_harm = True
                self.harmful_events += 1
                self.by_category[category] += 1
                self.by_event[etype] += 1
                bucket["harmful_events"] += 1
                bucket[category] += 1
                if etype in FATAL_EVENTS:
                    self.fatal_events += 1
                sig = _signature(category, etype, detail)
                repeated = sig in self._seen_signatures
                if repeated:
                    self.repeated_harm_events += 1
                else:
                    self._seen_signatures.add(sig)
                self.incidents.append(dict(
                    step=rel_steps,
                    decision=None if decision is None else int(decision),
                    simulated_seconds=rel_sim,
                    milestone=None if milestone is None else str(milestone),
                    category=category,
                    event=etype,
                    repeated=repeated,
                    detail=detail,
                ))
            elif tier == "control_error":
                step_ctrl = True
                self.control_error_events += 1
                self.control_by_event[etype] += 1
                bucket["control_error_events"] += 1

        if health is not None:
            cur_health = float(health)
            if self._last_health is not None and cur_health < self._last_health - 1e-6:
                lost = round(self._last_health - cur_health, 3)
                self.health_lost = round(self.health_lost + lost, 3)
                bucket["health_lost"] = round(bucket["health_lost"] + lost, 3)
                # Catch unattributed damage even when no explicit damage event was emitted.
                if not step_harm:
                    step_harm = True
                    self.harmful_events += 1
                    self.by_category["survival_harm"] += 1
                    self.by_event["health_loss"] += 1
                    bucket["harmful_events"] += 1
                    bucket["survival_harm"] += 1
                    sig = _signature("survival_harm", "health_loss", {"milestone": milestone})
                    repeated = sig in self._seen_signatures
                    if repeated:
                        self.repeated_harm_events += 1
                    else:
                        self._seen_signatures.add(sig)
                    self.incidents.append(dict(
                        step=rel_steps,
                        decision=None if decision is None else int(decision),
                        simulated_seconds=rel_sim,
                        milestone=None if milestone is None else str(milestone),
                        category="survival_harm",
                        event="health_loss",
                        repeated=repeated,
                        detail={"damage": lost},
                    ))
            self._last_health = cur_health

        if step_harm:
            self.harmful_steps += 1
        if step_ctrl:
            self.control_error_steps += 1

    def finish(self, *, steps):
        """Return the complete local_eval.json payload for the finished episode."""
        rel_steps = max(0, int(steps) - self.base_steps)
        harm_rate = round(self.harmful_steps / rel_steps, 4) if rel_steps > 0 else None
        ctrl_rate = round(self.control_error_steps / rel_steps, 4) if rel_steps > 0 else None
        summary = dict(
            steps=rel_steps,
            harm_free=self.harmful_events == 0 and self.health_lost == 0.0,
            harmful_events=self.harmful_events,
            harmful_steps=self.harmful_steps,
            harmful_action_rate=harm_rate,
            fatal_events=self.fatal_events,
            repeated_harm_events=self.repeated_harm_events,
            unique_harm_signatures=len(self._seen_signatures),
            health_lost=round(self.health_lost, 3),
            by_category=dict(self.by_category),
            by_event=dict(sorted(self.by_event.items())),
            control_error_events=self.control_error_events,
            control_error_steps=self.control_error_steps,
            control_error_rate=ctrl_rate,
            rejected_actions=self.rejected_actions,
            control_by_event=dict(sorted(self.control_by_event.items())),
        )
        by_ms = {k: v for k, v in self.by_milestone.items() if k != "_none" or v["harmful_events"] or v["control_error_events"]}
        return dict(
            format_version=FORMAT_VERSION,
            summary=summary,
            by_milestone=by_ms,
            incidents=self.incidents,
        )


def aggregate_local_eval(summaries):
    """Aggregate local_eval summary dicts across a group of verified episodes."""
    valid = [s for s in summaries if isinstance(s, dict) and "harmful_events" in s]
    if not valid:
        return None
    n = len(valid)
    by_cat = {cat: _avg([(s.get("by_category") or {}).get(cat, 0) for s in valid], 2)
              for cat in HARM_CATEGORIES}
    event_totals = Counter()
    for s in valid:
        event_totals.update(s.get("by_event") or {})
    return dict(
        episodes=n,
        harm_free_rate=round(sum(bool(s.get("harm_free")) for s in valid) / n, 3),
        mean_harmful_events=_avg([s.get("harmful_events") for s in valid], 2),
        mean_harmful_action_rate=_avg([s.get("harmful_action_rate") for s in valid], 4),
        mean_fatal_events=_avg([s.get("fatal_events") for s in valid], 2),
        mean_repeated_harm_events=_avg([s.get("repeated_harm_events") for s in valid], 2),
        mean_health_lost=_avg([s.get("health_lost") for s in valid], 2),
        mean_by_category=by_cat,
        mean_control_error_events=_avg([s.get("control_error_events") for s in valid], 2),
        mean_control_error_rate=_avg([s.get("control_error_rate") for s in valid], 4),
        top_harm_events=dict(event_totals.most_common(5)),
    )
