"""Pluggable memory methods and policies for Tier-2 probes (docs/memory-dimensions.md).

Allows comparing arbitrary memory architectures (e.g., no-memory, Mem0, A-Mem, ACE,
ReasoningBank, Dynamic Cheatsheet, SASH, MIRIX, or custom spatial/episodic stores)
under the exact same acting model, observation allowlist, guided-tour keyframes,
action validation, and deterministic replay verification.

Three ways to run a memory method in ``owb.bench.probe_runner``:

* ``--memory-method none`` (default): no-memory baseline — only the current
  observation and recent history window persist.
* ``--memory-method module:Factory``: wraps any external :class:`ProbeMemory`
  adapter in :class:`ExternalMemoryProbePolicy`. The runner supplies only
  allowlisted sensor dicts (and optionally detached RGB frames) and never leaks
  evaluator ``info``, ``probe``, answers, or environment handles.
* ``--policy module:Factory``: swaps the entire decision policy (either a
  ``decide(obs, mission) -> (action, repeat)`` policy or a Gymnasium-style
  ``reset(seed)`` + ``__call__(obs) -> action`` agent).
"""
from __future__ import annotations

import base64
from collections import defaultdict, deque
from copy import deepcopy
import hashlib
import importlib
import inspect
import io
import json
from pathlib import Path
import time

import numpy as np

from .baselines.wildlands_model import (
    GUIDE,
    INTERFACE,
    WildlandsPolicy,
    decode as decode_wildlands,
    describe,
    schema as schema_wildlands,
)
from ..env.wildlands_reference import COMMANDS, plain

NO_MEMORY_PROBE_NOTE = """
MEMORY PROBE (NO MEMORY): this episode starts with a guided tour. While the text begins "Guided tour",
the guide moves you and your action is ignored; return command none with repeat 1. Each such decision
shows one moment of the tour: an arrival, something read, something demonstrated, or a stretch of road.
No persistent memory is available; only the current observation and recent history persist.
When the text says "Your turn:", act on the instruction. Scores are not shown to you."""

EXTERNAL_MEMORY_PROBE_NOTE = """
MEMORY PROBE (EXTERNAL MEMORY): this episode starts with a guided tour. While the text begins "Guided tour",
the guide moves you and your action is ignored; return command none with repeat 1. Each such decision
shows one moment of the tour: an arrival, something read, something demonstrated, or a stretch of road.
An external memory system manages long-term memory for you and supplies retrieved context in the
observation payload's "memory" field; do not output a memory field in your JSON action.
When the text says "Your turn:", act on the instruction. Scores are not shown to you."""


def action_schema() -> dict:
    """Memory-free Wildlands model action JSON schema."""
    return deepcopy(schema_wildlands())


def decode_action(payload: dict):
    """Validate and decode a memory-free Wildlands model JSON reply."""
    return decode_wildlands(payload)


def _probe_guide(history_steps: int, *, external_memory: bool) -> str:
    """Build the Wildlands probe system prompt directly from the neutral interface."""
    memory_line = (
        'Long-term memory is maintained externally and supplied in the payload "memory" field\n'
        f'when available. Older images are unavailable; {history_steps} recent observations persist.'
        if external_memory else
        'No persistent memory is provided.\n'
        f'Older images are unavailable; only {history_steps} recent observations persist.'
    )
    return (
        "You control an embodied character in a Redpine Patrol course. Accomplish the current\n"
        "objective using only the supplied current image and sensors.\n"
        "You cannot access the simulator, reference controller, files, or external tools.\n"
        "Return one primitive action and its repeat count.\n"
        f"{memory_line}\n"
        "Learn task procedures by inspecting and experimenting; they are not supplied here.\n\n"
        + INTERFACE
        + " Return only JSON conforming to the supplied schema."
    )


def call_hook(fn, *args, **kwargs):
    """Invoke an optional hook passing only the keyword arguments its signature accepts."""
    if fn is None:
        return None
    sig = inspect.signature(fn)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    accepted = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **accepted)


def load_spec(spec: str):
    """Import ``module:attribute`` and return ``(callable_obj, provenance_dict)``."""
    module_name, sep, attr_path = spec.partition(':')
    if not sep or not module_name or not attr_path:
        raise ValueError(f'Expected module:Attribute specification, got {spec!r}')
    module = importlib.import_module(module_name)
    obj = module
    for part in attr_path.split('.'):
        obj = getattr(obj, part)
    if not callable(obj):
        raise ValueError(f'{spec!r} is not callable')
    source_file = getattr(module, '__file__', None)
    sha = hashlib.sha256(Path(source_file).read_bytes()).hexdigest() if source_file and Path(source_file).is_file() else None
    return obj, dict(spec=spec, module=module.__name__, sha256=sha)


def load_config(value: str | dict | Path | None) -> dict:
    """Parse an inline JSON object, a path to a JSON file, or a dict."""
    if value is None or value == '':
        return {}
    if isinstance(value, dict):
        return deepcopy(value)
    path = Path(value)
    text = path.read_text() if path.is_file() else str(value)
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError('memory_config must be a JSON object')
    return parsed


def _instantiate(factory, **context):
    """Call a user factory with whichever context kwargs it accepts (or none)."""
    sig = inspect.signature(factory)
    params = sig.parameters
    if not params:
        return factory()
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return factory(**context)
    accepted = {k: v for k, v in context.items() if k in params}
    # If the factory takes a single positional config/context dict, pass memory_config.
    if not accepted and len(params) == 1:
        param = next(iter(params.values()))
        if param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            return factory(context.get('config', {}))
    return factory(**accepted)


def readable_action(action: dict, repeat: int = 1) -> dict:
    """Convert a native Wildlands action dict into a JSON-serializable summary for memory updates."""
    out = plain(action)
    cmd = out.get('command')
    if isinstance(cmd, int) and 0 <= cmd < len(COMMANDS):
        out['command'] = COMMANDS[cmd]
    out['repeat'] = int(repeat)
    return out


class ProbeMemory:
    """Base class / protocol for pluggable Tier-2 probe memory methods.

    Implement ``retrieve`` and ``update`` (other hooks are optional). Only
    allowlisted sensor dicts (and optionally detached RGB arrays) are passed;
    evaluator ``info``, ``probe``, answers, and environment handles are never
    exposed.
    """

    name: str = 'custom'

    def reset(self, episode: dict) -> None:
        """Clear memory state before a fresh (non-carried) episode."""

    def on_episode_start(self, episode: dict) -> None:
        """Called at the start of every episode (including carried episodes)."""

    def retrieve(self, observation: dict, *, mission: str, phase: str, decision: int,
                 recent_history: list, rgb: np.ndarray | None = None):
        """Return memory context (str or JSON-serializable object, or None) for this decision."""
        return ''

    def update(self, observation: dict, *, action: dict, repeat: int, phase: str, decision: int,
               next_observation: dict, mission: str, rgb: np.ndarray | None = None,
               next_rgb: np.ndarray | None = None) -> None:
        """Update memory after the decision's step(s) complete."""

    def on_episode_end(self, outcome: dict) -> None:
        """Called at episode end with non-privileged outcome metadata."""

    def guide_note(self) -> str:
        """Optional instructions appended to the acting model's system guide."""
        return ''

    def stats(self) -> dict:
        """Optional memory-side accounting (e.g. memory_llm_calls, memory_input_tokens, store_items)."""
        return {}

    def snapshot(self):
        """Optional JSON-serializable summary of final memory state."""
        return ''


def _json_safe(value):
    """Ensure retrieved/snapshot values are strictly JSON-serializable."""
    encoded = json.dumps(plain(value), allow_nan=False)
    return json.loads(encoded)


class NoMemoryProbePolicy(WildlandsPolicy):
    """Memory-free Wildlands acting model for Tier-2 probes."""

    schema_name = 'wildlands_action_no_memory'
    policy_name = 'wildlands_no_memory'

    def __init__(self, client, *, model='gpt-6.1-sol', effort='medium', history_steps=6, max_calls=300):
        super().__init__(client, model=model, effort=effort,
                         history_steps=history_steps, max_calls=max_calls)
        self.guide = _probe_guide(self.history_steps, external_memory=False) + NO_MEMORY_PROBE_NOTE

    def decide(self, observation, mission, *, phase=None):
        return super().decide(observation, mission)


class ExternalMemoryProbePolicy(WildlandsPolicy):
    """Memory-free Wildlands acting model paired with a pluggable :class:`ProbeMemory`."""

    schema_name = 'wildlands_action_external_memory'
    policy_name = 'wildlands_external_memory'

    def __init__(self, client, memory_adapter, *, model='gpt-6.1-sol', effort='medium',
                 history_steps=6, max_calls=300):
        if not callable(getattr(memory_adapter, 'retrieve', None)) or not callable(getattr(memory_adapter, 'update', None)):
            raise TypeError('External memory adapter must implement retrieve(...) and update(...)')
        super().__init__(client, model=model, effort=effort,
                         history_steps=history_steps, max_calls=max_calls)
        self.memory_adapter = memory_adapter
        extra = ''
        guide_hook = getattr(memory_adapter, 'guide_note', None)
        if callable(guide_hook):
            extra = str(guide_hook() or '')
        self.guide = _probe_guide(self.history_steps, external_memory=True) + EXTERNAL_MEMORY_PROBE_NOTE
        if extra.strip():
            self.guide = self.guide + '\n\n' + extra.strip()
        self.retrieve_calls = 0
        self.update_calls = 0
        self.retrieve_seconds = 0.0
        self.update_seconds = 0.0
        self._last_retrieve_seconds = 0.0
        self._last_retrieved_chars = 0
        self._last_action_payload = None
        self.memory_trace = []

    def on_episode_start(self, episode: dict, *, carry_memory: bool = False) -> None:
        self.memory_trace = []
        if not carry_memory:
            call_hook(getattr(self.memory_adapter, 'reset', None), deepcopy(episode))
        call_hook(getattr(self.memory_adapter, 'on_episode_start', None), deepcopy(episode))

    def decide(self, observation, mission, *, phase='agent'):
        from PIL import Image
        if self.calls >= self.max_calls:
            raise RuntimeError('Model decision budget exhausted')
        sensors = self.describe(observation)
        rgb = observation['rgb'].copy() if 'rgb' in observation and observation['rgb'] is not None else None
        decision = self.calls + 1
        t0 = time.monotonic()
        retrieved = call_hook(
            self.memory_adapter.retrieve,
            deepcopy(sensors),
            mission=mission,
            phase=phase,
            decision=decision,
            recent_history=deepcopy(list(self.history)),
            rgb=rgb,
        )
        elapsed = time.monotonic() - t0
        self.retrieve_calls += 1
        self.retrieve_seconds += elapsed
        self._last_retrieve_seconds = elapsed
        payload = dict(mission=mission, decision=decision, decision_budget=self.max_calls,
                       observation=sensors, recent_history=list(self.history))
        if retrieved is not None:
            safe_mem = _json_safe(retrieved)
            payload['memory'] = safe_mem
            self._last_retrieved_chars = len(safe_mem) if isinstance(safe_mem, str) else len(json.dumps(safe_mem))
        else:
            self._last_retrieved_chars = 0
        buffer = io.BytesIO()
        Image.fromarray(observation['rgb']).save(buffer, format='PNG')
        self.last_request = payload
        self.last_response = None
        self.calls += 1
        start = time.monotonic()
        response = self.client.responses.create(
            model=self.model, instructions=self.guide,
            input=[dict(role='user', content=[
                dict(type='input_text', text=json.dumps(payload, allow_nan=False)),
                dict(type='input_image',
                     image_url='data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode(),
                     detail='high'),
            ])],
            reasoning=dict(effort=self.effort),
            text=dict(format=dict(type='json_schema', name=self.schema_name, strict=True, schema=self.schema())),
            max_output_tokens=4096, store=False,
        )
        usage = response.usage.model_dump() if response.usage else {}
        self.input_tokens += int(usage.get('total_input_tokens', usage.get('input_tokens', 0)))
        self.output_tokens += int(usage.get('output_tokens', 0))
        self.last_response = dict(response_id=response.id, model=response.model, status=response.status,
                                  latency_seconds=time.monotonic() - start, usage=usage,
                                  output_text=response.output_text)
        if response.status != 'completed':
            raise RuntimeError('Model response incomplete')
        result = json.loads(response.output_text)
        action, repeat = self.decode(result)
        self._last_action_payload = deepcopy(result)
        self.history.append(dict(observation={k: sensors[k] for k in ('text', 'proprio')}, action=result))
        return action, repeat

    def observe_outcome(self, obs_before, action, repeat, phase, next_obs, mission) -> dict:
        sensors_before = self.describe(obs_before)
        sensors_after = self.describe(next_obs)
        rgb = obs_before['rgb'].copy() if 'rgb' in obs_before and obs_before['rgb'] is not None else None
        next_rgb = next_obs['rgb'].copy() if 'rgb' in next_obs and next_obs['rgb'] is not None else None
        action_summary = deepcopy(self._last_action_payload) if self._last_action_payload is not None else readable_action(action, repeat)
        t0 = time.monotonic()
        call_hook(
            self.memory_adapter.update,
            deepcopy(sensors_before),
            action=action_summary,
            repeat=int(repeat),
            phase=phase,
            decision=self.calls,
            next_observation=deepcopy(sensors_after),
            mission=mission,
            rgb=rgb,
            next_rgb=next_rgb,
        )
        elapsed = time.monotonic() - t0
        self.update_calls += 1
        self.update_seconds += elapsed
        entry = dict(
            decision=self.calls,
            phase=phase,
            retrieve_seconds=round(self._last_retrieve_seconds, 6),
            retrieved_chars=self._last_retrieved_chars,
            update_seconds=round(elapsed, 6),
            stats=self._adapter_stats(),
        )
        self.memory_trace.append(entry)
        return entry

    def on_episode_end(self, outcome: dict) -> None:
        call_hook(getattr(self.memory_adapter, 'on_episode_end', None), deepcopy(outcome))

    def _adapter_stats(self) -> dict:
        hook = getattr(self.memory_adapter, 'stats', None)
        if not callable(hook):
            return {}
        raw = hook() or {}
        if not isinstance(raw, dict):
            raise TypeError('memory_adapter.stats() must return a dict')
        return _json_safe(raw)

    def memory_stats(self) -> dict:
        out = dict(
            retrieve_calls=self.retrieve_calls,
            update_calls=self.update_calls,
            retrieve_seconds=round(self.retrieve_seconds, 6),
            update_seconds=round(self.update_seconds, 6),
        )
        out.update(self._adapter_stats())
        return out

    def memory_snapshot(self):
        hook = getattr(self.memory_adapter, 'snapshot', None)
        if not callable(hook):
            return ''
        return _json_safe(hook())


class GymAgentProbeAdapter:
    """Wrap a Gymnasium-style agent (``reset(seed)`` + ``__call__(obs)``) for ``probe_runner``."""

    policy_name = 'custom_gym_agent'

    def __init__(self, agent):
        self.agent = agent
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.last_request = None
        self.last_response = None
        self.memory = ''
        self.guide = ''

    def on_episode_start(self, episode: dict, *, carry_memory: bool = False) -> None:
        if not carry_memory and callable(getattr(self.agent, 'reset', None)):
            self.agent.reset(episode['instance'])
        call_hook(getattr(self.agent, 'on_episode_start', None), deepcopy(episode))

    def decide(self, observation, mission, *, phase=None):
        self.calls += 1
        action = self.agent(deepcopy(observation))
        return action, 1

    def on_episode_end(self, outcome: dict) -> None:
        call_hook(getattr(self.agent, 'on_episode_end', None), deepcopy(outcome))

    def memory_stats(self) -> dict:
        hook = getattr(self.agent, 'memory_stats', None) or getattr(self.agent, 'stats', None)
        return _json_safe(hook() or {}) if callable(hook) else {}

    def memory_snapshot(self):
        hook = getattr(self.agent, 'memory_snapshot', None) or getattr(self.agent, 'snapshot', None)
        if callable(hook):
            return _json_safe(hook())
        return getattr(self.agent, 'memory', '')


def build_memory_adapter(memory_method, *, config: dict | None = None, client=None,
                         model: str | None = None, effort: str | None = None):
    """Instantiate an external :class:`ProbeMemory` from ``module:Factory`` or return an instance."""
    cfg = load_config(config)
    if isinstance(memory_method, str):
        factory, provenance = load_spec(memory_method)
        adapter = _instantiate(factory, config=cfg, client=client, model=model, effort=effort)
        return adapter, provenance
    cls = type(memory_method)
    module = importlib.import_module(cls.__module__)
    source_file = getattr(module, '__file__', None)
    sha = hashlib.sha256(Path(source_file).read_bytes()).hexdigest() if source_file and Path(source_file).is_file() else None
    provenance = dict(spec=f'{cls.__module__}:{cls.__qualname__}', module=cls.__module__, sha256=sha)
    return memory_method, provenance


def build_custom_policy(policy_spec, *, action_space=None, config: dict | None = None, client=None,
                        model: str | None = None, effort: str | None = None,
                        max_calls: int = 300, history_steps: int = 6):
    """Instantiate a custom policy from ``module:Factory`` or wrap an existing object."""
    cfg = load_config(config)
    if isinstance(policy_spec, str):
        factory, provenance = load_spec(policy_spec)
        obj = _instantiate(
            factory,
            action_space=deepcopy(action_space) if action_space is not None else None,
            config=cfg,
            client=client,
            model=model,
            effort=effort,
            max_calls=max_calls,
            history_steps=history_steps,
        )
    else:
        obj = policy_spec
        cls = type(obj)
        module = importlib.import_module(cls.__module__)
        source_file = getattr(module, '__file__', None)
        sha = hashlib.sha256(Path(source_file).read_bytes()).hexdigest() if source_file and Path(source_file).is_file() else None
        provenance = dict(spec=f'{cls.__module__}:{cls.__qualname__}', module=cls.__module__, sha256=sha)
    if callable(getattr(obj, 'decide', None)):
        return obj, provenance
    if callable(obj):
        return GymAgentProbeAdapter(obj), provenance
    raise TypeError('Custom policy must implement decide(obs, mission) or __call__(obs)')


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_probe_runs(roots) -> dict:
    """Group replay-verified Tier-2 probe runs by family, knobs, control, model, and memory method."""
    groups = defaultdict(list)
    excluded = []
    seen = set()
    for root in roots:
        for cfg_path in sorted(Path(root).rglob('config.json')):
            folder = cfg_path.parent.resolve()
            if folder in seen:
                continue
            seen.add(folder)
            try:
                config = json.loads(cfg_path.read_text())
                if config.get('tier') != 2:
                    continue
                summary = json.loads((folder / 'summary.json').read_text())
                verified = json.loads((folder / 'verification.json').read_text())
                if not verified.get('replay_verified'):
                    raise ValueError('not replay verified')
                if _file_sha(folder / 'actions.jsonl') != summary.get('actions_sha256'):
                    raise ValueError('actions log modified')
            except (OSError, ValueError, KeyError) as exc:
                excluded.append(dict(directory=str(folder), reason=str(exc)))
                continue
            key_dict = dict(
                family=config['family'],
                dimension=config.get('dimension', config['family']),
                knobs=config.get('knobs', {}),
                control=bool(config.get('control', False)),
                model=config.get('model'),
                memory_method=config.get('memory_method') or 'note',
                policy=config.get('policy') or 'wildlands_no_memory',
                history_steps=config.get('history_steps', 6),
                carry_memory=bool(config.get('carry_memory', False)),
            )
            groups[json.dumps(key_dict, sort_keys=True)].append((config, summary))
    rows = []
    for key, items in sorted(groups.items()):
        meta = json.loads(key)
        scores = [float(s['score']) for _, s in items if s.get('score') is not None]
        valid_scores = [
            float(s['score'])
            for _, s in items
            if s.get('score') is not None and (s.get('probe', {}).get('validity') or {}).get('valid') is not False
        ]
        valid_flags = [
            bool((s.get('probe', {}).get('validity') or {}).get('valid'))
            for _, s in items
            if (s.get('probe', {}).get('validity') or {}).get('valid') is not None
        ]
        delays = [
            float(s['probe']['delay']['keyframe'])
            for _, s in items
            if (s.get('probe') or {}).get('delay') and s['probe']['delay'].get('keyframe') is not None
        ]
        decisions = [int(s.get('model_decisions', 0)) for _, s in items]
        input_tokens = [int(s.get('input_tokens', 0)) for _, s in items]
        mem_calls = [int((s.get('memory_stats') or {}).get('memory_llm_calls', 0)) for _, s in items]
        rows.append(dict(
            **meta,
            episodes=len(items),
            instances=sorted(int(c['instance']) for c, _ in items),
            mean_score=round(float(np.mean(scores)), 4) if scores else None,
            valid_mean_score=round(float(np.mean(valid_scores)), 4) if valid_scores else None,
            valid_fraction=round(float(np.mean(valid_flags)), 4) if valid_flags else None,
            mean_delay_keyframes=round(float(np.mean(delays)), 2) if delays else None,
            mean_decisions=round(float(np.mean(decisions)), 2) if decisions else None,
            mean_input_tokens=round(float(np.mean(input_tokens)), 1) if input_tokens else None,
            mean_memory_llm_calls=round(float(np.mean(mem_calls)), 2) if mem_calls else None,
        ))
    return dict(groups=rows, excluded=excluded)


def format_probe_report(report: dict) -> str:
    """Format :func:`summarize_probe_runs` output as a compact Markdown table."""
    groups = report['groups']
    if not groups:
        return 'No verified Tier-2 probe episodes found.'
    lines = [
        '| family | memory_method | model | control | knobs | n | score | valid_score | delay_kf | decisions | mem_llm_calls |',
        '|---|---|---|---|---|---:|---:|---:|---:|---:|---:|',
    ]
    for g in groups:
        knobs = ', '.join(f'{k}={v}' for k, v in sorted(g['knobs'].items()))
        score = f"{g['mean_score']:.3f}" if g['mean_score'] is not None else '—'
        vscore = f"{g['valid_mean_score']:.3f}" if g['valid_mean_score'] is not None else '—'
        delay = f"{g['mean_delay_keyframes']:.1f}" if g['mean_delay_keyframes'] is not None else '—'
        lines.append(
            f"| {g['family']} | {g['memory_method']} | {g['model']} | {int(g['control'])} | {knobs} | "
            f"{g['episodes']} | {score} | {vscore} | {delay} | {g['mean_decisions']:.1f} | {g['mean_memory_llm_calls']:.1f} |"
        )
    if report['excluded']:
        lines.append(f"\nExcluded {len(report['excluded'])} unverified or incomplete episode(s).")
    return '\n'.join(lines)
