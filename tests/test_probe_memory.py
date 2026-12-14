"""Tests for pluggable Tier-2 probe memory methods, custom policies, and reporting."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from owb.bench.baselines.wildlands_reference import neutral
from owb.bench.probe_agents import nearby
from owb.bench.probe_memory import (
    ProbeMemory,
    action_schema,
    decode_action,
    format_probe_report,
    summarize_probe_runs,
)
from owb.bench.probe_runner import run
from owb.env.wildlands_probes import WildlandsProbeEnv


def _base_action(**changes):
    out = dict(
        move=[0, 0], look=[0, 0], vector=[0, 0, 0], buttons=[],
        command='none', target=0, slot=0, ingredients=[0, 0, 0, 0, 0], repeat=1,
    )
    out.update(changes)
    return out


class FakeWorkingModel:
    """Fake model without a memory output field: solves the working probe only if
    external memory supplies the dispatch code in payload['memory']."""

    def __init__(self):
        self.calls = 0
        self.requests = []
        self.step_idx = 0

    def create(self, **request):
        self.calls += 1
        self.requests.append(request)
        schema = request['text']['format']['schema']
        assert 'memory' not in schema['properties']
        assert 'memory' not in schema['required']
        payload = json.loads(request['input'][0]['content'][0]['text'])
        text = payload['observation']['text']
        mem = payload.get('memory')
        action = _base_action()
        if 'Your turn:' in text:
            keys = {label[4:]: tid for tid, label in nearby(text).items() if label.startswith('key ')}
            code_text = json.dumps(mem) if not isinstance(mem, str) else mem
            m = re.search(r'keypad code is ([\d ]+)\.', code_text)
            if m:
                digits = m.group(1).split()
                if self.step_idx < len(digits):
                    action.update(command='operate', target=keys[digits[self.step_idx]])
                    self.step_idx += 1
            else:
                # Without memory, guess digit '0' repeatedly (fails working probe).
                action.update(command='operate', target=keys['0'])
        return SimpleNamespace(
            id=f'r{self.calls}', model='fake', status='completed',
            usage=SimpleNamespace(model_dump=lambda: dict(input_tokens=100, output_tokens=20)),
            output_text=json.dumps(action),
        )


class RecordingMemory(ProbeMemory):
    """Test adapter that verifies the information boundary and records lifecycle hooks."""

    name = 'recording_memory'

    def __init__(self, config=None):
        self.config = dict(config or {})
        self.resets = 0
        self.starts = []
        self.ends = []
        self.retrieved_obs = []
        self.updated = []
        self.notes = []

    def reset(self, episode):
        self.resets += 1
        self.notes.clear()

    def on_episode_start(self, episode):
        self.starts.append(episode)

    def retrieve(self, observation, *, mission, phase, decision, recent_history, rgb=None):
        self.retrieved_obs.append((phase, decision, observation, rgb is not None))
        return list(self.notes)

    def update(self, observation, *, action, repeat, phase, decision, next_observation, mission,
               rgb=None, next_rgb=None):
        self.updated.append((phase, decision, observation, action, next_observation, rgb is not None, next_rgb is not None))
        if phase == 'guided' and 'Dispatch board:' in observation.get('text', ''):
            self.notes.append(observation['text'])
        if phase == 'guided' and 'stashes a ration pack' in observation.get('text', ''):
            self.notes.append(dict(stash_pos=observation['proprio'], text=observation['text']))

    def on_episode_end(self, outcome):
        self.ends.append(outcome)

    def guide_note(self):
        return 'CUSTOM MEMORY GUIDE NOTE.'

    def stats(self):
        return dict(memory_llm_calls=self.resets, store_items=len(self.notes))

    def snapshot(self):
        return dict(notes=list(self.notes))


def test_action_schema_and_decode_without_memory():
    s = action_schema()
    assert 'memory' not in s['properties'] and 'memory' not in s['required']
    act, rep = decode_action(_base_action())
    assert rep == 1 and act['command'] == 0
    with pytest.raises(ValueError):
        decode_action(_base_action(memory='smuggled'))


def test_no_memory_baseline_removes_memory_field_and_replays(tmp_path, monkeypatch):
    monkeypatch.setattr(WildlandsProbeEnv, 'render', lambda _: np.zeros((180, 320, 3), np.uint8))
    fake = FakeWorkingModel()
    summary = run(
        'working', 0, tmp_path / 'none', SimpleNamespace(responses=fake),
        knobs={'load': 3}, model='fake', transport='fake', memory_method='none', history_steps=0,
        max_calls=25,
    )
    assert (tmp_path / 'none' / 'verification.json').exists()
    config = json.loads((tmp_path / 'none' / 'config.json').read_text())
    assert config['memory_method'] == 'none'
    assert config['policy'] == 'wildlands_no_memory'
    assert config['history_steps'] == 0
    assert summary['memory_method'] == 'none'
    assert summary['input_tokens'] == fake.calls * 100
    # Verify no request ever included a memory key in the payload.
    for req in fake.requests:
        payload = json.loads(req['input'][0]['content'][0]['text'])
        assert 'memory' not in payload
        assert payload['recent_history'] == []


def test_external_memory_spec_solves_working_probe_and_enforces_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(WildlandsProbeEnv, 'render', lambda _: np.zeros((180, 320, 3), np.uint8))
    fake = FakeWorkingModel()
    summary = run(
        'working', 0, tmp_path / 'ext', SimpleNamespace(responses=fake),
        knobs={'load': 3}, model='fake', transport='fake',
        memory_method='examples.probe_memory:SpatialPlaceMemory',
        memory_config={'max_entries': 32},
    )
    assert summary['stop_reason'] == 'probe_complete'
    assert summary['score'] == 1.0
    assert summary['memory_method'] == 'examples.probe_memory:SpatialPlaceMemory'
    assert summary['memory_stats']['retrieve_calls'] == summary['model_decisions']
    assert summary['memory_stats']['update_calls'] == summary['model_decisions']
    assert summary['memory_stats']['store_items'] >= 1
    assert (tmp_path / 'ext' / 'verification.json').exists()
    config = json.loads((tmp_path / 'ext' / 'config.json').read_text())
    assert config['memory_method'] == 'examples.probe_memory:SpatialPlaceMemory'
    assert config['memory_config'] == {'max_entries': 32}
    assert config['memory_source']['module'] == 'examples.probe_memory'
    assert config['memory_source']['sha256']
    assert 'MEMORY FORMAT:' in (tmp_path / 'ext' / 'control-guide.txt').read_text()
    trace_rows = [json.loads(line) for line in (tmp_path / 'ext' / 'memory_trace.jsonl').read_text().splitlines()]
    assert len(trace_rows) == summary['model_decisions']


def test_external_memory_spatial_probe_information_boundary_and_carry(tmp_path, monkeypatch):
    monkeypatch.setattr(WildlandsProbeEnv, 'render', lambda _: np.zeros((180, 320, 3), np.uint8))
    mem = RecordingMemory()

    class PassiveModel:
        def __init__(self):
            self.calls = 0

        def create(self, **request):
            self.calls += 1
            return SimpleNamespace(
                id=f'p{self.calls}', model='fake', status='completed', usage=None,
                output_text=json.dumps(_base_action()),
            )

    # Episode 0 with carry_memory=True resets once and records the stash location during the guided tour.
    s0 = run(
        'spatial', 0, tmp_path / 'sp0', SimpleNamespace(responses=PassiveModel()),
        knobs={'route': 1}, model='fake', transport='fake', max_calls=12,
        memory_method=mem, carry_memory=True, episode_index=0,
    )
    assert mem.resets == 1
    assert len(mem.starts) == 1 and len(mem.ends) == 1
    assert any(isinstance(n, dict) and 'stash_pos' in n for n in mem.notes)
    # Information boundary: no probe/answer/events ever exposed to memory hooks.
    forbidden = {'probe', 'answer', 'events', 'score', 'first_cache_correct'}
    for _, _, obs, has_rgb in mem.retrieved_obs:
        assert has_rgb and forbidden.isdisjoint(obs)
    for _, _, obs, _, next_obs, has_rgb, has_next_rgb in mem.updated:
        assert has_rgb and has_next_rgb
        assert forbidden.isdisjoint(obs) and forbidden.isdisjoint(next_obs)
    assert forbidden.isdisjoint(mem.starts[0])
    assert forbidden.isdisjoint(mem.ends[0])
    assert s0['memory_stats']['store_items'] == len(mem.notes)

    # Episode 1 with carry_memory=True reuses the store without calling reset().
    prev_count = len(mem.notes)
    s1 = run(
        'spatial', 1, tmp_path / 'sp1', SimpleNamespace(responses=PassiveModel()),
        knobs={'route': 1}, model='fake', transport='fake', max_calls=2,
        memory_method=mem, carry_memory=True, episode_index=1,
    )
    assert mem.resets == 1
    assert len(mem.starts) == 2 and len(mem.ends) == 2
    assert len(mem.notes) >= prev_count
    assert json.loads((tmp_path / 'sp1' / 'config.json').read_text())['carried_from_previous'] is True
    assert s1['final_memory']['notes']


def test_custom_gym_policy_runs_with_transport_none_and_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(WildlandsProbeEnv, 'render', lambda _: np.zeros((180, 320, 3), np.uint8))

    class NeutralGymAgent:
        def __init__(self):
            self.seeds = []

        def reset(self, seed):
            self.seeds.append(seed)

        def __call__(self, obs):
            assert 'probe' not in obs and 'rgb' in obs
            return neutral()

    agent = NeutralGymAgent()
    summary = run(
        'spatial', 0, tmp_path / 'gym', None,
        knobs={'route': 1}, model='none', transport='none', max_calls=5, policy=agent,
    )
    assert agent.seeds == [0]
    assert summary['model_decisions'] == 5
    assert (tmp_path / 'gym' / 'verification.json').exists()

    # Mutually exclusive policy + non-default memory_method is rejected.
    with pytest.raises(ValueError, match='either memory_method or policy'):
        run('spatial', 0, tmp_path / 'bad', None, policy=agent, memory_method='none')

    # Illegal repeat on a non-repeatable command is caught and recorded as an interface error.
    class BadRepeatPolicy:
        def decide(self, obs, mission):
            a = neutral()
            a['command'] = 1  # inspect
            return a, 2

    err = run('spatial', 0, tmp_path / 'badrep', None, transport='none', max_calls=3, policy=BadRepeatPolicy())
    assert err['stop_reason'] == 'inference_or_interface_error'
    assert 'Only none/drag may repeat' in err['failure']['reason']


def test_probe_comparison_report_groups_by_memory_method_and_checks_integrity(tmp_path, monkeypatch, capsys):
    import sys
    from owb.bench import probe_runner
    monkeypatch.setattr(WildlandsProbeEnv, 'render', lambda _: np.zeros((180, 320, 3), np.uint8))
    run(
        'working', 0, tmp_path / 'run-none', SimpleNamespace(responses=FakeWorkingModel()),
        knobs={'load': 3}, model='fake', transport='fake', memory_method='none', history_steps=0, max_calls=100,
    )
    run(
        'working', 0, tmp_path / 'run-ext', SimpleNamespace(responses=FakeWorkingModel()),
        knobs={'load': 3}, model='fake', transport='fake',
        memory_method='examples.probe_memory:SpatialPlaceMemory',
    )
    report = summarize_probe_runs([tmp_path])
    assert not report['excluded']
    by_method = {g['memory_method']: g for g in report['groups']}
    assert set(by_method) == {'none', 'examples.probe_memory:SpatialPlaceMemory'}
    assert by_method['examples.probe_memory:SpatialPlaceMemory']['mean_score'] == 1.0
    assert by_method['none']['mean_score'] == 0.0
    md = format_probe_report(report)
    assert 'examples.probe_memory:SpatialPlaceMemory' in md and '| working | none |' in md

    # CLI --report prints the comparison table cleanly.
    monkeypatch.setattr(sys, 'argv', ['probe_runner', '--report', str(tmp_path)])
    probe_runner.main()
    captured = capsys.readouterr().out
    assert '| working | none |' in captured

    # Tampering with actions.jsonl excludes the episode from the report.
    (tmp_path / 'run-none' / 'actions.jsonl').write_text('{}\n')
    tampered = summarize_probe_runs([tmp_path])
    assert len(tampered['excluded']) == 1
    assert len(tampered['groups']) == 1
