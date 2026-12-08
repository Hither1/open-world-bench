"""Tier-2 memory probes (docs/memory-dimensions.md)."""
import json
import re
from types import SimpleNamespace

import numpy as np
import pytest

from owb.bench.baselines.wildlands_reference import neutral
from owb.bench.probe_agents import MemoryAgent, nearby
from owb.bench.probes import FAMILIES, knobs_for, validity
from owb.bench.tasks import get_task
from owb.env.wildlands_probes import WildlandsProbeEnv


def guided(env):
    seen = [env.reset(seed=env.instance)[0]]
    while env.phase == 'guided':
        seen.append(env.step(neutral())[0])
    return seen


def play(env, memory, seen):
    agent = MemoryAgent(env, memory, seed=env.instance)
    for obs in seen[:-1]:
        agent.observe(obs)
    obs = seen[-1]
    while not env._ended and not env.primary_determined():
        obs, *_ = env.step(agent.act(obs))
    if not env.result['done']:
        env.result.update(env._score(), done=True)
    return env.probe_summary()


def test_knobs_are_validated():
    assert knobs_for('working', {'load': 6})['load'] == 6
    with pytest.raises(ValueError, match='no knob'):
        knobs_for('working', {'delay': 8})
    with pytest.raises(ValueError, match='calibrated level'):
        knobs_for('episodic', {'delay': 9})
    assert validity('working', 4)['valid'] and not validity('working', 9)['valid']
    assert validity('episodic', 9)['valid'] and not validity('episodic', 3)['valid']


def test_registry_entries():
    for family in FAMILIES:
        spec = get_task(f'wildlands/probe-{family}-v1')
        assert spec.backend == 'wildlands_probe' and spec.task == family


def test_instances_share_the_world_and_simulation_rng():
    a = WildlandsProbeEnv('episodic', 0)
    b = WildlandsProbeEnv('episodic', 1)
    a.reset(seed=0)
    b.reset(seed=1)
    assert np.array_equal(a.world.vox, b.world.vox)
    assert a.np_random.bit_generator.state == b.np_random.bit_generator.state
    assert a.answer['events'] != b.answer['events']        # content differs, world does not


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_perfect_memory_solves_and_replay_is_deterministic(family):
    env = WildlandsProbeEnv(family, 0)
    seen = guided(env)
    assert env.phase == 'agent' and 'Your turn:' in seen[-1]['text']
    twin = WildlandsProbeEnv(family, 0)
    guided(twin)
    assert twin.state_digest() == env.state_digest()
    summary = play(env, 'perfect', seen)
    assert summary['score'] == 1.0, summary
    assert summary['validity']['valid'] is not False


def test_no_memory_fails_working_probe_and_window_follows_delay():
    env = WildlandsProbeEnv('working', 0)
    seen = guided(env)
    assert play(env, 'none', seen)['score'] == 0.0
    env = WildlandsProbeEnv('episodic', 1, knobs={'delay': 24})
    seen = guided(env)
    assert env.delay()['keyframe'] > 6
    event = 'locks a {} inside'.format(env.answer['events'][env.answer['query']]['item'])
    window = MemoryAgent(env, 'window:6')
    for obs in seen:
        window.observe(obs)
    assert not any(event in text for text, _ in window.recalled())       # outside a 6-step window
    perfect = MemoryAgent(env, 'perfect')
    for obs in seen:
        perfect.observe(obs)
    assert any(event in text for text, _ in perfect.recalled())


def test_observations_never_carry_scores_or_answers():
    env = WildlandsProbeEnv('episodic', 0)
    seen = guided(env)
    correct = env.answer['correct']
    query = env.answer['events'][env.answer['query']]
    test_text = seen[-1]['text']
    assert 'probe' not in seen[-1]
    assert f"{query['item']} at {query['place']}" not in test_text     # no answer statement at the test
    assert correct in [label[len('answer: '):] for label in nearby(test_text).values() if label.startswith('answer: ')]


@pytest.mark.parametrize('family', sorted(FAMILIES))
def test_control_posts_the_needed_information_at_the_test_site(family):
    env = WildlandsProbeEnv(family, 0, control=True)
    guided(env)
    test_pad = env.answer.get('test') or env.answer.get('keypad') or env.answer.get('stash')
    if family == 'spatial':
        assert env.beacon is not None
        return
    refs = [o for o in env.targets.values() if o['kind'] == 'reference' and o['pad'] == test_pad]
    assert len(refs) == 1
    text = refs[0]['text']
    if family == 'working':
        assert ' '.join(env.answer['code']) in text
    elif family == 'episodic':
        assert env.answer['correct'] in text
    elif family == 'semantic':
        assert all(f"{s} lever, {env.answer['rule'][s]}" in text for s in env.answer['symbols'])
    else:
        assert ', '.join(f'{s} lever' for s in env.answer['expected']) in text


class FakeResponses:
    """A scripted stand-in for the model transport: it remembers the dispatch board
    code in its memory note and keys it in on its turn."""

    def __init__(self):
        self.calls = 0

    def create(self, **request):
        self.calls += 1
        payload = json.loads(request['input'][0]['content'][0]['text'])
        text, memory = payload['observation']['text'], payload['memory']
        if (m := re.search(r'keypad code is ([\d ]+)\.', text)):
            memory = 'code ' + m.group(1)
        action = dict(move=[0, 0], look=[0, 0], vector=[0, 0, 0], buttons=[], command='none', target=0, slot=0,
                      ingredients=[0, 0, 0, 0, 0], repeat=1, memory=memory)
        if 'Your turn:' in text:
            digits = memory.split('code ')[1].split('|')[0].split()
            keys = {label[4:]: tid for tid, label in nearby(text).items() if label.startswith('key ')}
            done = memory.count('|')
            if done < len(digits):
                action.update(command='operate', target=keys[digits[done]], memory=memory + '|')
        return SimpleNamespace(id=f'r{self.calls}', model='fake', status='completed', usage=None,
                               output_text=json.dumps(action))


def test_model_runner_records_and_replays(tmp_path):
    from owb.bench.probe_runner import run
    client = SimpleNamespace(responses=FakeResponses())
    summary = run('working', 0, tmp_path / 'ep', client, knobs={'load': 3}, model='fake', transport='fake')
    assert summary['stop_reason'] == 'probe_complete' and summary['score'] == 1.0
    assert (tmp_path / 'ep' / 'verification.json').exists()
    config = json.loads((tmp_path / 'ep' / 'config.json').read_text())
    assert config['tier'] == 2 and config['knobs']['load'] == 3
    rows = [json.loads(line) for line in (tmp_path / 'ep' / 'actions.jsonl').read_text().splitlines()]
    assert {r['phase'] for r in rows} == {'guided', 'agent'}
    assert summary['model_decisions'] == len({r['decision'] for r in rows})


def test_memory_suite_lists_every_family_within_limits():
    from owb.bench.evaluation import load_suite
    suite = load_suite('memory-v1')
    assert suite['tier1_suite'] == 'core-v1'
    assert sorted(e['task'] for e in suite['tasks']) == sorted(f'wildlands/probe-{f}-v1' for f in FAMILIES)
    for entry in suite['tasks']:
        assert 0 < entry['max_steps'] <= get_task(entry['task']).max_steps
