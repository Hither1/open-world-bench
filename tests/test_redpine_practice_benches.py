"""Redpine Task A v10: the Mark II procedures are learned by trial at two harmless practice benches."""
import numpy as np
import pytest

from owb.env.redpine_reference import COMMANDS, PRACTICE_SITES, RedpineReferenceEnv
from owb.scripts.redpine_reference import WorkingMemoryReferencePolicy

SEED = 7
ROLE_WORDS = ('pawl', 'trim', 'bleed', 'collar', 'baffle', 'purge', 'shutter')


def act(env, name, target=0):
    action = dict(move=np.zeros(2, np.float32), look=np.zeros(2, np.float32), buttons=np.zeros(5, np.int8),
                  command=COMMANDS.index(name), slot=0, ingredients=np.zeros(5, np.int64), target=target,
                  vector=np.zeros(3, np.float32), pointer=np.zeros(2, np.float32), click=0)
    obs, _, _, _, info = env.step(action)
    return obs, info['events']


def stand_by(env, target):
    """Test-only placement beside a fixture; agents have no such action."""
    pos = np.asarray(env.targets[target]['pos'], float)
    for offset in ((-1.5, -1, 0), (1.5, -1, 0), (0, -1, -1.5), (0, -1, 1.5)):
        env.agent.pos = pos + np.array(offset)
        env.agent.vel[:] = 0
        if env._reachable(pos):
            return
    raise AssertionError(f'no stance beside target {target}')


def press(env, milestone, role):
    stand_by(env, milestone.targets[role])
    obs, events = act(env, 'operate', milestone.targets[role])
    return obs['text'], events[0]


@pytest.fixture(scope='module')
def course(request):
    env = RedpineReferenceEnv('a', SEED)
    obs, _ = env.reset(seed=SEED)
    policy = WorkingMemoryReferencePolicy(env)
    request.addfinalizer(env.close)

    def run(milestone):
        nonlocal obs
        while not env._complete(env.by_id[milestone]):
            obs, *_ = env.step(policy(obs))
        return env

    return run


def test_no_sheet_states_the_mark_ii_order():
    env = RedpineReferenceEnv('a', SEED)
    env.reset(seed=SEED)
    try:
        sheets = [env.clue(env.by_id[m]) for m in ('A01', 'A02', 'A03', 'A04', 'A05', 'A06')]
        sheets.append(env.clue(env.by_id['A06'], role='inspect_west'))
        for text in sheets:
            assert 'Field log' not in text and 'reverse' not in text and len(text) < 700
        assert 'MkII counterweight swap' in sheets[5] and 'MkII swaps: thermal' in sheets[6]
        for milestone in PRACTICE_SITES:
            text = env.clue(env.by_id[milestone])
            assert 'practice' in text and 'Mark II' in text and 'do no harm' in text
        bench, shaft = env.by_id['A04'].state, env.by_id['A05'].state
        assert (bench['mark'], bench['heavy'], bench['seized'], bench['target_mass']) == (2, True, False, 430)
        assert (shaft['mark'], shaft['flue_mode'], shaft['soot']) == (2, 'damp', 'fouled')
    finally:
        env.close()


def test_counterweight_bench_gives_outcomes_only_and_does_no_harm(course):
    env = course('A03')
    bench = env.by_id['A04']
    home, health = env.agent.pos.copy(), env.agent.health
    trip = 'the counterweight trips and ejects all slabs back to the rack'
    # The Mark I order (pawl first) trips; so does anything else out of turn.
    for role, reason in (('brake', 'trim_first'), ('pin', 'pawl_unlocked'), ('bleed', 'bleed_trip')):
        text, event = press(env, bench, role)
        assert (event['type'], event['reason']) == ('brake_trip', reason)
        assert trip in text and not any(word in text for word in ROLE_WORDS)
    # The Mark II order clicks, with no role named.
    for role in ('trim', 'brake'):
        text, event = press(env, bench, role)
        assert event['type'] == 'counterweight_control' and 'the mechanism clicks' in text
        assert not any(word in text for word in ROLE_WORDS)
    assert bench.state['trimmed'] and bench.state['braked']
    text, event = press(env, bench, 'trim')              # heavy-trim after the pawl: too late
    assert (event['type'], event['reason']) == ('brake_trip', 'trim_late')
    assert not bench.state['trimmed'] and not bench.state['braked']
    assert env.agent.health == health and env.procedural_trips == 0
    env.agent.pos = home
    course('A04')                                        # the reference controller finishes the bench
    text, event = press(env, bench, 'brake')
    assert event.get('reason') == 'workshop shut'
    env.agent.pos = home


def test_thermal_bench_gives_outcomes_only_and_does_no_harm(course):
    env = course('A04')
    shaft = env.by_id['A05']
    home, health = env.agent.pos.copy(), env.agent.health
    fault = 'the shaft coughs out and resets'
    text, event = press(env, shaft, 'vent')
    assert event['type'] == 'thermal_control' and 'a flue control shifts' in text
    text, event = press(env, shaft, 'purge')             # the Mark I order (purge first) resets the shaft
    assert (event['type'], event['reason']) == ('thermal_fault', 'purge_early')
    assert fault in text and 'scorch' not in text and not any(word in text for word in ROLE_WORDS)
    assert not shaft.state['vent']
    for role in ('vent', 'damper', 'purge'):
        text, event = press(env, shaft, role)
        assert event['type'] == 'thermal_control' and 'a flue control shifts' in text
    text, event = press(env, shaft, 'damper')            # baffle after the purge: too late
    assert (event['type'], event['reason']) == ('thermal_fault', 'damper_fault')
    assert env.agent.health == health and env.procedural_trips == 0
    env.agent.pos = home
    course('A05')
    assert env.agent.health > 0
