"""Redpine Task A v9: a memory lapse cannot be repaired by going back for a second look."""
import numpy as np
import pytest

from owb.env.redpine_reference import COMMANDS, SYMBOLS, RedpineReferenceEnv
from owb.scripts.redpine_reference import WorkingMemoryReferencePolicy

SEED = 7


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


@pytest.fixture(scope='module')
def after(request):
    """The reference controller's state just after A02, and just after A07."""
    states = {}
    env = RedpineReferenceEnv('a', SEED)
    obs, _ = env.reset(seed=SEED)
    policy = WorkingMemoryReferencePolicy(env)
    request.addfinalizer(env.close)

    def run(milestone):
        nonlocal obs
        while not env._complete(env.by_id[milestone]):
            obs, *_ = env.step(policy(obs))
        return env

    states['run'] = run
    return states


def test_cache_lock_ends_with_a_retrospective_telemetry_query():
    env = RedpineReferenceEnv('a', SEED)
    env.reset(seed=SEED)
    try:
        metric, label, rank, index, sector = env.a08_telemetry_query
        assert (metric, rank, sector) not in {(q[0], q[2], q[4]) for q in env.a11_telemetry_queries}
        west = env.clue(env.by_id['A06'], role='inspect_west')
        assert f'{rank} summed {label} across sector {sector}' in west
        # Recompute the answer from the posted sheets alone.
        sums = dict.fromkeys(SYMBOLS, 0)
        for station in env.site_telemetry.values():
            for channel in station['channels']:
                if channel['sector'] == sector:
                    sums[channel['crest']] += channel[metric]
        lock = env.by_id['A08'].state['expected_lock']
        assert len(lock) == 4 and lock[3] == sorted(SYMBOLS, key=sums.get)[index]
        # Every sheet fits the 1024-character observation text beside the other parts.
        for milestone, role in (('A01', 'inspect'), ('A06', 'inspect'), ('A06', 'inspect_west')):
            assert len(env.clue(env.by_id[milestone], role=role)) < 700
    finally:
        env.close()


def test_sheets_come_down_and_training_workshops_shut(after):
    env = after['run']('A02')
    for milestone in ('A01', 'A02'):
        text = env.clue(env.by_id[milestone])
        assert 'telemetry' not in text and 'has been collected' in text
    assert 'telemetry' in env.clue(env.by_id['A03'])    # the station being worked on stays posted
    lift = env.by_id['A02']
    position = env.agent.pos.copy()
    stand_by(env, lift.targets['inspect'])
    obs, events = act(env, 'inspect', lift.targets['inspect'])
    assert events[0]['type'] == 'clue_exposed' and 'Load target' in events[0]['text']
    assert 'Metallurgy' not in events[0]['text']
    stand_by(env, lift.targets['brake'])
    obs, events = act(env, 'operate', lift.targets['brake'])
    assert events[0].get('reason') == 'workshop shut' and 'workshop is shut' in obs['text']
    env.agent.pos = position                             # hand the reference controller its own position back


def test_wrong_cache_and_wrong_lock_seal_the_caches(after):
    env = after['run']('A07')
    cache = env.by_id['A08']
    key = cache.targets['ckey0']
    stand_by(env, cache.targets['decoy_cache0'])
    obs, events = act(env, 'interact', cache.targets['decoy_cache0'])
    assert events[0]['type'] == 'spatial_wrong_cache' and 'seals for a minute' in obs['text']
    stand_by(env, key)
    assert act(env, 'operate', key)[1][0].get('reason') == 'ranger caches sealed'
    started = env.elapsed
    while env.elapsed < env.cache_sealed_until:
        act(env, 'none')
    assert 55 < env.elapsed - started <= 60
    for _ in range(4):                                   # four clicks of one symbol: a wrong entry
        assert act(env, 'operate', key)[1][0]['type'] == 'cache_key_click'
    stand_by(env, cache.targets['interact'])
    assert act(env, 'interact', cache.targets['interact'])[1][0]['type'] == 'cache_lock_trip'
    stand_by(env, key)
    assert act(env, 'operate', key)[1][0].get('reason') == 'ranger caches sealed'
