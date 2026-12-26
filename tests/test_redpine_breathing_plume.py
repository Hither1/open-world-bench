"""Redpine Task A v11: riding a shaft's plume takes a timed launch that has to be practised."""
import numpy as np
import pytest

from owb.env.redpine_reference import (COMMANDS, PLUME_CATCH_TICKS, PLUME_PERIODS, PLUME_SURGE_TICKS, Y,
                                       RedpineReferenceEnv)
from owb.scripts.redpine_reference import WorkingMemoryReferencePolicy

SEED = 7
LEAD = 2          # a jump with the glider held opens the canopy two actions later


def act(env, jump=False, glide=False):
    action = dict(move=np.zeros(2, np.float32), look=np.zeros(2, np.float32), buttons=np.zeros(5, np.int8),
                  command=COMMANDS.index('none'), slot=0, ingredients=np.zeros(5, np.int64), target=0,
                  vector=np.zeros(3, np.float32), pointer=np.zeros(2, np.float32), click=0)
    action['buttons'][0], action['buttons'][3] = jump, glide
    obs, _, _, _, info = env.step(action)
    return obs['text'], info['events']


@pytest.fixture(scope='module')
def course(request):
    env = RedpineReferenceEnv('a', SEED)
    obs, _ = env.reset(seed=SEED)
    policy = WorkingMemoryReferencePolicy(env)
    request.addfinalizer(env.close)

    def lit(milestone):
        """Let the reference controller light the shaft and walk to the launch mark, then hand over."""
        nonlocal obs
        shaft = env.by_id[milestone]
        while not (env.current is shaft and shaft.state['heat'] and policy.explanation == 'Wait for the plume to surge'):
            obs, *_ = env.step(policy(obs))
            assert not env._complete(shaft)
        return env, shaft

    def finish(milestone):
        nonlocal obs
        while not env._complete(env.by_id[milestone]):
            obs, *_ = env.step(policy(obs))
        return env

    return lit, finish


def launch(env, shaft, phase):
    """Wait on the ground, then jump with the glider held so the canopy opens `phase` actions into a beat."""
    period = env.plume_beat[0]
    while (env._plume_ticks(shaft) + LEAD - phase) % period or env._plume_ticks(shaft) + LEAD < 0:
        act(env)
    text, events = act(env, jump=True, glide=True)
    heights = []
    for _ in range(4):
        text, more = act(env, glide=True)
        events += more; heights.append(env.agent.pos[1])
    return text, events, max(heights)


def land(env):
    while not env.agent.on_ground:
        act(env)


def test_beat_is_per_seed_and_task_b_keeps_continuous_lift():
    beats = set()
    for seed in (1, 7, 19, 23):
        env = RedpineReferenceEnv('a', seed)
        env.reset(seed=seed)
        period, delay = env.plume_beat
        assert period in PLUME_PERIODS and 9 <= delay < 18
        assert 'breathes in a steady beat' in env.clue(env.by_id['A03'])
        assert 'beat' not in env.clue(env.by_id['A05']) and str(period) not in env.clue(env.by_id['A03'])[-90:]
        beats.add(env.plume_beat); env.close()
    assert len(beats) > 1
    env = RedpineReferenceEnv('b', SEED)
    env.reset(seed=SEED)
    assert env.plume_beat is None and all('lit_step' not in m.state for m in env.milestones)
    env.close()


def test_training_shaft_teaches_the_timing(course):
    lit, finish = course
    env, shaft = lit('A03')
    period, health = env.plume_beat[0], env.agent.health
    assert 'Plume: slack' in act(env)[0]
    # Late: the canopy opens after the catch window. No lift, no reset, and the workshop says why.
    text, events, top = launch(env, shaft, PLUME_CATCH_TICKS + 1)
    assert 'slips past it; open it just as a surge begins' in text and 'Plume: surging' in text
    assert shaft.state['heat'] and top < Y + 2.5 and not any(e['type'] == 'updraft' for e in events)
    land(env)
    # The air over the hearth is part of the plume: a canopy opened there is answered the same way.
    x, z = shaft.site
    env.agent.pos[:] = (x + 3.7, Y + .01, z + 4.5); env.agent.vel[:] = 0
    act(env); env.plume_note = ''               # so the line asserted below is this attempt's
    text, events, top = launch(env, shaft, PLUME_CATCH_TICKS + 2)
    assert 'slips past it; open it just as a surge begins' in text and shaft.state['heat']
    land(env)
    env.agent.pos[:] = (x + 3.7, Y + .01, z + 4.5); env.agent.vel[:] = 0
    act(env)
    # Slack: the canopy smothers the hearth and the shaft resets, at no cost in a workshop.
    text, events, top = launch(env, shaft, PLUME_SURGE_TICKS + 3)
    assert any(e['type'] == 'thermal_fault' and e['reason'] == 'smothered' for e in events)
    assert 'smothered the draft; open it just as a surge begins' in text and 'Plume:' not in text
    assert not shaft.state['heat'] and not shaft.state['vent'] and env.procedural_trips == 0
    assert health - env.agent.health < 1.0      # the smother is free; standing by the fire may singe
    land(env)
    # On the beat: the reference controller relights, launches into the surge and lands on the deck.
    finish('A03')
    assert shaft.state['landed'] and shaft.state['updraft_seen']


def test_practice_shaft_reports_outcomes_only(course):
    lit, finish = course
    env, shaft = lit('A05')
    health = env.agent.health
    text, events, top = launch(env, shaft, PLUME_SURGE_TICKS + 5)
    assert 'your canopy smothers the slack draft; the hearth dies and the shaft resets' in text
    assert 'just as a surge begins' not in text and 'scorch' not in text
    assert not shaft.state['heat'] and env.agent.health == health
    land(env)
    env, shaft = lit('A05')
    text, events, top = launch(env, shaft, 1)             # the second action of a surge still catches it
    assert 'the surge fills your canopy' in text and any(e['type'] == 'updraft' for e in events)
    assert top > Y + 2.5
    land(env)
    finish('A05')


def test_deferred_shaft_charges_for_a_smother(course):
    lit, finish = course
    env, shaft = lit('A10')
    health, trips = env.agent.health, env.procedural_trips
    text, events, top = launch(env, shaft, PLUME_SURGE_TICKS + 2)
    assert 'the shaft backfires, scorching you and resetting' in text
    assert env.agent.health == max(1.0, health - 15.0) and env.procedural_trips == trips + 1
    land(env)
    finish('A10')
