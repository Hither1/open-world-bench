"""Lemon-tart flow homes: rules of assign_homes, and seeds that build (RoboCasa's placement retries)."""
import numpy as np
import pytest

from owb.tasks import lemon_tart_flow as flow
from owb.tasks.lemon_tart import DISHWASHER, FRIDGE

# layout 001, as LemonTart passes them: sorted by name
DRAWERS = ("stack_1_main_group_2", "stack_1_main_group_3", "stack_1_main_group_4", "stack_4_main_group_2")
CABINETS = ("cab_1_main_group", "cab_2_main_group", "cab_main_main_group")

# Seeds that built before homes were constrained and redrawn: their episodes must not change.
SEED_1_HOMES = {
    "butter": FRIDGE, "egg": FRIDGE, "lemon": FRIDGE, "tart_pan": DISHWASHER, "bowl": DISHWASHER,
    "flour": "cab_main_main_group", "sugar": "cab_1_main_group", "recipe_card": "stack_4_main_group_2",
    "knife": "stack_1_main_group_2", "whisk": "stack_1_main_group_3", "saucepan": "stack_1_main_group_4",
}
SEED_31_HOMES = {
    "butter": FRIDGE, "egg": FRIDGE, "lemon": FRIDGE, "tart_pan": DISHWASHER, "whisk": DISHWASHER,
    "flour": "cab_2_main_group", "sugar": "cab_main_main_group", "recipe_card": "cab_1_main_group",
    "knife": "stack_1_main_group_3", "bowl": "stack_1_main_group_4", "saucepan": "stack_1_main_group_2",
}
SEED_39_HOMES = {
    "butter": FRIDGE, "egg": FRIDGE, "lemon": FRIDGE, "tart_pan": DISHWASHER, "bowl": DISHWASHER,
    "flour": "cab_main_main_group", "sugar": "stack_1_main_group_4", "recipe_card": "cab_2_main_group",
    "knife": "stack_1_main_group_3", "saucepan": "stack_1_main_group_2", "whisk": "stack_4_main_group_2",
}


def _check_rules(homes):
    assert set(homes) == set(flow.OBJECTS)
    assert all(homes[n] == FRIDGE for n in ("butter", "egg", "lemon"))
    assert homes["tart_pan"] == DISHWASHER
    washed = [n for n in flow.HAND_TOOLS if homes[n] == DISHWASHER]
    assert len(washed) == 1 and washed[0] not in flow.NOT_WASHER
    stored = [homes[n] for n in flow.OBJECTS if homes[n] not in (FRIDGE, DISHWASHER)]
    assert len(stored) == 6 and len(set(stored)) == 6
    for name in flow.DRAWER_ONLY:
        assert homes[name] == DISHWASHER or homes[name] in DRAWERS, (name, homes[name])


@pytest.mark.parametrize("seed,expected", [(1, SEED_1_HOMES), (31, SEED_31_HOMES), (39, SEED_39_HOMES)])
def test_first_draw_of_seeds_that_built_is_unchanged(seed, expected):
    assert flow.assign_homes(DRAWERS, CABINETS, np.random.default_rng([seed, 0])) == expected


def test_assign_homes_keeps_the_rules_and_is_deterministic():
    for seed in range(200):
        for k in range(3):
            homes = flow.assign_homes(DRAWERS, CABINETS, np.random.default_rng([seed, k]))
            _check_rules(homes)
            assert homes == flow.assign_homes(DRAWERS, CABINETS, np.random.default_rng([seed, k]))


def test_assign_homes_needs_six_places():
    with pytest.raises(ValueError):
        flow.assign_homes(DRAWERS[:2], CABINETS, np.random.default_rng(0))


def test_tools_can_be_homed_in_a_cabinet():
    homed = set()
    for seed in range(200):
        homes = flow.assign_homes(DRAWERS, CABINETS, np.random.default_rng([seed, 0]))
        homed |= {n for n in (*flow.HAND_TOOLS, "knife") if homes[n] in CABINETS}
    assert homed == {*flow.HAND_TOOLS, "knife"}


def _build(seed):
    from owb.tasks.lemon_tart_env import LemonTart
    # no renderer: homes, placement and the initial state do not depend on it
    env = LemonTart(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=seed,
                    flow="full", horizon=100, renderer="mujoco")
    env.reset()
    return env


def test_seed_1_episode_is_unchanged():
    pytest.importorskip("robocasa")
    env = _build(1)
    try:
        assert env.homes == SEED_1_HOMES
        assert tuple(env.knob_order.order) == ("function", "time", "temperature")
        assert env._homes_draw() == 0
    finally:
        env.close()


def test_previously_failing_seed_builds_with_its_final_homes():
    """Seed 2 drew the saucepan for the dishwasher, which never places: every one of 50 retries failed."""
    pytest.importorskip("robocasa")
    first = dict(SEED_1_HOMES)
    env = _build(2)
    try:
        _check_rules(env.homes)
        assert env.homes != first
        # the evaluator and the tracker score against the homes the episode was built with
        assert env.tracker.homes == env.homes
        assert env.evaluator_meta()["lemon_tart_homes"] == env.homes
        assert env.evaluator_state()["homes"] == env.homes
        for name in flow.OBJECTS:
            home = env.homes[name]
            if home in DRAWERS or home in CABINETS:
                assert env.tracker._in(env._sense_flow(), name, home), (name, home)
    finally:
        env.close()
