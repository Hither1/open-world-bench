"""put(item, fridge) in the assisted skills says nothing about homes (no simulation)."""
import inspect

import numpy as np
import pytest

from owb.bench.baselines import lemon_tart_skills as ls
from owb.bench.baselines.lemon_tart_skills import FRIDGE_PUT, FRIDGE_SPOTS, ITEM_NAMES, Refused, Skills

SHELF_Z = 1.078


class _Driver:
    def __init__(self, pos):
        self.pos = {n: np.asarray(p, float) for n, p in pos.items()}

    def obj_pos(self, name):
        return self.pos[name].copy()


class _Chef:
    SHELF_Z = SHELF_Z


class _Env:
    def __init__(self, names):
        self.objects = {n: None for n in names}


def _skills(pos):
    skills = object.__new__(Skills)
    skills.env = _Env(pos)
    skills.driver = _Driver(pos)
    skills.chef = _Chef()
    return skills


def _counter():
    # everything out on the worktop, the egg cup back on the lower shelf where it started
    pos = {n: (1.0 + 0.2 * i, -0.4, 0.95) for i, n in enumerate(ITEM_NAMES)}
    pos["egg"] = (4.70, -0.513, 1.11)
    return pos


@pytest.mark.parametrize("name", sorted(set(ITEM_NAMES) - set(FRIDGE_PUT)))
def test_fridge_refuses_the_same_way_for_every_seed(name):
    # the refusal depends on the item only: no seed's homes put a tool, vessel, the tart
    # pan or the card in the fridge, and none is refused with a word about where it belongs
    with pytest.raises(Refused) as exc:
        _skills(_counter())._put_in_fridge(name, "out")
    assert str(exc.value) == "the hand cannot set that down in there"


def test_fridge_takes_any_small_item_whatever_its_home():
    # flour and sugar live in drawers or cabinets on every seed; they go in like the egg
    assert {"egg", "butter", "lemon", "flour", "sugar"} <= set(FRIDGE_PUT)
    assert "belong" not in inspect.getsource(ls)


def test_fridge_spot_is_the_same_for_every_item_and_skips_occupied_places():
    pos = _counter()
    pos["egg"] = (1.0, -0.6, 0.95)  # out on the counter: the shelf is empty
    skills = _skills(pos)
    assert {skills._fridge_spot(name) for name in FRIDGE_PUT} == {FRIDGE_SPOTS[0]}
    # the egg cup back where it started takes the first spot; everything else goes to the next
    pos["egg"] = (4.70, -0.513, 1.11)
    skills = _skills(pos)
    assert {skills._fridge_spot(name) for name in FRIDGE_PUT if name != "egg"} == {FRIDGE_SPOTS[1]}
    # with three spots taken, the last; a thing on the shelf above is no obstacle
    pos["flour"] = (FRIDGE_SPOTS[1][0], FRIDGE_SPOTS[1][1], SHELF_Z + 0.045)
    pos["sugar"] = (FRIDGE_SPOTS[2][0], FRIDGE_SPOTS[2][1], SHELF_Z + 0.04)
    pos["butter"] = (4.51, -0.56, 1.385)
    assert _skills(pos)._fridge_spot("lemon") == FRIDGE_SPOTS[3]
    pos["lemon"] = (FRIDGE_SPOTS[3][0], FRIDGE_SPOTS[3][1], SHELF_Z + 0.03)
    with pytest.raises(Refused, match="no room there"):
        _skills(pos)._put_in_fridge("butter", "out")
