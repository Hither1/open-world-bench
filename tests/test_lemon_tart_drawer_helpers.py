"""Geometry helpers of the scripted controller used by take/put/stir/tip on any seed.

No simulation: the helpers are called on a bare FullChef with a stand-in env."""
import numpy as np
import pytest

from owb.scripts.lemon_tart_full import FullChef


class _Env:
    def __init__(self, cups):
        self.cups = cups

    def vessel_geometry(self, name):
        r, bottom, rim = self.cups[name]
        return {"centre": np.zeros(3), "radius": r, "bottom": bottom, "rim": rim}


def _chef(cups=None):
    chef = object.__new__(FullChef)
    chef.env = _Env(cups or FullChef.TIP_CUP)
    return chef


def test_tip_numbers_unchanged_on_the_seed1_vessels():
    chef = _chef()
    for v in ("bowl", "saucepan"):
        assert chef.tip_reach(v) == pytest.approx(FullChef.TIP_REACH[v], abs=1e-12)
        assert chef.tip_lift(v) == pytest.approx(FullChef.TIP_LIFT[v], abs=1e-12)


def test_tip_numbers_follow_a_shallow_wide_bowl():
    # seed 31: bowl_5, 5 cm deep
    chef = _chef(dict(FullChef.TIP_CUP, bowl=(0.0915, -0.0251, 0.0251)))
    r1, b1, t1 = FullChef.TIP_CUP["bowl"]
    assert chef.tip_reach("bowl") == pytest.approx(FullChef.TIP_REACH_SHALLOW)  # it drops the lump, does not throw it
    assert chef.tip_lift("bowl") == pytest.approx(0.26 + 0.0502 - (t1 - b1))
    assert chef.tip_lift("bowl") < FullChef.TIP_LIFT["bowl"]


def test_tip_reach_scales_with_the_radius_of_a_deep_enough_bowl():
    # seed 39: bowl_10, depth 0.73 of its radius: it throws the lump like the seed-1 bowl
    chef = _chef(dict(FullChef.TIP_CUP, bowl=(0.0793, -0.0429, 0.0148)))
    assert chef.tip_reach("bowl") == pytest.approx(0.16 * 0.0793 / FullChef.TIP_CUP["bowl"][0])


def test_whisk_offsets_scale_with_its_length():
    chef = _chef()
    chef._whisk_shape = {"dir": np.array([0.0, 1.0, 0.0]), "scale": 1.0, "axis": 1}
    assert np.allclose(chef.whisk_grip(), [0.0, -0.07, 0.0]) and chef.whisk_tip() == pytest.approx(0.13)
    chef._whisk_shape = {"dir": np.array([0.0, -1.0, 0.0]), "scale": 0.183 / FullChef.WHISK_LEN, "axis": 1}
    assert np.allclose(chef.whisk_grip(), [0.0, 0.07 * 0.183 / FullChef.WHISK_LEN, 0.0])
    assert chef.whisk_tip() == pytest.approx(0.13 * 0.183 / FullChef.WHISK_LEN)


def test_base_stands_beside_an_open_drawer_never_in_front_of_it():
    chef = _chef()
    chef.open_drawers = lambda: ["stack_4_main_group_2"]
    chef.drawer_state = lambda name: (np.array([3.865, -1.2, 0.8]), 0.5)
    assert chef.stand_x(3.84) == pytest.approx(3.865 - FullChef.SIDE_GAP)
    assert chef.stand_x(4.30) == pytest.approx(3.865 + FullChef.SIDE_GAP)  # the nearer side
    assert chef.stand_x(2.0) == pytest.approx(2.0)
    chef.open_drawers = lambda: []
    assert chef.stand_x(3.84) == pytest.approx(3.84)
    assert chef.stand_x(0.1) == pytest.approx(FullChef.STAND_X[0])
