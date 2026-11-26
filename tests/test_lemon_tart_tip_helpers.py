"""Helpers of the tip (no simulation: a bare FullChef with a stand-in env and mesh)."""
import numpy as np
import pytest

from owb.scripts.lemon_tart_full import FullChef


class _Env:
    def __init__(self, radius):
        self.radius = radius

    def vessel_geometry(self, name):
        return {"centre": np.zeros(3), "radius": self.radius, "bottom": -0.034, "rim": 0.033}


def _pan(handle_z):
    """A round pan of radius 0.09 (rim points round the wall), with a handle out along +y."""
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    wall = np.concatenate([np.c_[0.09 * np.cos(a), 0.09 * np.sin(a), np.full_like(a, z)] for z in (-0.034, -0.01, 0.033)])
    t = np.linspace(0.09, 0.215, 20)
    handle = np.c_[np.zeros_like(t), t, np.full_like(t, handle_z)]
    return np.concatenate([wall, handle])


def _chef(radius, points):
    chef = object.__new__(FullChef)
    chef.env = _Env(radius)
    chef.d = object()
    chef.mesh_points = lambda name: points
    return chef


def test_cup_radius_leaves_out_a_low_handle():
    # seeds 12 and 47: the shallow saucepan's handle is below half its height, and
    # vessel_geometry's radius (0.215) reaches to the handle's end
    assert _chef(0.215, _pan(-0.02)).cup_radius("saucepan") == pytest.approx(0.09, abs=0.002)


def test_cup_radius_keeps_a_round_cup_and_a_flared_bowl():
    assert _chef(0.09, _pan(0.03)).cup_radius("saucepan") == pytest.approx(0.09)
    # a bowl wider at its rim than low down (seed 1's: 0.083 against 0.0715) keeps its radius
    a = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    bowl = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full_like(a, z)] for r, z in ((0.0715, -0.04), (0.083, 0.045))])
    assert _chef(0.083, bowl).cup_radius("bowl") == pytest.approx(0.083)


def test_cup_radius_without_a_simulator_is_vessel_geometry_s():
    chef = object.__new__(FullChef)
    chef.env = _Env(0.215)
    assert chef.cup_radius("saucepan") == pytest.approx(0.215)


class _SenseEnv:
    def __init__(self, grains=None, halves=None, lumps=None):
        self.st = {"grains": grains or {}, "halves": halves or {}, "lumps": lumps or {}}

    def _sense(self):
        return self.st


@pytest.mark.parametrize(
    "state, bowl, saucepan",
    [
        (dict(), False, False),
        (dict(grains={"flour": {"bowl": 0.6, "saucepan": 0.0, "kept": 0.4}}), True, False),
        (dict(grains={"egg": {"bowl": 0.0, "saucepan": 0.01, "kept": 0.0}}), False, False),
        (dict(halves={"butter": (None, "saucepan")}), False, True),
        (dict(lumps={"dough": "bowl", "curd": None}), True, False),
        (dict(lumps={"dough": "tart_pan", "curd": "saucepan"}), False, True),
    ],
)
def test_holds_something(state, bowl, saucepan):
    """tip fails on an empty vessel instead of reporting done: what counts as something in it."""
    from owb.bench.baselines.lemon_tart_skills import Skills

    skills = object.__new__(Skills)
    skills.env = _SenseEnv(**state)
    assert skills._holds_something("bowl") is bowl
    assert skills._holds_something("saucepan") is saucepan
