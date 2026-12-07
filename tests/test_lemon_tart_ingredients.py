"""Ingredient handling of the skills, from live geometry: how the hand comes in for an
item on a fridge shelf, which point of the knife's edge goes onto the seam, and the
refusals of pour and add. No simulation: a bare FullChef / Skills with stand-ins."""
import numpy as np
import pytest

from owb.bench.baselines import lemon_tart_skills as lts
from owb.scripts.lemon_tart_full import FullChef

SIZES = {  # size, top and bottom offsets, as on every seed (lemon_tart_prep)
    "lemon": ((0.06, 0.09, 0.055), 0.0275),
    "butter": ((0.027, 0.132, 0.03), 0.015),
    "egg": ((0.054, 0.054, 0.065), 0.0325),
    "saucepan": ((0.179, 0.337, 0.098), 0.049),
}


class _Obj:
    def __init__(self, name):
        size, h = SIZES[name]
        self.size = np.array(size)
        dy = -0.075 if name == "saucepan" else 0.0
        self.top_offset = np.array([0.0, dy, h])
        self.bottom_offset = np.array([0.0, dy, -h])


class _Driver:
    def __init__(self, pos):
        self.pos = {n: np.asarray(p, float) for n, p in pos.items()}
        self.said = []

    def obj_pos(self, name):
        return self.pos[name].copy()

    def obj_R(self, name):
        return np.eye(3)

    def say(self, *args):
        self.said.append(" ".join(map(str, args)))


class _Env:
    def __init__(self, names):
        self.objects = {n: _Obj(n) for n in names}


def _chef(pos, ceiling=1.667):
    chef = object.__new__(FullChef)
    chef.d = _Driver(pos)
    chef.env = _Env(pos)
    chef.ceiling_above = lambda name: ceiling
    chef.appliance_footprints = lambda: {}
    return chef


# the top shelf on seed 26: the lemon behind the butter (front left) and the egg cup (front right)
SEED26 = {"lemon": (4.546, -0.43, 1.397), "butter": (4.478, -0.575, 1.385), "egg": (4.623, -0.523, 1.402)}
# the lower shelf on seed 1, where the straight approach works
SEED1 = {"lemon": (4.565, -0.448, 1.105), "butter": (4.49, -0.506, 1.093), "egg": (4.629, -0.609, 1.11)}
# the lower shelf on seed 20: the egg cup 14.5 cm straight in front of the lemon (the butter is upstairs)
SEED20 = {"lemon": (4.694, -0.431, 1.105), "egg": (4.711, -0.576, 1.11)}


def test_fridge_approach_stays_square_where_nothing_is_in_the_way():
    chef = _chef(SEED1, ceiling=1.365)
    for name in ("lemon", "butter", "egg"):
        pitch, heading, width = chef.fridge_approach(name, chef.FRIDGE_PITCH[name])
        assert pitch == chef.FRIDGE_PITCH[name]
        assert np.allclose(heading, (0.0, 1.0)) and width is None


def test_fridge_approach_keeps_the_palm_off_an_egg_cup_in_front():
    chef = _chef(SEED26)
    pitch0 = chef.FRIDGE_PITCH["lemon"]
    pitch, heading, width = chef.fridge_approach("lemon", pitch0)
    assert (pitch, tuple(np.round(heading, 6))) != (pitch0, (0.0, 1.0))

    def reach(pitch, heading):
        h = np.array([heading[0], heading[1], 0.0])
        a = np.deg2rad(pitch)
        approach = h * np.cos(a) + np.array([0.0, 0.0, -np.sin(a)])
        R = lts_grip_R(approach, np.cross([0.0, 0.0, 1.0], h))
        c = np.asarray(SEED26["lemon"])
        return chef.hand_hits(chef.box_points("egg"), [(c - approach * 0.12 * s, R) for s in np.linspace(0, 1, 7)])

    assert reach(pitch0, (0.0, 1.0)) > 0.02  # straight on, the palm comes down into the cup
    assert reach(pitch, heading) < chef.FRIDGE_GRAZE_TALL
    # nothing else on the shelf near the egg cup and the butter: they are taken square on
    for name in ("butter", "egg"):
        assert chef.fridge_approach(name, chef.FRIDGE_PITCH[name])[0] == chef.FRIDGE_PITCH[name]


def test_fridge_approach_comes_in_steeper_over_an_egg_cup_straight_in_front():
    # Square on at 30 deg the palm only grazes the cup's box on paper (5 mm), but the
    # arm does not run exactly along that line: seed 20 landed on the rim, tilted the
    # cup and knocked it over putting the lemon back. The steeper wrist keeps clear.
    chef = _chef(SEED20, ceiling=1.365)
    pitch, heading, width = chef.fridge_approach("lemon", chef.FRIDGE_PITCH["lemon"])
    assert pitch > chef.FRIDGE_PITCH["lemon"]
    # once the lemon is out the egg cup itself is taken as usual
    del chef.d.pos["lemon"], chef.env.objects["lemon"]
    assert chef.fridge_approach("egg", chef.FRIDGE_PITCH["egg"])[0] == chef.FRIDGE_PITCH["egg"]


class _HopDriver:
    def __init__(self, base, eef):
        self.base, self.eef, self.said, self.went = np.asarray(base, float), np.asarray(eef, float), [], None

    def base_pos(self):
        return self.base.copy()

    def eef_pos(self):
        return self.eef.copy()

    def base_goto(self, xy, yaw, **kw):
        self.went = ("straight", tuple(xy))

    def say(self, *args):
        self.said.append(" ".join(map(str, args)))


def _hop_chef(boxes):
    chef = object.__new__(FullChef)
    chef.d = _HopDriver((3.30, -1.03), (3.30, -0.55, 1.00))
    chef.open_drawers = lambda: []
    chef.appliance_footprints = lambda: boxes
    chef.drive = lambda x, y: setattr(chef.d, "went", ("lane", (x, y)))
    return chef


def test_drive_holding_goes_straight_only_when_no_appliance_is_along_the_hop():
    chef = _hop_chef({})
    chef.drive_holding(2.90, -1.15)
    assert chef.d.went[0] == "straight"
    # a toaster oven (door swept out in front) on the worktop between the half and the bowl
    chef = _hop_chef({"toaster_oven": (3.00, 3.20, -0.70, -0.30)})
    chef.drive_holding(2.90, -1.15)
    assert chef.d.went[0] == "lane"
    # one further back along the wall, behind the hand's line, is not in the way
    chef = _hop_chef({"coffee_machine": (3.00, 3.20, -0.25, 0.05)})
    chef.drive_holding(2.90, -1.15)
    assert chef.d.went[0] == "straight"


def lts_grip_R(approach, finger):
    from owb.scripts.lemon_tart_reference import grip_R
    return grip_R(approach, finger)


def _top_down_hand(along):
    """hand_for stand-in: the knife held from straight above by its handle, the hand
    `em[1]` behind the point of the edge that goes onto the seam."""
    R = lts_grip_R([0.0, 0.0, -1.0], np.cross([0.0, 0.0, 1.0], along))

    def hand_for(point, em):
        return np.asarray(point, float) - along * em[1] + np.array([0.0, 0.0, 0.03]), R
    return hand_for


def test_cut_uses_the_middle_of_the_edge_when_the_hand_comes_down_clear():
    chef = _chef({"lemon": (3.30, -0.50, 0.946), "saucepan": (2.90, -0.55, 0.967)})
    along = np.array([1.0, 0.0, 0.0])
    em = chef.cut_edge_point("lemon", along, _top_down_hand(along))
    assert em[1] == pytest.approx(chef.EDGE_MID[1])


def test_cut_moves_the_hand_off_a_large_saucepan_beside_the_lemon():
    # seed 39: the large saucepan stands on the stove just left of the lemon (where the
    # hand straight behind the middle of the edge pushed it while coming down)
    chef = _chef({"lemon": (3.307, -0.498, 0.946), "saucepan": (3.09, -0.557, 0.967)})
    along = np.array([1.0, 0.0, 0.0])
    em = chef.cut_edge_point("lemon", along, _top_down_hand(along))
    assert em[1] < chef.EDGE_MID[1]  # nearer the heel: the hand closer to the lemon, away from the pan
    from owb.tasks import lemon_tart_prep as prep
    t = (em[1] - prep.EDGE[0][1]) / (prep.EDGE[1][1] - prep.EDGE[0][1])
    assert 0.05 < t < 0.95  # where the environment still counts the cut


def _knife_at(chef, name, along, t):
    """Knife pose with the edge point `t` (0 heel, 1 tip) on the seam of `name`, at its floor."""
    from owb.tasks import lemon_tart_prep as prep
    y = np.asarray(along, float) / np.linalg.norm(along)
    Rk = np.column_stack([np.cross(y, [0.0, 0.0, 1.0]), y, [0.0, 0.0, 1.0]])
    em = prep.EDGE[0] + t * (prep.EDGE[1] - prep.EDGE[0])
    p = chef.d.obj_pos(name)
    edge = np.array([p[0], p[1], p[2] - 0.5 * chef.env.objects[name].size[2]])
    return edge - Rk @ em, Rk


def test_knife_check_sees_the_handle_on_the_tart_pan_rim_and_a_turned_blade_clears_it():
    # seed 23: the butter set down 2.6 cm short of its spot, 23 cm from the tart pan;
    # blade along the seam, tip towards the fridge, the handle came down on the rim
    SIZES["tart_pan"] = ((0.136, 0.136, 0.027), 0.0135)
    chef = _chef({"butter": (4.074, -0.506, 0.935), "tart_pan": (3.841, -0.466, 0.932)})
    along = np.array([1.0, 0.0, 0.0])
    assert chef.knife_hits("butter", *_knife_at(chef, "butter", along, 0.6)) >= chef.GRAZE
    turned = np.array([np.cos(np.radians(15)), np.sin(np.radians(15)), 0.0])
    assert chef.knife_hits("butter", *_knife_at(chef, "butter", turned, 0.4)) < chef.GRAZE
    assert max(abs(a) for a in chef.CUT_TURNS) < 45.0  # inside the lenient cut rule's angle


class _Prep:
    def __init__(self, cut):
        self.cut = cut

    def state(self):
        return {"cut": dict(self.cut)}


def _skills(where, cut=None):
    sk = object.__new__(lts.Skills)
    sk.env = type("E", (), {})()
    sk.env.prep = _Prep(cut or {"butter": False, "lemon": False})
    keys = {1: ("item", "flour"), 2: ("item", "bowl"), 3: ("half", "butter:1"), 4: ("item", "saucepan")}
    sk._target = lambda tid, *classes: keys[tid]
    sk._where = lambda name: where.get(name, "out")
    sk._is_open = lambda key: True

    class _Chef:
        def __getattr__(self, name):
            raise AssertionError(f"the controller was used ({name}) by a skill that should have been refused")
    sk.chef = _Chef()
    return sk


def test_pour_is_refused_while_the_vessel_is_not_out():
    sk = _skills({"bowl": "stack_1_main_group_4"})
    with pytest.raises(lts.Refused, match="take it out first"):
        sk.do_pour(dict(target=1, destination=2))


def test_add_is_refused_before_the_item_is_cut_and_into_a_vessel_that_is_not_out():
    sk = _skills({})
    with pytest.raises(lts.Refused, match="not in view"):
        sk.do_add(dict(target=3, destination=2))
    sk = _skills({"bowl": "dishwasher"}, cut={"butter": True, "lemon": False})
    with pytest.raises(lts.Refused, match="take it out first"):
        sk.do_add(dict(target=3, destination=2))
