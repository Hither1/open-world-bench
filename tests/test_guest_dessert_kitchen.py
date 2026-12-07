"""Guest dessert, phase 5: the kitchen controllers (GuestChef) and skills (GuestSkills).

Fast checks on one reset environment: the name aliasing that runs the lemon tart's
controllers on indexed objects, the slot geometry, the skills' targets and refusals,
and that feedback stays neutral. The motions themselves are checked in the real
simulator by `python -m owb.scripts.guest_dessert_full --check ...` (spec, Phase 5).
"""
from __future__ import annotations

import re

import numpy as np
import pytest

pytest.importorskip("robocasa")

from owb.bench.baselines import guest_dessert_skills as gskills  # noqa: E402
from owb.scripts import guest_dessert_full as gfull  # noqa: E402
from owb.tasks import guest_dessert_prep as gprep  # noqa: E402


@pytest.fixture(scope="module")
def env():
    e = gfull.make_env(seed=1)
    yield e
    e.close()


@pytest.fixture(scope="module")
def skills(env):
    return gskills.GuestSkills(env)


def test_alias_swaps_names_both_ways(skills, env):
    chef, view = skills.chef, skills.env
    real = env.objects["saucepan_2"]
    with chef.alias(saucepan="saucepan_2"):
        assert view.objects["saucepan"] is real
        assert view.objects["saucepan_2"] is env.objects["saucepan"]
        assert view.obj_body_id["saucepan"] == env.obj_body_id["saucepan_2"]
        st = view._sense_flow()
        assert set(st["inside"]["saucepan"]) == set(env._sense_flow()["inside"]["saucepan_2"])
        assert np.allclose(view._vessel_frame("saucepan")[0], env._vessel_frame("saucepan_2")[0])
    assert view.objects["saucepan"] is env.objects["saucepan"]


def test_raw_pieces_have_stand_ins(skills, env):
    view = skills.env
    for name in ("strawberry_4", "blueberry_7", "lemon_1", "butter_2"):
        assert name in view.objects
        assert view.obj_body_id[name] == env.sim.model.body_name2id(name)
        size = np.asarray(view.objects[name].size)
        assert size.shape == (3,) and (size > 0.005).all()
    # the lemon tart's lump names stand for guest lumps in body lookups
    assert view.sim.model.body_name2id("dough") == env.sim.model.body_name2id("dough_0")


def test_lemon_tart_sizes_are_patched_and_restored(skills):
    from owb.scripts import lemon_tart_full as ltf
    real = ltf.prep
    with skills.chef.sizes_of(butter="butter_1"):
        assert tuple(ltf.prep.BUTTER) == tuple(gprep.BUTTER)
        assert np.allclose(ltf.prep.HALF_CENTRE["butter"], gprep.CUT_SPEC["butter"]["centre"])
    assert ltf.prep is real


def test_share_kept_is_a_share(skills):
    for name in ("flour", "sugar", "egg"):
        assert skills.chef.share_kept(name) == pytest.approx(1.0, abs=0.05)


def test_oven_slots_two_by_two(skills):
    chef = skills.chef
    s = [chef.oven_slot(k) for k in range(4)]
    mid = chef.rack_middle_x()
    assert s[0][1] == pytest.approx(s[1][1]) and s[2][1] == pytest.approx(s[3][1])
    assert s[0][1] - s[2][1] == pytest.approx(chef.OVEN_ROWS)  # slots 0, 1 are the back row
    assert s[1][0] - s[0][0] == pytest.approx(chef.OVEN_COLS)
    assert 0.5 * (s[0][0] + s[1][0]) == pytest.approx(mid)
    # the pans do not overlap
    assert chef.OVEN_COLS > 2 * gprep.TART_PAN_RADIUS and chef.OVEN_ROWS > 2 * gprep.TART_PAN_RADIUS


def test_stove_and_fridge_slots(skills):
    chef = skills.chef
    xs = [chef.stove_slot(k)[0] for k in range(4)]
    assert xs == sorted(xs) and min(np.diff(xs)) > 0.15
    # phase 6 layout: tart pans in the lower shelf's front row, saucepans in the upper shelf's
    b, up = chef.shelf_box(), chef.shelf_box(chef.FRIDGE_POT_SHELF)
    assert up["floor"] > b["floor"] + 0.2
    pots = [chef.fridge_slot("saucepan_1", k) for k in range(4)]
    pans = [chef.fridge_slot("tart_pan_1", k) for k in range(4)]
    for (x, y), box in [(p, up) for p in pots] + [(p, b) for p in pans]:
        assert box["x0"] < x < box["x1"] and box["front"] < y < box["back"]
    assert min(np.diff([p[0] for p in pots])) > 2 * 0.0486  # cups do not touch
    assert min(np.diff([p[0] for p in pans])) > 2 * gprep.TART_PAN_RADIUS
    assert all(y - b["front"] < 0.12 for _, y in pans)  # the front row: the hand stays outside


def test_punnets_list_pieces_easiest_first(skills):
    chef = skills.chef
    chef.view._env.fridge.open_door(chef.view._env)  # (the drawer itself stays shut: pieces are in it)
    s = chef.punnet_pieces("strawberry")
    b = chef.punnet_pieces("blueberry")
    assert len(s) == gprep.STOCK["strawberry"] and len(b) == gprep.STOCK["blueberry"]
    ys = [chef.d.obj_pos(n)[1] for n in s]
    assert ys[0] <= min(ys) + 0.03  # the front row first
    chef.view._env.fridge.close_door(chef.view._env)


def test_target_ids_are_stable_and_labels_neutral(skills, env):
    t = skills.targets
    again = gskills.GuestTargets(skills.env, skills.chef)
    assert t.by_id == again.by_id
    labels = {t.kind(k) for k in t.by_id.values()}
    for label in labels:
        assert not re.search(r"\d", label), label  # no indices
        assert not any(g.lower() in label.lower() for g in gprep.GUEST_NAMES), label
        assert "door" not in label or label == "oven door", label
    assert {"saucepan", "tart pan", "strawberry", "blueberry", "strawberry punnet", "blueberry punnet",
            "fridge drawer", "butter half", "lemon half", "strawberry half"} <= labels


def test_refusals(skills, monkeypatch):
    monkeypatch.setattr(skills.targets, "visible", lambda key: True)
    ids = skills.targets.ids
    out = skills.run({"skill": "cut", "target": ids[("item", "blueberry_3")]})
    assert out == ["cut: that does not need cutting"]
    out = skills.run({"skill": "cut", "target": ids[("item", "strawberry_3")]})
    assert out == ["cut: the knife and the item have to be out on the counter"]
    out = skills.run({"skill": "tip", "target": ids[("item", "saucepan_2")], "destination": ids[("item", "bowl")]})
    assert out == ["tip: that does not tip there"]
    out = skills.run({"skill": "pour", "target": ids[("item", "flour")], "destination": ids[("item", "tart_pan_1")]})
    assert out == ["pour: nothing pours that way"]
    out = skills.run({"skill": "put", "target": ids[("item", "knife")], "destination": ids[("fixture", "stove")]})
    assert out == ["put: it does not go on the stove"]
    out = skills.run({"skill": "take", "target": ids[("fixture", "strawberry_punnet")]})
    assert out == ["take: it is shut away"]
    out = skills.run({"skill": "close", "target": ids[("fixture", "fridge_drawer")]})
    assert out == ["close: it is already closed"]


def test_feedback_stays_neutral(skills, monkeypatch):
    """A failure is reported as a category, never with the controller's message (which names
    instances and poses)."""
    from owb.scripts.lemon_tart_reference import Failed

    def boom(*a, **k):
        raise Failed("the saucepan_2 did not end up at [3.04 -0.56] (slot 1)")

    monkeypatch.setattr(skills, "do_wait", boom)
    out = skills.run({"skill": "wait"})
    assert out == ["wait: the attempt did not work"]
    assert "saucepan_2" in skills.last_error  # the run log keeps it


def test_a_navigation_mixin_composes(env):
    seen = {}

    class NavChefMixin:
        nav = True

    class GuestNavSkills:
        def __init__(self, env, **kw):
            seen["kw"] = kw
            super().__init__(env, **kw)

        def make_chef(self, driver, chef_class=None):
            from owb.scripts.guest_dessert_full import GuestChef
            cls = type("NavChef", (NavChefMixin, GuestChef), {})
            return super().make_chef(driver, chef_class=cls)

        def do_goto_room(self, action):
            return ["goto_room: done"]

    class GuestSkillsFull(GuestNavSkills, gskills.GuestSkills):
        pass

    s = GuestSkillsFull(env, verbose=False)
    assert getattr(s.chef, "nav", False) and isinstance(s.chef, gfull.GuestChef)
    assert isinstance(s.targets, gskills.GuestTargets)
    assert s.run({"skill": "goto_room"}) == ["goto_room: done"]
    assert seen["kw"] == {"verbose": False}
