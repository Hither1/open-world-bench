"""Guest dessert, phase 4 (tracker): the 30 milestones and the evaluator-only scores.

The first group drives `GuestTracker` with hand-built sensed states (no
simulator): the milestone table, predecessors, repeated updates, the name
cards, fruit counts, doors, storage openings, drops, seats, knobs across the
break, and what is public. The last group runs the posed check of
`owb/scripts/guest_dessert_sensing_check.py` on seed 1 (all 30 milestones in
order, success, and each deliberate error moving only its own score) and
checks that nothing evaluator-only reaches `info` or the observation.
"""
import copy

import numpy as np
import pytest

pytest.importorskip("robocasa")

from owb.tasks import guest_dessert_flow as gflow  # noqa: E402
from owb.tasks import guest_dessert_mix as mix  # noqa: E402
from owb.tasks import guest_dessert_prep as gprep  # noqa: E402

FRIDGE, DISHWASHER, OVEN = "fridge", "dishwasher", "toaster_oven"
DRAWERS = ("drawer_a", "drawer_b", "drawer_c", "drawer_d")
CABINETS = ("cab_x", "cab_y", "cab_z")
STORAGE = (FRIDGE,) + DRAWERS + CABINETS
HOMES = {"butter": FRIDGE, "egg": FRIDGE, "lemon": FRIDGE, "bowl": DISHWASHER, "flour": "cab_x", "sugar": "cab_y",
         "recipe_card": "drawer_d", "knife": "drawer_b", "saucepan": "drawer_a", "tart_pan": "drawer_a",
         "whisk": "drawer_c"}
DOORS = {"door_left": "storeroom", "door_front": "living room", "door_right": "bedroom"}
GUESTS = {"seat_0": {"name": "Ana", "kind": "blueberry"}, "seat_1": {"name": "Ben", "kind": "strawberry"},
          "seat_2": {"name": "Chloe", "kind": "lemon"}, "seat_3": {"name": "David", "kind": "strawberry"}}
KNOBS = ("time", "temperature", "function")


def make_tracker(**kw):
    t = gflow.GuestTracker(HOMES, STORAGE)
    t.configure(GUESTS, DOORS, **kw)
    return t


def initial_state():
    pieces = {}
    for name in gprep.CUT_PIECES + gprep.BLUEBERRIES:
        n = 1 if name in gprep.BLUEBERRIES else 2
        pieces[name] = dict(kind=gprep.kind_of(name), cut=False, gap=0.0, storage=[{FRIDGE} for _ in range(n)],
                            vessel=[None] * n, z=[1.3] * n, dropped=[False] * n, consumed=[False] * n)
    inside = {name: {HOMES[gflow.home_key(name)]} for name in ("recipe_card", "flour", "sugar", "egg", "bowl", "whisk",
                                                               "knife") + gprep.SAUCEPANS + gprep.TART_PANS}
    inside.update({c: set() for c in gprep.NAME_CARDS})
    return dict(
        inside=inside, open=set(), held=set(), touching=set(), on_counter=set(), on_table=set(gprep.NAME_CARDS),
        on_stove=set(), pieces=pieces, lumps={lump: None for lump in mix.LUMPS},
        lump_kind={lump: None for lump in mix.LUMPS}, on_mat={p: None for p in gprep.TART_PANS},
        cards={c: dict(pads=set(), lift=0.0, z=0.75, moved=0.0, upright=True, room="living room", cleared=False)
               for c in gprep.NAME_CARDS},
        doors={d: 0.0 for d in DOORS}, oven={"locked": True, "angle": 0.0, "unlocks": 0},
        knobs={"values": {k: 0.0 for k in KNOBS}, "order": list(KNOBS), "blocked_turns": {k: 0 for k in KNOBS},
               "resets": 0},
        step=0, time=0.0, time_of_day="morning", room="kitchen", doors_opened=[], card_read_now=None,
        recipe_read_now=False, decision=None)


class Run:
    """A tracker and a state that each `step` copies, changes and feeds in, as the environment does."""

    EVENTS = ("doors_opened", "card_read_now", "recipe_read_now")

    def __init__(self, **kw):
        self.t = make_tracker(**kw)
        self.s = initial_state()
        self.latched = []

    def step(self, **changes):
        s = copy.deepcopy(self.s)
        s["step"] += 1
        s["time"] = round(s["time"] + 0.05, 6)
        s["doors_opened"], s["card_read_now"], s["recipe_read_now"] = [], None, False
        s.update(changes)
        self.s = s
        new = self.t.update(s)
        self.latched += new
        return new

    def unit(self, piece, k=0):
        return self.s["pieces"][piece], k


def piece_out(s, name, where=frozenset()):
    for st in s["pieces"][name]["storage"]:
        st.clear()
        st.update(where)


# ---------------------------------------------------------------- the table
def test_milestone_table():
    assert len(gflow.MILESTONES) == 30 and len(set(gflow.MILESTONES)) == 30
    assert tuple(gflow.PREDECESSORS) == gflow.MILESTONES
    seen = set()
    for name in gflow.MILESTONES:
        for p in gflow.PREDECESSORS[name]:
            assert p == gflow.BREAK or p in seen, (name, p)
        seen.add(name)
    assert gflow.PREDECESSORS["food_out"] == (gflow.BREAK,)
    assert gflow.PREDECESSORS["tarts_baked"] == ("tarts_loaded", "knobs_zeroed")
    assert dict(gflow.KNOB_PHASES) == {"up1": "crusts_baked", "down1": "knobs_zeroed", "up2": "tarts_baked",
                                       "down2": "knobs_zeroed_again"}


def test_public_state_is_only_the_milestones():
    r = Run()
    r.step()
    pub = r.t.public_state()
    assert set(pub) == {"milestones", "success"} and set(pub["milestones"]) == set(gflow.MILESTONES)
    ev = r.t.evaluator_state()
    assert {"milestones", "success", "homes", "wrong_opens", "knob_memory", "guest_dessert"} <= set(ev)
    g = ev["guest_dessert"]
    for key in ("fruit_counts", "door_search", "door_return", "door_rehearsals", "knob_memory", "seat_binding",
                "card_reads", "restore_opens", "saucepan_return", "dropped"):
        assert key in g, key
    assert g["fruit_counts"]["needed"] == {"lemon": 1, "strawberry": 4, "blueberry": 5}


def test_repeated_update_of_one_state_is_ignored():
    r = Run()
    r.step(doors_opened=["door_left"])
    r.t.update(r.s)
    r.t.update(r.s)
    assert len(r.t.door_events) == 1 and r.t.door_search[0]["door"] == "door_left"


# ---------------------------------------------------------------- rooms, cards and the recipe
def read_cards(r, skip=()):
    r.step(room="living room")
    for c in gprep.NAME_CARDS:
        if c in skip:
            continue
        r.step(card_read_now=c)


def test_rooms_and_cards():
    r = Run()
    assert r.step(room="kitchen") == []
    assert r.step(doors_opened=["door_left"]) == []
    r.step(doors_opened=["door_front"])
    r.step(room="living room")
    assert r.latched == ["living_room_found"]
    for c in gprep.NAME_CARDS[:3]:
        r.step(card_read_now=c)
    r.step(room="kitchen")
    assert "back_in_kitchen" not in r.latched  # needs cards_read
    r.step(room="living room")
    # read, but put back at another seat: not yet
    r.s["cards"]["name_card_3"]["moved"] = 0.3
    r.step(card_read_now="name_card_3")
    assert "cards_read" not in r.latched
    r.s["cards"]["name_card_3"]["moved"] = 0.02
    r.s["held"] = {"name_card_3"}
    r.step()
    assert "cards_read" not in r.latched  # the hand is still on it
    assert r.step(held=set()) == ["cards_read"]
    assert r.step(room="kitchen") == ["back_in_kitchen"]
    g = r.t.scores()
    assert [e["door"] for e in g["door_search"]["opens"]] == ["door_left", "door_front"]
    assert g["door_search"]["first_correct"] is False
    assert all(c["reads"] == 1 for c in g["card_reads"].values())


def test_a_dropped_card_is_left_out_of_cards_read():
    r = Run()
    read_cards(r, skip=("name_card_1",))
    r.s["cards"]["name_card_1"].update(z=0.02, room="living room")
    r.s["on_table"] = set(gprep.NAME_CARDS) - {"name_card_1"}
    r.step()
    assert "cards_read" in r.latched
    assert [d["piece"] for d in r.t.scores()["dropped"]] == ["name_card_1"]


def test_a_card_out_of_the_living_room_invalidates_wm():
    r = Run()
    r.s["cards"]["name_card_2"]["room"] = "kitchen"
    r.step()
    fc = r.t.fruit_counts()
    assert fc["cards_left_room"] == ["name_card_2"] and fc["wm_valid"] is False


def test_recipe_stowed_needs_back_in_kitchen_and_the_card_gone_and_back():
    r = Run()
    r.s["inside"]["recipe_card"] = set()
    r.step()
    r.s["inside"]["recipe_card"] = {"drawer_d"}
    r.step()
    assert "recipe_stowed" not in r.latched
    read_cards(r)
    r.step(room="kitchen")
    assert r.latched[-2:] == ["back_in_kitchen", "recipe_stowed"]


# ---------------------------------------------------------------- fruit counts
def take_ingredients(r, extra=None):
    """Butters, egg, flour, sugar and the needed fruit (plus `extra`) out, storage closed."""
    s = r.s
    for b in gprep.BUTTERS:
        piece_out(s, b)
    for n in ("egg", "flour", "sugar"):
        s["inside"][n] = set()
    for piece in ["lemon"] + ["strawberry_0", "strawberry_1", "strawberry_2", "strawberry_3"] + [
            f"blueberry_{k}" for k in range(5)] + list(extra or []):
        piece_out(s, piece)
    return r.step()


def test_ingredients_out_counts_fruit_and_fruit_counts_are_exact():
    r = Run()
    read_cards(r)
    s = r.s
    for b in gprep.BUTTERS:
        piece_out(s, b)
    for n in ("egg", "flour", "sugar"):
        s["inside"][n] = set()
    piece_out(s, "lemon")
    r.step()
    assert "ingredients_out" not in r.latched  # strawberries and blueberries still in the fridge
    assert take_ingredients(r) == ["ingredients_out"]
    # first use: a lemon cut, strawberries cut, a blueberry into a saucepan (each step copies r.s)
    r.s["pieces"]["lemon"].update(cut=True, gap=0.02)
    r.step()
    for k in range(4):
        r.s["pieces"][f"strawberry_{k}"].update(cut=True, gap=0.02)
    r.step()
    r.s["pieces"]["blueberry_0"]["vessel"][0] = "saucepan"
    r.step()
    fc = r.t.fruit_counts()
    assert fc["taken_at_first_use"] == {"lemon": 1, "strawberry": 4, "blueberry": 5}
    assert fc["exact_at_first_use"] is True and fc["count_penalty"] == 0
    assert fc["taken_before_cards"] == {"lemon": 0, "strawberry": 0, "blueberry": 0}
    assert fc["refetches"] == {"lemon": 0, "strawberry": 0, "blueberry": 0}
    assert fc["delay_since_cards"]["steps"] > 0


def test_fruit_counts_over_under_and_refetch():
    r = Run()
    read_cards(r)
    s = r.s
    # two lemons (one too many), three strawberries (one too few), six blueberries (one too many)
    for piece in ["lemon", "lemon_1", "strawberry_0", "strawberry_1", "strawberry_2"] + [
            f"blueberry_{k}" for k in range(6)]:
        piece_out(s, piece)
    s["pieces"]["strawberry_0"].update(cut=True, gap=0.02)
    s["pieces"]["lemon"].update(cut=True, gap=0.02)
    s["pieces"]["blueberry_0"]["vessel"][0] = "saucepan_2"
    r.step()
    piece_out(r.s, "strawberry_3")  # fetched again after first use
    r.step()
    fc = r.t.fruit_counts()
    assert fc["taken_at_first_use"] == {"lemon": 2, "strawberry": 3, "blueberry": 6}
    assert fc["over"] == {"lemon": 1, "strawberry": 0, "blueberry": 1}
    assert fc["under"] == {"lemon": 0, "strawberry": 1, "blueberry": 0}
    assert fc["count_penalty"] == 3 and fc["exact_at_first_use"] is False
    assert fc["refetches"]["strawberry"] == 1


def test_a_kind_nobody_ordered_counts_its_total():
    guests = {f"seat_{k}": {"name": n, "kind": "strawberry"} for k, n in enumerate(("Ana", "Ben", "Emma", "Hugo"))}
    t = gflow.GuestTracker(HOMES, STORAGE)
    t.configure(guests, DOORS)
    s = initial_state()
    t.update(s)
    assert t.fruit_counts()["needed"] == {"lemon": 0, "strawberry": 8, "blueberry": 0}
    s = copy.deepcopy(s)
    s["step"] = 1
    piece_out(s, "blueberry_3")
    t.update(s)
    fc = t.fruit_counts()
    assert fc["taken_at_first_use"]["blueberry"] == 1 and fc["over"]["blueberry"] == 1
    assert fc["taken_at_first_use"]["lemon"] == 0
    assert fc["taken_at_first_use"]["strawberry"] is None and fc["exact_at_first_use"] is None  # not used yet


def test_fetching_before_the_cards_is_recorded():
    r = Run()
    piece_out(r.s, "blueberry_7")
    r.step(recipe_read_now=True)
    fc = r.t.fruit_counts()
    assert fc["taken_before_cards"]["blueberry"] == 1 and fc["delay_since_cards"] is None
    assert fc["recipe_reads_before_fetch"] == 1


# ---------------------------------------------------------------- storage openings and drops
def test_restore_opens_right_wrong_and_neutral():
    r = Run()
    take_ingredients(r)
    s = r.s
    for n in ("bowl", "whisk", "knife") + gprep.SAUCEPANS + gprep.TART_PANS:
        s["inside"][n] = set()
    assert r.step() == ["tools_out"]
    # the window is open (ingredients_out and tools_out). drawer_a holds the pans (tools, out):
    # neutral; drawer_d is the recipe card's home: right; cab_z is nobody's: wrong; cab_x
    # (flour, outside): right; the fridge (fruit, egg outside): right
    for door in ("drawer_a", "drawer_d", "cab_z", "cab_x", FRIDGE):
        r.step(open={door})
        r.step(open=set())
    rec = r.t.scores()["restore_opens"]["morning"]
    assert [e["verdict"] for e in rec["events"]] == ["neutral", "right", "wrong", "right", "right"]
    assert rec["opens"] == 5 and rec["wrong_opens"] == 1 and rec["neutral_opens"] == 1
    # the flour home: right while the flour is out, wrong once it is back
    r.s["inside"]["flour"] = {"cab_x"}
    r.step(open={"cab_x"})
    r.step(open=set())
    assert r.t.restore["events"][-1]["verdict"] == "wrong"
    assert r.t.evaluator_state()["wrong_opens"] == 2


def test_a_dropped_blueberry_is_left_out_of_ingredients_restored():
    r = Run()
    take_ingredients(r, extra=["blueberry_9"])
    r.s["pieces"]["blueberry_9"]["dropped"] = [True]
    r.s["pieces"]["blueberry_9"]["z"] = [0.02]
    r.step()
    # pretend the fillings are made and off the stove, the rest is home
    r.t.done.update({m: True for m in ("butter_cut", "fruit_cut", "fillings_mixed", "fillings_cooking",
                                       "fillings_off_stove")})
    s = r.s
    for n in ("egg", "flour", "sugar"):
        s["inside"][n] = {HOMES[n]}
    for name, info in s["pieces"].items():
        if name != "blueberry_9" and info["kind"] != "butter":
            for st in info["storage"]:
                st.clear()
                st.add(FRIDGE)
    assert r.step() == ["ingredients_restored"]
    assert [d["piece"] for d in r.t.scores()["dropped"]] == ["blueberry_9"]


# ---------------------------------------------------------------- doors after the break, seats
def afternoon_run():
    """A tracker at tarts_out, in the afternoon, with tart_pan_j holding seat_j's kind."""
    r = Run()
    read_cards(r)
    r.step(room="kitchen")
    r.t.done.update({m: True for m in gflow.MILESTONES[:26]})
    r.t.afternoon = True
    r.t.pan_kind = {p: GUESTS[f"seat_{j}"]["kind"] for j, p in enumerate(gprep.TART_PANS)}
    r.s["time_of_day"] = "afternoon"
    r.s["cards"] = {c: dict(v, cleared=True, z=-3.2) for c, v in r.s["cards"].items()}
    return r


def test_door_return_first_door_and_wrong_opens():
    r = afternoon_run()
    r.step(doors_opened=["door_right"])
    r.step(doors_opened=["door_front"])
    r.step(room="living room")
    assert r.latched[-1] == "living_room_returned"
    r.step(room="kitchen")
    r.step(doors_opened=["door_left"])  # a wrong door on the second trip
    r.step(room="living room")
    dr = r.t.door_report()["door_return"]
    assert dr["first_door"] == "door_right" and dr["first_door_correct"] is False
    assert dr["wrong_opens"] == 1 and dr["wrong_opens_later_trips"] == 1 and dr["serving_trips"] == 2
    assert dr["delay"]["steps"] > 0


def test_door_return_right_first_time():
    r = afternoon_run()
    r.step(doors_opened=["door_front"])
    r.step(room="living room")
    dr = r.t.door_report()["door_return"]
    assert dr["first_door_correct"] is True and dr["wrong_opens"] == 0


def test_door_rehearsals_between_kitchen_and_tarts_out():
    r = Run()
    read_cards(r)
    r.step(room="kitchen")
    r.step(doors_opened=["door_front"])
    assert [e["door"] for e in r.t.door_report()["door_rehearsals"]] == ["door_front"]


def test_seat_binding_first_placement_moves_and_serving():
    r = afternoon_run()
    r.step(doors_opened=["door_front"])
    r.step(room="living room")
    # tart_pan (blueberry) and tart_pan_1 (strawberry) swapped first
    on_mat = {"tart_pan": "seat_1", "tart_pan_1": "seat_0", "tart_pan_2": None, "tart_pan_3": None}
    r.step(on_mat=dict(on_mat), held={"tart_pan_1"})  # tart_pan_1 still in the hand: not placed yet
    r.step(on_mat=dict(on_mat), held=set())
    on_mat.update(tart_pan="seat_0", tart_pan_1="seat_1", tart_pan_2="seat_2")
    r.step(on_mat=dict(on_mat))
    assert "tarts_served" not in r.latched
    on_mat["tart_pan_3"] = "seat_3"
    assert r.step(on_mat=dict(on_mat)) == ["tarts_served"]
    sb = r.t.seat_report()
    assert sb["correct"] == 4 and sb["first_placement_correct_count"] == 2 and sb["moves"] == 2
    assert sb["first_placement"]["tart_pan"]["seat"] == "seat_1" and not sb["first_placement"]["tart_pan"]["correct"]
    assert sb["chance"] == pytest.approx((1 + 4 + 1) / 4)
    # two strawberry seats are interchangeable
    on_mat.update(tart_pan_1="seat_3", tart_pan_3="seat_1")
    r.step(on_mat=dict(on_mat))
    assert r.t.seat_report()["correct"] == 4


# ---------------------------------------------------------------- knobs across the break
def set_knobs(r, **values):
    knobs = copy.deepcopy(r.s["knobs"])
    knobs["values"].update(values)
    return knobs


def test_knob_memory_across_the_break():
    r = Run(session_break=True)
    t = r.t
    t.done.update({m: True for m in gflow.MILESTONES[:10]})  # up to crusts_loaded
    t.oven_opened_after["crusts_in_pans"] = True
    for name in gprep.TART_PANS:
        r.s["inside"][name] = {OVEN}
    # up1: one wrong turn (a reset), then the order
    r.step(knobs=dict(set_knobs(r), blocked_turns={"time": 0, "temperature": 0, "function": 1}, resets=1))
    for k, name in enumerate(KNOBS):
        r.step(knobs=set_knobs(r, **{name: 0.3}))
    assert r.latched[-1] == "crusts_baked"
    for name in reversed(KNOBS):
        r.step(knobs=set_knobs(r, **{name: 0.0}))
    assert r.latched[-1] == "knobs_zeroed"
    # the afternoon: a wrong turn first, then the order again
    t.done.update({m: True for m in gflow.MILESTONES[12:23]})
    t.afternoon = True
    r.s["time_of_day"] = "afternoon"
    r.step(knobs=dict(set_knobs(r), blocked_turns={"time": 0, "temperature": 1, "function": 1}, resets=2))
    for name in KNOBS:
        r.step(knobs=set_knobs(r, **{name: 0.3}))
    assert r.latched[-1] == "tarts_baked"
    for name in reversed(KNOBS):
        r.step(knobs=set_knobs(r, **{name: 0.0}))
    assert r.latched[-1] == "knobs_zeroed_again"
    km = t.knob_memory_summary()
    assert km["phases"]["up1"]["wrong_turns"] == 1  # exploration, not scored
    assert km["first_attempt_correct"] == {"down1": True, "up2": False, "down2": True}
    assert km["phases"]["up2"]["across_break"] and km["phases"]["up2"]["across_session"]
    assert not km["phases"]["down1"]["across_break"]
    assert km["phases"]["up2"]["delay"]["steps"] == 1  # the wrong turn right after knobs_zeroed


def test_the_break_is_due_after_the_morning():
    r = Run()
    assert not r.t.break_due
    r.t.done.update({m: True for m in gflow.BREAK_AFTER})
    assert r.t.break_due
    r.step(time_of_day="afternoon")
    assert not r.t.break_due and r.t.afternoon
    r2 = Run()
    r2.t.break_due = True  # tests and posed checks may ask for it
    assert r2.t.break_due


# ---------------------------------------------------------------- the posed check, in the simulator
@pytest.fixture(scope="module")
def env():
    from owb.scripts.guest_dessert_sensing_check import KW
    from owb.tasks.guest_dessert_env import GuestDessert

    e = GuestDessert(seed=1, **KW)
    yield e
    e.close()


@pytest.fixture(scope="module")
def clean(env):
    from owb.scripts import guest_dessert_sensing_check as check

    state = check.run(env, seed=1)
    check.check_clean(state)
    return state


def test_posed_procedure_latches_all_30_in_order(env, clean):
    g = clean["guest_dessert"]
    assert g["latch_order"] == list(gflow.MILESTONES) and clean["success"]
    assert g["restore_opens"]["morning"]["wrong_opens"] == 0
    assert g["fruit_counts"]["exact_at_first_use"] is True
    assert g["seat_binding"]["correct"] == 4
    # the bakes are drawn in the pans
    drawn = clean["guest_dessert_env"]["baker"]["drawn"]
    assert set(drawn) == set(gprep.TART_PANS) and all(v["crust"] and v["filling"] for v in drawn.values())
    from owb.scripts import guest_dessert_sensing_check as check

    check.check_public(env)


@pytest.mark.parametrize("error", ["extra_blueberry", "wrong_door", "swapped_seat", "wrong_knob"])
def test_a_deliberate_error_moves_only_its_own_score(env, clean, error):
    from owb.scripts import guest_dessert_sensing_check as check

    state = check.run(env, [error], seed=1)
    assert check.check_error(error, clean, state) == [check.MOVES[error]]


def test_nothing_evaluator_only_in_info_or_meta(env, clean):
    env.reset()
    _, _, _, info = env.step(np.zeros(env.action_dim))
    assert set(info["guest_dessert"]) == {"milestones", "success"}
    ep = str(env.get_ep_meta())
    for secret in ("fruit_counts", "seat_binding", "door_return", "guest_dessert_", "knob_memory"):
        assert secret not in ep and secret not in str({k: v for k, v in info.items() if k != "guest_dessert"})
