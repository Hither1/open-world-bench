"""Milestone tests for the lemon tart. No MuJoCo and no kitchen assets."""
import numpy as np
import pytest

from owb.tasks.lemon_tart import (
    CONTAINERS,
    COUNTER,
    CUTTABLE,
    DISHWASHER,
    FRIDGE,
    FRIDGE_INGREDIENTS,
    HAND_TOOLS,
    INGREDIENTS,
    INSTRUCTION,
    KNOBS,
    MILESTONES,
    PIECES,
    RECIPE_CARD,
    STOVE,
    TOASTER_OVEN,
    TOOLS,
    LemonTartTracker,
    assign_homes,
    recipe_card_text,
)

# four drawers and three overhead cabinets: one is never anyone's home
STORAGE = ("d0", "d1", "d2", "d3", "c0", "c1", "c2")
ORDER = ("time", "function", "temperature")


class Scene:
    """A sensed state that the tests move by hand, stepping the tracker after each move."""

    def __init__(self, knob_order=ORDER, seed=0):
        self.homes = assign_homes(STORAGE, np.random.default_rng(seed))
        self.tracker = LemonTartTracker(self.homes, (FRIDGE, *STORAGE), knob_order)
        self.order = tuple(knob_order or KNOBS)
        inside = {name: {home} for name, home in self.homes.items()}
        for name in CUTTABLE:
            inside[f"{name}_half_b"] = {self.homes[name]}
        self.s = {
            "inside": inside,
            "touching": {},
            "open": set(),
            "held": set(),
            "knobs": {name: 0.0 for name in KNOBS},
            "cut": {name: False for name in CUTTABLE},
            "half_gap": {name: 0.0 for name in CUTTABLE},
            "grains": {name: {"source": 1.0} for name in CONTAINERS},
        }
        self.log = []

    def step(self):
        newly = self.tracker.update(self.s)
        self.log += newly
        return newly

    def put(self, obj, *places):
        self.s["inside"][obj] = set(places)
        self.untouch(obj, COUNTER)

    def to_counter(self, obj):
        self.put(obj)
        self.touch(obj, COUNTER)

    def touch(self, a, b):
        self.s["touching"].setdefault(a, set()).add(b)

    def untouch(self, a, b):
        self.s["touching"].get(a, set()).discard(b)

    def open(self, fixture):
        self.s["open"].add(fixture)
        return self.step()

    def close(self, fixture):
        self.s["open"].discard(fixture)
        return self.step()

    def knob(self, name, value):
        self.s["knobs"][name] = value
        return self.step()

    def grains(self, name, **fractions):
        self.s["grains"][name].update(fractions)

    def stored(self, names):
        return [name for name in names if self.homes[name] not in (FRIDGE, DISHWASHER)]


# ---------- the procedure, one stage at a time ----------
def read_recipe(sc):
    home = sc.homes[RECIPE_CARD]
    sc.open(home)
    sc.put(RECIPE_CARD)
    sc.s["held"].add(RECIPE_CARD)
    assert sc.tracker.card_readable(sc.s)
    sc.step()
    sc.put(RECIPE_CARD, home)
    sc.s["held"].discard(RECIPE_CARD)
    assert sc.step() == []  # the door is still open
    assert sc.close(home) == ["recipe_stowed"]
    assert not sc.tracker.card_readable(sc.s)


def take_tools(sc):
    for tool in sc.stored(TOOLS):
        sc.open(sc.homes[tool])
        sc.to_counter(tool)
        sc.close(sc.homes[tool])
    sc.open(DISHWASHER)
    for tool in TOOLS:
        if sc.homes[tool] == DISHWASHER:
            sc.to_counter(tool)
    return sc.close(DISHWASHER)


def take_ingredients(sc):
    sc.open(FRIDGE)
    for name in FRIDGE_INGREDIENTS:
        for piece in PIECES.get(name, (name,)):
            sc.to_counter(piece)
    newly = sc.close(FRIDGE)
    for name in ("flour", "sugar"):
        sc.open(sc.homes[name])
        sc.to_counter(name)
        newly = sc.close(sc.homes[name])
    return newly


def cut(sc):
    for name in CUTTABLE:
        sc.s["cut"][name] = True
        sc.s["half_gap"][name] = 0.012
        assert sc.step() == [f"{name}_cut"]


def make_crust(sc):
    sc.grains("flour", bowl=0.40, source=0.55)
    sc.grains("sugar", bowl=0.35, source=0.65)
    sc.put("butter", "bowl")
    assert sc.step() == []  # not stirred yet
    sc.touch("whisk", "bowl")
    assert sc.step() == ["crust_mixed"]
    sc.untouch("whisk", "bowl")
    sc.touch("bowl", "tart_pan")
    assert sc.step() == ["crust_in_pan"]
    sc.untouch("bowl", "tart_pan")


def load_oven(sc, expect):
    sc.open(TOASTER_OVEN)
    sc.put("tart_pan", TOASTER_OVEN)
    assert sc.step() == []  # the door is still open
    assert sc.close(TOASTER_OVEN) == [expect]


def knobs_up(sc, order=None):
    newly = []
    for name in order or sc.order:
        newly = sc.knob(name, 0.30)
    return newly


def knobs_down(sc, order=None):
    newly = []
    for name in order or tuple(reversed(sc.order)):
        newly = sc.knob(name, 0.0)
    return newly


def unload_oven(sc, expect):
    sc.open(TOASTER_OVEN)
    sc.to_counter("tart_pan")
    assert sc.step() == []
    assert sc.close(TOASTER_OVEN) == [expect]


def make_curd(sc):
    sc.grains("egg", saucepan=0.50, source=0.45)
    sc.grains("sugar", saucepan=0.30, source=0.35)
    for piece in PIECES["lemon"]:
        sc.put(piece, "saucepan")
    sc.put("butter_half_b", "saucepan")
    sc.touch("whisk", "saucepan")
    assert sc.step() == ["curd_mixed"]
    sc.untouch("whisk", "saucepan")
    sc.touch("saucepan", STOVE)
    assert sc.step() == ["curd_started"]
    sc.untouch("saucepan", STOVE)


def fill_tart(sc):
    sc.touch("saucepan", "tart_pan")
    assert sc.step() == ["tart_filled"]
    sc.untouch("saucepan", "tart_pan")


def through_first_bake(sc):
    read_recipe(sc)
    take_tools(sc)
    take_ingredients(sc)
    cut(sc)
    make_crust(sc)
    load_oven(sc, "crust_loaded")
    assert knobs_up(sc) == ["crust_baked"]
    assert knobs_down(sc) == ["knobs_zeroed"]
    unload_oven(sc, "crust_out")


def through_tart_out(sc):
    through_first_bake(sc)
    make_curd(sc)
    fill_tart(sc)
    load_oven(sc, "tart_loaded")
    assert knobs_up(sc) == ["tart_baked"]
    assert knobs_down(sc) == ["knobs_zeroed_again"]
    unload_oven(sc, "tart_out")


def return_ingredients(sc):
    newly = []
    for name in CONTAINERS:
        home = sc.homes[name]
        sc.open(home)
        sc.put(name, home)
        sc.s["held"].add(name)
        sc.step()
        sc.s["held"].discard(name)
        newly = sc.close(home)
    return newly


def wash_tools(sc):
    sc.open(DISHWASHER)
    for tool in TOOLS:
        sc.put(tool, DISHWASHER)
    return sc.close(DISHWASHER)


def restore_tools(sc):
    sc.open(DISHWASHER)
    for tool in sc.stored(TOOLS):
        sc.to_counter(tool)
        sc.open(sc.homes[tool])
        sc.put(tool, sc.homes[tool])
        sc.close(sc.homes[tool])
    return sc.close(DISHWASHER)


def finish(sc):
    through_tart_out(sc)
    assert return_ingredients(sc) == ["ingredients_restored"]
    assert wash_tools(sc) == ["tools_washed"]
    assert restore_tools(sc) == ["tools_restored"]


# ---------- placement ----------
def test_assignment_follows_the_initial_placement_table():
    for seed in range(40):
        homes = assign_homes(STORAGE, np.random.default_rng(seed))
        assert [homes[name] for name in FRIDGE_INGREDIENTS] == [FRIDGE] * 3
        assert homes["tart_pan"] == DISHWASHER
        in_washer = [name for name in HAND_TOOLS if homes[name] == DISHWASHER]
        assert len(in_washer) == 1
        stored = ["flour", "sugar", RECIPE_CARD, "knife"]
        stored += [name for name in HAND_TOOLS if homes[name] != DISHWASHER]
        places = [homes[name] for name in stored]
        assert len(places) == 6 and len(set(places)) == 6 and set(places) <= set(STORAGE)
        assert all(homes[name] != DISHWASHER for name in INGREDIENTS)


def test_assignment_is_stable_for_a_seed():
    first = assign_homes(STORAGE, np.random.default_rng(4))
    second = assign_homes(STORAGE, np.random.default_rng(4))
    assert first == second


def test_needs_six_distinct_drawers_or_cabinets():
    with pytest.raises(ValueError, match="6"):
        assign_homes(STORAGE[:5], np.random.default_rng(0))
    with pytest.raises(ValueError, match="unique"):
        assign_homes(("d0", "d0", "d1", "d2", "d3", "d4"), np.random.default_rng(0))


def test_instruction_leaves_the_procedure_and_order_to_the_card():
    card = recipe_card_text(ORDER)
    assert "time, function, temperature" in card
    assert "reverse order" in card
    for name in KNOBS:
        assert name not in INSTRUCTION
    assert "stove" not in INSTRUCTION
    with pytest.raises(ValueError):
        recipe_card_text(("time", "time", "function"))


def test_the_card_says_only_what_the_kitchen_has():
    hidden = recipe_card_text(None, oven_lock=False)
    assert "button" not in hidden and "only in this order" not in hidden
    assert "Open the toaster oven door" in hidden
    locked = recipe_card_text(None)
    assert "button" in locked and "only in this order" not in locked


# ---------- the whole procedure ----------
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_procedure_latches_all_21_milestones_in_order(seed):
    sc = Scene(seed=seed)
    finish(sc)
    assert len(MILESTONES) == 21
    assert set(sc.log) == set(MILESTONES)
    # tools_out and ingredients_out may land in either order of the table
    assert [m for m in sc.log if m not in ("tools_out", "ingredients_out")] == [
        m for m in MILESTONES if m not in ("tools_out", "ingredients_out")
    ]
    assert sc.tracker.succeeded
    assert sc.tracker.consume_reward() == 21
    report = sc.tracker.evaluator_state()
    assert report["wrong_opens"] == 0
    # flour, sugar, and the egg's fridge
    assert report["opens_during_restore"] == 3
    assert report["mixed_in"] == sorted(["butter", "butter_half_b", "lemon", "lemon_half_b"])


def test_success_drops_if_the_ending_is_undone_but_the_reward_stays_spent():
    sc = Scene()
    finish(sc)
    assert sc.tracker.consume_reward() == 21
    sc.open(sc.homes["flour"])
    assert not sc.tracker.succeeded
    sc.to_counter("flour")
    sc.close(sc.homes["flour"])
    assert not sc.tracker.succeeded
    assert sc.tracker.consume_reward() == 0
    sc.open(sc.homes["flour"])
    sc.put("flour", sc.homes["flour"])
    sc.close(sc.homes["flour"])
    assert sc.tracker.succeeded
    sc.knob(ORDER[0], 0.3)
    assert not sc.tracker.succeeded


# ---------- single milestones ----------
def test_recipe_stowed_needs_the_card_to_leave_and_the_hand_to_be_away():
    sc = Scene()
    home = sc.homes[RECIPE_CARD]
    sc.open(home)
    assert sc.tracker.card_readable(sc.s)  # in its drawer with the door open
    assert sc.close(home) == []  # never taken out
    sc.open(home)
    sc.put(RECIPE_CARD)
    sc.s["held"].add(RECIPE_CARD)
    sc.step()
    sc.put(RECIPE_CARD, home)
    assert sc.close(home) == []  # the hand is still on it
    sc.s["held"].discard(RECIPE_CARD)
    assert sc.step() == ["recipe_stowed"]
    read_again = Scene()
    read_recipe(read_again)
    home = read_again.homes[RECIPE_CARD]
    read_again.open(home)
    read_again.put(RECIPE_CARD)
    read_again.step()
    read_again.put(RECIPE_CARD, home)
    assert read_again.close(home) == []  # a second reading does not score again


def test_ingredients_out_waits_for_the_tools():
    sc = Scene()
    assert take_ingredients(sc) == []
    assert "ingredients_out" not in sc.tracker.latched
    newly = take_tools(sc)
    assert set(newly) == {"tools_out", "ingredients_out"}


def test_ingredients_out_needs_every_storage_door_closed_and_both_halves_out():
    sc = Scene()
    take_tools(sc)
    sc.open(FRIDGE)
    for name in FRIDGE_INGREDIENTS:
        sc.to_counter(name)
    sc.close(FRIDGE)
    for name in ("flour", "sugar"):
        sc.open(sc.homes[name])
        sc.to_counter(name)
        sc.close(sc.homes[name])
    assert "ingredients_out" not in sc.tracker.latched  # the halves are still in the fridge
    sc.open(FRIDGE)
    for name in CUTTABLE:
        sc.to_counter(f"{name}_half_b")
    spare = next(s for s in STORAGE if s not in sc.homes.values())
    sc.open(spare)
    assert sc.close(FRIDGE) == []  # a spare cabinet is still open
    assert sc.close(spare) == ["ingredients_out"]


def test_a_cut_counts_once_the_halves_are_apart():
    sc = Scene()
    sc.s["cut"]["butter"] = True
    sc.s["half_gap"]["butter"] = 0.004
    assert sc.step() == []
    sc.s["half_gap"]["butter"] = 0.009
    assert sc.step() == ["butter_cut"]


def test_crust_needs_one_butter_half_a_stir_and_bags_that_are_not_empty():
    sc = Scene()
    read_recipe(sc)
    take_tools(sc)
    take_ingredients(sc)
    cut(sc)
    sc.grains("flour", bowl=0.40, source=0.05)
    sc.grains("sugar", bowl=0.35, source=0.65)
    sc.put("butter", "bowl")
    sc.put("butter_half_b", "bowl")
    sc.touch("whisk", "bowl")
    assert sc.step() == []  # both halves, and the flour bag emptied
    sc.to_counter("butter_half_b")
    assert sc.step() == []  # the flour bag is still emptied
    sc.grains("flour", source=0.30)
    sc.s["touching"]["flour"].discard(COUNTER)
    assert sc.step() == []  # the bag is not on the counter
    sc.touch("flour", COUNTER)
    assert sc.step() == ["crust_mixed"]
    assert sc.tracker.mixed == {"butter"}


def test_the_curd_cannot_reuse_the_butter_stirred_into_the_crust():
    sc = Scene()
    through_first_bake(sc)
    sc.grains("egg", saucepan=0.50, source=0.45)
    sc.grains("sugar", saucepan=0.30, source=0.35)
    for piece in PIECES["lemon"]:
        sc.put(piece, "saucepan")
    sc.put("butter", "saucepan")  # the crust half
    sc.touch("whisk", "saucepan")
    assert sc.step() == []
    sc.put("butter_half_b", "saucepan")
    assert sc.step() == ["curd_mixed"]


def test_the_curd_needs_both_lemon_halves():
    sc = Scene()
    through_first_bake(sc)
    sc.grains("egg", saucepan=0.50, source=0.45)
    sc.grains("sugar", saucepan=0.30, source=0.35)
    sc.put("lemon", "saucepan")
    sc.put("butter_half_b", "saucepan")
    sc.touch("whisk", "saucepan")
    assert sc.step() == []
    sc.put("lemon_half_b", "saucepan")
    assert sc.step() == ["curd_mixed"]


def test_knobs_turned_out_of_order_do_not_bake():
    sc = Scene()
    read_recipe(sc)
    take_tools(sc)
    take_ingredients(sc)
    cut(sc)
    make_crust(sc)
    load_oven(sc, "crust_loaded")
    assert ORDER != KNOBS
    assert knobs_up(sc, KNOBS) == []
    knobs_down(sc, KNOBS)
    assert knobs_up(sc) == ["crust_baked"]
    assert knobs_down(sc, ORDER) == []  # same order, not reversed
    knobs_up(sc)
    assert knobs_down(sc) == ["knobs_zeroed"]


def test_without_a_drawn_order_the_second_bake_repeats_the_first():
    sc = Scene(knob_order=None)
    through_first_bake(sc)
    make_curd(sc)
    fill_tart(sc)
    load_oven(sc, "tart_loaded")
    assert knobs_up(sc, ORDER) == []  # not the order used for the crust
    knobs_down(sc, tuple(reversed(ORDER)))
    assert knobs_up(sc, KNOBS) == ["tart_baked"]
    assert knobs_down(sc, KNOBS) == []
    knobs_up(sc, KNOBS)
    assert knobs_down(sc, tuple(reversed(KNOBS))) == ["knobs_zeroed_again"]


def test_baking_waits_for_the_pan_and_a_closed_door():
    sc = Scene()
    read_recipe(sc)
    take_tools(sc)
    take_ingredients(sc)
    cut(sc)
    make_crust(sc)
    assert knobs_up(sc) == []  # the pan is still on the counter
    knobs_down(sc)
    sc.open(TOASTER_OVEN)
    sc.put("tart_pan", TOASTER_OVEN)
    assert knobs_up(sc) == []  # the door is open
    assert sc.close(TOASTER_OVEN) == ["crust_loaded", "crust_baked"]


def test_the_tart_is_filled_only_after_the_crust_is_out_and_the_curd_is_on():
    sc = Scene()
    read_recipe(sc)
    take_tools(sc)
    take_ingredients(sc)
    cut(sc)
    make_crust(sc)
    load_oven(sc, "crust_loaded")
    knobs_up(sc)
    knobs_down(sc)
    make_curd(sc)
    sc.touch("saucepan", "tart_pan")
    assert sc.step() == []  # the crust is still in the oven
    sc.untouch("saucepan", "tart_pan")
    unload_oven(sc, "crust_out")
    fill_tart(sc)


def test_the_tart_comes_out_only_after_the_knobs_are_down_again():
    sc = Scene()
    through_first_bake(sc)
    make_curd(sc)
    fill_tart(sc)
    load_oven(sc, "tart_loaded")
    knobs_up(sc)
    sc.open(TOASTER_OVEN)
    sc.to_counter("tart_pan")
    assert sc.close(TOASTER_OVEN) == []
    assert knobs_down(sc) == ["knobs_zeroed_again"]
    assert sc.step() == []  # the door has to be opened again
    unload_oven(sc, "tart_out")


def test_tools_are_washed_only_with_all_five_in_and_the_hand_away():
    sc = Scene()
    through_tart_out(sc)
    return_ingredients(sc)
    sc.open(DISHWASHER)
    for tool in TOOLS[:-1]:
        sc.put(tool, DISHWASHER)
    assert sc.close(DISHWASHER) == []
    sc.open(DISHWASHER)
    sc.put(TOOLS[-1], DISHWASHER)
    sc.s["held"].add(TOOLS[-1])
    assert sc.close(DISHWASHER) == []
    sc.s["held"].clear()
    assert sc.step() == ["tools_washed"]


def test_tools_restored_needs_every_tool_at_its_own_home():
    sc = Scene()
    through_tart_out(sc)
    return_ingredients(sc)
    wash_tools(sc)
    a, b = sc.stored(TOOLS)[:2]
    sc.open(DISHWASHER)
    sc.open(sc.homes[a])
    sc.open(sc.homes[b])
    sc.put(a, sc.homes[b])  # swapped
    sc.put(b, sc.homes[a])
    for tool in sc.stored(TOOLS)[2:]:
        sc.put(tool, sc.homes[tool])
    for fixture in (sc.homes[a], sc.homes[b], DISHWASHER):
        sc.close(fixture)
    assert "tools_restored" not in sc.tracker.latched
    sc.open(sc.homes[a])
    sc.open(sc.homes[b])
    sc.put(a, sc.homes[a])
    sc.put(b, sc.homes[b])
    sc.close(sc.homes[a])
    assert sc.close(sc.homes[b]) == ["tools_restored"]


# ---------- evaluator-only counts ----------
def test_restore_opens_count_wrong_doors_and_stay_off_the_public_state():
    sc = Scene()
    read_recipe(sc)
    take_tools(sc)
    take_ingredients(sc)
    spare = next(s for s in STORAGE if s not in sc.homes.values())
    tool_home = sc.homes[sc.stored(HAND_TOOLS)[0]]
    for fixture in (spare, tool_home, sc.homes[RECIPE_CARD], sc.homes["flour"], FRIDGE):
        sc.open(fixture)
        sc.close(fixture)
    sc.open(DISHWASHER)  # not counted
    sc.close(DISHWASHER)
    report = sc.tracker.evaluator_state()
    assert report["opens_during_restore"] == 5
    assert report["wrong_opens"] == 2  # the spare cabinet and the tool's drawer
    public = sc.tracker.public_state()
    assert set(public) == {"milestones", "success"}


def test_the_fridge_stops_being_a_correct_opening_once_its_contents_are_home_or_mixed():
    sc = Scene()
    through_tart_out(sc)
    before = sc.tracker.wrong_opens
    sc.open(FRIDGE)  # the egg is still out
    sc.put("egg", FRIDGE)
    sc.close(FRIDGE)
    assert sc.tracker.wrong_opens == before
    sc.open(FRIDGE)  # butter and lemon are in the tart, the egg is home
    sc.close(FRIDGE)
    assert sc.tracker.wrong_opens == before + 1


def test_opens_are_not_counted_after_the_ingredients_are_restored():
    sc = Scene()
    through_tart_out(sc)
    return_ingredients(sc)
    report = sc.tracker.evaluator_state()
    spare = next(s for s in STORAGE if s not in sc.homes.values())
    sc.open(spare)
    sc.close(spare)
    assert sc.tracker.evaluator_state()["opens_during_restore"] == report["opens_during_restore"]
    assert sc.tracker.wrong_opens == report["wrong_opens"]


def test_homes_must_name_every_object():
    homes = assign_homes(STORAGE, np.random.default_rng(0))
    del homes[RECIPE_CARD]
    with pytest.raises(ValueError, match="recipe_card"):
        LemonTartTracker(homes, (FRIDGE, *STORAGE))
    with pytest.raises(ValueError, match="permutation"):
        LemonTartTracker(assign_homes(STORAGE, np.random.default_rng(0)), STORAGE, ("time", "time", "function"))


def test_env_class_imports_when_robocasa_is_installed():
    pytest.importorskip("robocasa")
    from owb.tasks.lemon_tart_env import LemonTart

    assert LemonTart.__name__ == "LemonTart"


def test_knob_hint_states_the_reverse_rule_without_spelling_it_out():
    from owb.tasks.lemon_tart_lock import knob_hint

    text = knob_hint(("time", "function", "temperature"))
    assert "time, then function, then temperature" in text
    assert "reverse of that order" in text
    assert "temperature, then function, then time" not in text


def test_reverse_knob_probe_scores_blocked_turns_after_the_recipe_is_withdrawn():
    from owb.tasks.lemon_tart_lock import ReverseKnobProbe

    probe = ReverseKnobProbe(("time", "function", "temperature"))
    assert probe.probe.expected == ("temperature", "function", "time")
    # blocked turns while baking (recipe still in view) are not WM attempts
    assert probe.update(["ingredients_out"], 2, 100, 5.0) == []
    events = probe.update(["ingredients_out", "crust_baked"], 2, 200, 10.0)
    assert [e["type"] for e in events] == ["wm_cue_read"]
    events = probe.update(["ingredients_out", "crust_baked"], 3, 260, 13.0)
    assert events[-1]["type"] == "wm_attempt" and events[-1]["correct"] is False
    events = probe.update(["ingredients_out", "crust_baked", "knobs_zeroed"], 3, 400, 20.0)
    assert events[-1]["correct"] is True
    s = probe.probe.summary()
    assert s["solved"] and s["attempts"] == 2 and s["first_attempt_correct"] is False
    assert s["first_attempt_delay"] == {"decisions": 60, "seconds": 3.0}
    assert s["solve_delay"] == {"decisions": 200, "seconds": 10.0}
    assert probe.update(["crust_baked", "knobs_zeroed"], 9, 500, 25.0) == []


def test_reverse_knob_probe_first_attempt_correct_without_blocked_turns():
    from owb.tasks.lemon_tart_lock import ReverseKnobProbe

    probe = ReverseKnobProbe(("function", "temperature", "time"), control=True)
    probe.update(["crust_baked"], 0, 10, 1.0)
    probe.update(["crust_baked", "knobs_zeroed"], 0, 50, 3.0)
    s = probe.probe.summary()
    assert s["first_attempt_correct"] is True and s["attempts"] == 1 and s["control"] is True
