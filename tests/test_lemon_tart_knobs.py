"""Lemon-tart knob order: the order is never given, a wrong turn resets all three
knobs, the flow tracker restarts the step, and knob_memory scores each step."""
from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from owb.tasks import lemon_tart_flow as flow
from owb.tasks import lemon_tart_lock as lock
from owb.tasks.lemon_tart import DISHWASHER, FRIDGE, KNOB_OFF, KNOB_ON, TOASTER_OVEN

NAMES = tuple(lock.KNOB_JOINTS)
JOINERS = (", ", ", then ", " then ", " -> ", " and ", " ")


def _leaks(text, order):
    return [j.join(order) for j in JOINERS if j.join(order) in text]


# ---------- the text never gives the order ----------

def test_card_never_gives_the_order():
    for mode in lock.MODES:
        text = flow.recipe_text(mode)
        for name in ("function", "temperature"):
            assert name not in text
        for order in permutations(NAMES):
            assert not _leaks(text, order)
    card = flow.recipe_text()
    assert "find out by trying" in card and "all three knobs go back to off" in card
    assert "reverse of the order" in card and "same order as before" in card
    assert "order" not in flow.recipe_text("hidden")


def test_old_task_hint_never_gives_the_order():
    assert "function" not in lock.KNOB_HINT and "temperature" not in lock.KNOB_HINT
    assert "find out" in lock.KNOB_HINT and "back to off" in lock.KNOB_HINT


def _fake_env(order, flow_on, control=False, mode="recipe"):
    return SimpleNamespace(
        flow=flow_on, oven_lock=None, knob_control=control, tracker=SimpleNamespace(recipe_visible=True),
        knob_order=SimpleNamespace(order=tuple(order), mode=mode),
    )


@pytest.mark.parametrize("flow_on", [True, False])
def test_instruction_never_gives_the_order_unless_control(flow_on):
    pytest.importorskip("robocasa")
    from owb.tasks.lemon_tart_env import LemonTart

    for order in permutations(NAMES):
        text = LemonTart.instruction(_fake_env(order, flow_on))
        for other in permutations(NAMES):
            assert not _leaks(text, other), (order, text)
        control = LemonTart.instruction(_fake_env(order, flow_on, control=True))
        assert f"{order[0]}, then {order[1]}, then {order[2]}" in control


# ---------- KnobOrder on a fake simulator ----------

class _Model:
    def __init__(self):
        self._model = SimpleNamespace(jnt_range=np.array([[0.0, 2.0]] * 3))
        self.joints = list(lock.KNOB_JOINTS.values())

    def joint_name2id(self, joint):
        return self.joints.index(joint)

    get_joint_qpos_addr = get_joint_qvel_addr = joint_name2id


def _knobs(order=("function", "time", "temperature")):
    sim = SimpleNamespace(model=_Model(), data=SimpleNamespace(qpos=np.zeros(3), qvel=np.zeros(3), time=0.0),
                          forward=lambda: None)
    env = SimpleNamespace(seed=1, sim=sim, toaster_oven=SimpleNamespace(_last_time_update=None))
    knobs = lock.KnobOrder(env, "recipe")
    knobs.reset()
    knobs.order = tuple(order)
    knobs.touching = set()  # knobs between the two fingers
    knobs.brushing = set()  # knobs a finger touches without a pinch
    knobs._gripped = lambda name: name in knobs.touching
    knobs._touched = lambda: bool(knobs.touching or knobs.brushing)
    knobs.update()
    return knobs


def _set(knobs, name, value):
    _, adr = knobs._ids(name)
    knobs.env.sim.data.qpos[adr] = 2.0 * value


def _push(knobs, name, up, steps=1):
    """The robot leans on `name` against its stop for `steps` control steps."""
    _, adr = knobs._ids(name)
    knobs.touching = {name}
    qpos = knobs.env.sim.data.qpos
    for _ in range(steps):
        stop = (knobs.caps if up else knobs.floors).get(name, qpos[adr])
        qpos[adr] = stop + (0.015 if up else -0.015)
        knobs.update()
    knobs.touching = set()


def _quiet(knobs, steps):
    for _ in range(steps):
        knobs.update()


def test_wrong_up_turn_resets_all_knobs_off_once_per_push():
    knobs = _knobs()
    _set(knobs, "function", 0.6)
    knobs.update()
    _push(knobs, "temperature", up=True)  # time is still off
    st = knobs.state()
    assert st["resets"] == 1 and st["last_reset"] == "off" and st["blocked_turns"]["temperature"] == 1
    assert all(v == 0.0 for v in st["values"].values())
    # the stops fit the new state: time may go up again only after function
    assert knobs.free("function") and not knobs.free("time")
    assert knobs.env.sim.model._model.jnt_range[0][1] == 2.0  # function
    # leaning on it longer is the same push; a new one needs a second of quiet
    _push(knobs, "temperature", up=True, steps=30)
    assert knobs.resets == 1
    _quiet(knobs, lock.QUIET_STEPS + 2)
    _push(knobs, "temperature", up=True)
    assert knobs.resets == 2 and sum(knobs.blocked_turns.values()) == 2


def test_fingers_catching_the_knob_again_after_a_reset_are_the_same_push():
    """The reset moves the knob under the fingers: they slip off the fin for a
    while, still on the knob, then catch it again against the new stop. Only
    letting go of every knob ends the push."""
    knobs = _knobs()
    _set(knobs, "function", 0.6)
    knobs.update()
    _push(knobs, "temperature", up=True)
    assert knobs.resets == 1
    knobs.brushing = {"temperature"}
    _quiet(knobs, 3 * lock.QUIET_STEPS)  # slipped, not let go
    _push(knobs, "temperature", up=True, steps=5)
    knobs.brushing = {"temperature"}
    _quiet(knobs, 3 * lock.QUIET_STEPS)
    assert knobs.resets == 1 and knobs.blocked_turns["temperature"] == 1
    knobs.brushing = set()
    _quiet(knobs, lock.QUIET_STEPS + 2)  # let go
    _push(knobs, "temperature", up=True)
    assert knobs.resets == 2 and knobs.blocked_turns["temperature"] == 2


def test_wrong_down_turn_resets_all_knobs_on():
    knobs = _knobs()
    for name in knobs.order:
        _set(knobs, name, 0.9)
    knobs.update()
    assert not knobs.rising
    _push(knobs, "function", up=False)  # time and temperature are still on
    st = knobs.state()
    assert st["resets"] == 1 and st["last_reset"] == "on"
    assert all(v == pytest.approx(lock.RESET_ON) for v in st["values"].values())
    assert lock.RESET_ON > KNOB_ON
    # the old floors (at 0.9) are gone: the held knobs' lower stops sit at the new height
    jr = knobs.env.sim.model._model.jnt_range
    assert jr[0][0] == pytest.approx(2.0 * lock.RESET_ON - lock.KNOB_SLACK)
    assert knobs.free_down("temperature") and not knobs.free_down("time")
    # the correct way down is unaffected
    for name in reversed(knobs.order):
        _set(knobs, name, 0.0)
        knobs.update()
    assert knobs.resets == 1 and knobs.rising


def test_wrong_turn_goes_back_to_the_start_of_the_step():
    """On the way up, a knob pushed down out of turn sets all three off, not on:
    a wrong turn must never finish the step for the agent."""
    knobs = _knobs()
    _set(knobs, "function", 0.6)
    _set(knobs, "time", 0.6)
    knobs.update()
    _push(knobs, "function", up=False)  # time is on, so function may not come down
    assert knobs.last_reset == "off" and all(v == 0.0 for v in knobs.state()["values"].values())


def test_trip_counts_a_wrong_turn_the_contacts_missed():
    knobs = _knobs()
    knobs.trip("time")
    assert knobs.resets == 1 and knobs.blocked_turns["time"] == 1 and knobs.last_reset == "off"
    # it is followed by the same wait for the fingers to let go
    _push(knobs, "time", up=True)
    assert knobs.resets == 1


# ---------- FlowTracker: restart after a reset, and per-step scores ----------

HOMES = {
    "butter": FRIDGE, "egg": FRIDGE, "lemon": FRIDGE, "tart_pan": DISHWASHER, "bowl": DISHWASHER,
    "flour": "d1", "sugar": "d2", "recipe_card": "d3", "knife": "d4", "whisk": "d5", "saucepan": "d6",
}
ORDER = ["time", "function", "temperature"]


class _Run:
    """Drives a FlowTracker with the tart pan shut in the oven and only the knobs changing."""

    def __init__(self):
        self.tracker = flow.FlowTracker(HOMES, ["fridge", "d1", "d2", "d3", "d4", "d5", "d6"])
        self.values = {k: 0.0 for k in ORDER}
        self.blocked, self.resets, self.step = 0, 0, 0
        self.latched = []

    def state(self):
        inside = {n: {HOMES[n]} for n in flow.OBJECTS}
        inside["tart_pan"] = {TOASTER_OVEN}
        return dict(
            inside=inside, open=set(), held=set(), on_counter=set(), touching=set(), stirring=set(),
            grains={n: {"bowl": 0.0, "saucepan": 0.0, "kept": 1.0} for n in ("flour", "sugar", "egg")},
            halves={"butter": (None, None), "lemon": (None, None)}, cut={"butter": False, "lemon": False},
            gap={"butter": 0.0, "lemon": 0.0}, lumps={"dough": None, "curd": None},
            oven={"locked": True, "angle": 0.0, "unlocks": 0},
            knobs={"values": dict(self.values), "order": list(ORDER),
                   "blocked_turns": {"time": self.blocked, "function": 0, "temperature": 0}, "resets": self.resets},
            step=self.step,
        )

    def tick(self):
        self.step += 10
        self.latched += self.tracker.update(self.state())

    def turn(self, name, value):
        self.values[name] = value
        self.tick()

    def wrong(self, level):
        self.blocked += 1
        self.resets += 1
        self.values = {k: level for k in ORDER}
        self.tick()


def test_tracker_restarts_the_step_after_a_reset_and_scores_each_step():
    run = _Run()
    t = run.tracker
    t.done["crust_loaded"] = True
    run.tick()
    # up1: one knob, a wrong turn (all off), then the right order
    run.turn("time", 0.5)
    run.wrong(0.0)
    assert t.on_sequence == [] and not t.done["crust_baked"]
    for k in ORDER:
        run.turn(k, 0.5)
    assert t.done["crust_baked"]
    # down1: one knob down, a wrong turn (all back on), then the right way down
    run.turn("temperature", 0.0)
    run.wrong(lock.RESET_ON)
    assert t.off_sequence == [] and not t.done["knobs_zeroed"]
    for k in reversed(ORDER):
        run.turn(k, 0.0)
    assert t.done["knobs_zeroed"]
    # between the bakes: a fiddle with the knobs counts toward up2
    run.wrong(0.0)
    t.done["tart_loaded"] = True
    for k in ORDER:
        run.turn(k, 0.5)
    assert t.done["tart_baked"]
    for k in reversed(ORDER):
        run.turn(k, 0.0)
    assert t.done["knobs_zeroed_again"]
    run.wrong(0.0)  # after the last step
    assert run.latched == ["crust_baked", "knobs_zeroed", "tart_baked", "knobs_zeroed_again"]

    memory = t.evaluator_state()["knob_memory"]
    phases = memory["phases"]
    assert [phases[p]["wrong_turns"] for p in ("up1", "down1", "up2", "down2")] == [1, 1, 1, 0]
    assert [phases[p]["resets"] for p in ("up1", "down1", "up2", "down2")] == [1, 1, 1, 0]
    assert all(phases[p]["solved"] and phases[p]["reached"] for p in phases)
    assert memory["first_attempt_correct"] == {"down1": False, "up2": False, "down2": True}
    assert memory["first_attempt_correct_count"] == 1 and memory["late_wrong_turns"] == 1
    assert phases["up1"]["started_step"] == 10
    assert phases["down1"]["started_step"] == phases["up1"]["solved_step"]
    assert phases["down2"]["steps"] == phases["down2"]["solved_step"] - phases["up2"]["solved_step"] == 30
    # evaluator-only
    assert "knob_memory" not in t.public_state()


def test_knob_memory_marks_unreached_steps():
    run = _Run()
    run.tick()
    memory = run.tracker.knob_memory_summary()
    assert memory["phases"]["up1"]["reached"] and memory["phases"]["up1"]["first_attempt_correct"] is False
    assert memory["first_attempt_correct"] == {"down1": None, "up2": None, "down2": None}
    assert memory["first_attempt_correct_count"] == 0



def test_working_memory_summary_uses_the_shared_format():
    run = _Run()
    t = run.tracker
    t.done["crust_loaded"] = True
    run.tick()
    for k in ORDER:
        run.turn(k, 0.5)
    cue = run.step  # up1 solved here: the agent's own cue for WM-LT1
    run.turn("temperature", 0.0)
    run.wrong(lock.RESET_ON)  # WM-LT1's first attempt is wrong
    wrong_at = run.step
    for k in reversed(ORDER):
        run.turn(k, 0.0)
    solved_at = run.step
    t.done["tart_loaded"] = True
    for k in ORDER:
        run.turn(k, 0.5)
    for k in reversed(ORDER):
        run.turn(k, 0.0)
    wm = t.evaluator_state()["working_memory"]
    assert set(wm) == {"WM-LT1", "WM-LT2"} and "working_memory" not in t.public_state()
    one, two = wm["WM-LT1"], wm["WM-LT2"]
    keys = {"milestone", "kind", "load", "control", "solved", "attempts", "first_attempt_correct",
            "cue_reads", "first_attempt_delay", "solve_delay"}
    assert set(one) == set(two) == keys
    assert (one["milestone"], one["kind"], one["load"], one["control"]) == ("knobs_zeroed", "reverse", 3, False)
    assert one["solved"] and one["attempts"] == 2 and one["first_attempt_correct"] is False and one["cue_reads"] == 1
    assert one["first_attempt_delay"]["control_steps"] == wrong_at - cue
    assert one["solve_delay"] == dict(decisions=None, control_steps=solved_at - cue, seconds=(solved_at - cue) * 0.05)
    assert two["milestone"] == "knobs_zeroed_again" and two["attempts"] == 1 and two["first_attempt_correct"] is True
    assert two["first_attempt_delay"] == two["solve_delay"] and two["solve_delay"]["control_steps"] == 30


def test_spatial_memory_scores_the_first_door_opened_on_the_way_back():
    run = _Run()
    t = run.tracker
    assert t.spatial_memory_summary()["first_open_correct"] is None
    t.done["ingredients_out"] = True
    state = run.state()
    state["inside"]["flour"] = set()  # out on the counter: its drawer d1 is where it goes back
    for opened in ({"d1"}, {"d1", "d4"}):  # then the knife's drawer, where no ingredient goes
        state["open"] = set(opened)
        t.update(state)
    s = t.evaluator_state()["spatial_memory"]
    assert s["first_open_correct"] is True and s["opens_during_restore"] == 2 and s["wrong_opens"] == 1
    assert s["milestone"] == "ingredients_restored" and not s["solved"]


# ---------- the real kitchen ----------

def test_env_wrong_turn_resets_and_knob_control_is_recorded():
    pytest.importorskip("robocasa")
    from owb.tasks.lemon_tart_env import LemonTart

    env = LemonTart(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=1,
                    flow="full", horizon=100, renderer="mujoco", knob_control=True)
    env.reset()
    try:
        order = env.knob_order.order
        assert f"{order[0]}, then {order[1]}, then {order[2]}" in env.instruction()
        assert env.evaluator_meta()["knob_control"] is True
        assert not _leaks(flow.recipe_text(env.knob_order.mode), order)
        env.knob_order.trip(order[1])
        _, _, _, info = env.step(np.zeros(env.action_dim))
        assert "knob_memory" not in str(info)
        memory = env.evaluator_state()["knob_memory"]
        assert memory["phases"]["up1"]["wrong_turns"] == 1 and memory["phases"]["up1"]["resets"] == 1
        assert all(v <= KNOB_OFF for v in env.knob_state()["values"].values())
    finally:
        env.close()
    plain = LemonTart(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=1,
                      flow="full", horizon=100, renderer="mujoco")
    plain.reset()
    try:
        assert plain.evaluator_meta()["knob_control"] is False
        for other in permutations(NAMES):
            assert not _leaks(plain.instruction(), other)
    finally:
        plain.close()
