"""The guest dessert through the common interface (owb.make_env), as the lemon tart's
tests/test_lemon_tart_bench.py."""
import string

import numpy as np
import pytest

import owb
from owb.bench.framework import CONTROLS, MODALITIES, ROBOT_STATE_NAMES, neutral_action
from owb.bench.tasks import GUEST_DESSERT_BUDGET, PROVISIONAL_BUDGETS, get_task, resolve_task

TASK = "mobile_manipulation/guest-dessert-v1"


def test_task_is_registered_with_the_middle_budget():
    from owb.bench.baselines import guest_dessert_interact as gdi
    spec = get_task(TASK)
    assert spec.environment == "mobile_manipulation" and spec.backend == "guest_dessert" and not spec.demo_supported
    assert spec.max_steps == GUEST_DESSERT_BUDGET == gdi.BUDGET["decisions"] and TASK not in PROVISIONAL_BUDGETS
    assert "provisional" not in spec.description
    assert resolve_task("mobile_manipulation", "guest-dessert") is spec
    assert resolve_task("mobile_manipulation").id == "mobile_manipulation/lemon-tart-v1"  # still the default


def test_core_suite_lists_the_guest_dessert():
    from owb.bench.evaluation import load_suite

    entry = next(e for e in load_suite("core-v1")["tasks"] if e["task"] == TASK)
    assert entry["max_steps"] == GUEST_DESSERT_BUDGET and entry["budget"].startswith("2x")
    assert entry["action_interface"] == "middle" and entry["information_condition"] == "assisted_interactions"


def test_owb_list_shows_it(capsys):
    from owb.cli import main

    main(["list"])
    assert TASK in capsys.readouterr().out


def test_longest_instruction_fits_the_text_space():
    """Task text with every matched control, the recipe card with the orders, a name card and
    the room line: within schema 5's 4,096 printable characters."""
    pytest.importorskip("robocasa")
    from owb.tasks import guest_dessert_env as gde
    from owb.tasks import lemon_tart_lock

    text = gde.INSTRUCTION + gde.count_text({"lemon": 2, "strawberry": 8, "blueberry": 20})
    text += lemon_tart_lock.KNOB_CONTROL.format("temperature", "function", "time")
    orders = {c: "strawberry" for c in ("teal", "purple", "orange", "yellow")}
    text += "\n\nThe recipe card reads:\n" + gde.recipe_text("recipe", orders)
    text += "\n\nThe name card reads: Bartholomew: strawberry tart"
    text += "\n\nRoom: living room. Time of day: afternoon."
    assert len(text) <= 4096, len(text)
    assert set(text) <= set(string.printable)


@pytest.fixture(scope="module")
def env():
    pytest.importorskip("robocasa")
    from owb.tasks.guest_dessert_bench import GuestDessertConfig

    # these tests are about the native 12-D control (the middle default: test_guest_dessert_middle.py)
    with owb.make_env(TASK, seed=1, image_size=(64, 48), native_config=GuestDessertConfig(interface="native")) as env:
        yield env


def test_guest_dessert_common_interface(env):
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert dict(zip(CONTROLS, obs["control_mask"])) == dict(target=0, option=0, vector=0, robot=1)
    assert [m for m, on in zip(MODALITIES, obs["modality_mask"]) if on] == ["robot_state"]
    assert obs["robot_state"].shape == (len(ROBOT_STATE_NAMES),) and obs["rgb"].shape == (48, 64, 3)
    assert info["task_progress"] == 0 and info["success"] is False and info["success_defined"]
    text = obs["instruction"]
    assert text.startswith("Four guests are waiting") and "The recipe card reads" not in text
    assert text.endswith("Room: kitchen. Time of day: morning.")
    native = info["native"]
    assert len(native["milestones"]) == 30 and native["room"] == "kitchen" and native["time_of_day"] == "morning"
    assert native["name_card"] is None and native["recipe_card"] is None and "session_break" not in native
    start = env.native.state_digest()
    action = neutral_action()
    action["robot"][10] = 1.0  # close the gripper on nothing
    said = []
    for _ in range(4):
        obs, reward, terminated, truncated, info = env.step(action)
        said += info["native"]["feedback"]
    assert said == ["the gripper closes on nothing"] and not (terminated or truncated)
    assert info["simulated_seconds"] == pytest.approx(4 * 0.2)
    moved = neutral_action()
    moved.update(move=np.ones(2, np.float32), command=1)
    _, _, _, _, info = env.step(moved)
    assert dict(type="action_unavailable", command="interact") in info["events"]
    # the tracker's delays in decisions count the bench's decisions, as the model runner's do
    assert env.native.env.decision_count == env.native.decisions == 5
    assert env.native.env._sense_flow()["decision"] == 5  # what the tracker's events carry
    # nothing privileged in the native info: milestones (for scoring), feedback, text channels
    assert set(info["native"]) == {"milestones", "success", "feedback", "control_steps", "recipe_card", "name_card",
                                   "room", "time_of_day"}
    env.reset(seed=1)
    assert env.native.state_digest() == start  # every reset rebuilds the same episode
    assert env.native.env.decision_count == 0


def test_same_initial_state_as_the_skill_oracle(env):
    """The bench builds GuestDessert exactly as the oracle's make_env does by default, without the
    offscreen renderer (as the --no-offscreen seed-1 reference trace), and attaches the camera's
    renderer only after reset, which changes nothing: a verified trace's actions replay through
    make_env and its bank restores there. (The offscreen renderer at construction changes the reset
    state: seed 1 starts at b1486f... without it, b3546f... with it.)"""
    from owb.scripts.guest_dessert_skill_oracle import digest, make_env

    env.reset(seed=1)
    assert env.native.state_digest().startswith("b1486f7ffa20")
    assert not env.native.offscreen_at_build and env.native.env.sim._render_context_offscreen is not None
    oracle = make_env(1)
    try:
        assert digest(oracle) == env.native.state_digest()
    finally:
        oracle.close()


def test_a_bank_recorded_with_the_offscreen_renderer_is_built_with_it(tmp_path):
    """A bank's checkpoints.json says how its trace was built; the bench follows it."""
    pytest.importorskip("robocasa")
    import json

    from owb.scripts.guest_dessert_skill_oracle import digest, make_env
    from owb.tasks.guest_dessert_bench import GuestDessertBenchEnv, GuestDessertConfig

    (tmp_path / "checkpoints.json").write_text(json.dumps(dict(has_offscreen_renderer=True)))
    bench = GuestDessertBenchEnv(GuestDessertConfig(seed=1, width=32, height=24, checkpoint_bank=str(tmp_path),
                                                    interface="native"))
    oracle = make_env(1, offscreen=True)
    try:
        obs, _ = bench.reset()
        assert bench.offscreen_at_build and obs["rgb"].shape == (24, 32, 3)
        assert bench.state_digest() == digest(oracle) and digest(oracle).startswith("b3546f2b6b99")
    finally:
        oracle.close()
        bench.close()
    with pytest.raises(FileNotFoundError, match="index the verified trace"):
        GuestDessertBenchEnv(GuestDessertConfig(seed=1, checkpoint_bank=str(tmp_path / "none"))).reset()


def test_a_decision_is_action_repeat_native_steps_after_a_turn(env):
    """robosuite rotates the base command in place; each of a decision's control steps gets a fresh
    copy, so a turned base then driven forward moves as native steps with fresh copies do."""
    from owb.scripts.guest_dessert_skill_oracle import digest, make_env

    env.reset(seed=1)
    bench = env.native
    oracle = make_env(1)
    try:
        assert digest(oracle) == bench.state_digest()
        turn, ahead = np.zeros(12), np.zeros(12)
        turn[9], ahead[7], turn[11], ahead[11] = 1.0, 1.0, 1.0, 1.0
        for a in [turn] * 15 + [ahead] * 3:
            bench.step(a)
            for _ in range(bench.cfg.action_repeat):
                oracle.step(a.copy())
            assert bench.state_digest() == digest(oracle)
        assert abs(bench.base_yaw) > 0.5  # the base did turn
    finally:
        oracle.close()


def test_evaluator_state_and_memory_report(env):
    from owb.tasks.guest_dessert_bench import SUMMARY_FIELDS

    env.reset(seed=1)
    ev = env.native.evaluator_state()
    assert set(ev["milestones"]) == set(env.native.env.tracker.done) and "guest_dessert" in ev
    report = env.native.memory_report()
    assert {"WM-GD1", "door_return", "seat_binding", "restore_opens", "knobs-down1", "knobs-up2",
            "knobs-down2"} <= set(report)
    for probe, summary in report.items():
        assert set(SUMMARY_FIELDS) <= set(summary), probe  # the shared summary format
        assert summary["first_attempt_correct"] is None and summary["solved"] is False, probe
    assert report["WM-GD1"]["cue_reads"] == 0 and report["seat_binding"]["load"] == 4


def test_memory_report_fields():
    """The shared fields from the tracker's scores (a hand-made evaluator state)."""
    from owb.tasks.guest_dessert_bench import memory_report

    d = lambda steps, decisions=None: dict(steps=steps, seconds=steps * 0.05, decisions=decisions)  # noqa: E731
    knob = dict(milestone="knobs_zeroed", solved=True, wrong_turns=1, first_attempt_correct=False,
                solved_step=900, across_break=False, across_session=False)
    state = dict(milestones=dict(fillings_mixed=True, living_room_returned=True, tarts_served=False,
                                 ingredients_restored=True),
                 guest_dessert=dict(
                     fruit_counts=dict(exact_total=True, delay_since_cards=d(4000, 700), wm_valid=True),
                     knob_memory=dict(phases=dict(up1=dict(solved=True, solved_step=500), down1=knob)),
                     door_return=dict(first_door="door_left", first_door_correct=False, wrong_opens=1, delay=d(9000)),
                     seat_binding=dict(orders=dict(a=1, b=2, c=3, e=4), first_placement=dict(p=1, q=2, r=3, s=4),
                                       first_placement_correct_count=4, moves=0, correct=4, delay=d(200, 30)),
                     card_reads=dict(name_card_0=dict(reads=2), name_card_1=dict(reads=1)),
                     restore_opens=dict(morning=dict(opens=3, wrong_opens=1, neutral_opens=0,
                                                     events=[dict(verdict="wrong")]))))
    r = memory_report(state)
    wm = r["WM-GD1"]
    assert (wm["solved"], wm["attempts"], wm["first_attempt_correct"], wm["cue_reads"], wm["valid"]) == (
        True, 1, True, 3, True)
    assert wm["first_attempt_delay"] == dict(decisions=700, control_steps=4000, seconds=200.0)
    k = r["knobs-down1"]
    assert (k["attempts"], k["first_attempt_correct"], k["solve_delay"]["control_steps"]) == (2, False, 400)
    assert r["door_return"]["attempts"] == 2 and r["door_return"]["first_attempt_correct"] is False
    assert r["seat_binding"]["first_attempt_correct"] is True and r["seat_binding"]["solved"] is False
    assert r["seat_binding"]["first_attempt_delay"]["decisions"] == 30
    assert r["restore_opens"]["first_attempt_correct"] is False and r["restore_opens"]["attempts"] == 3


def test_wm_window_is_limits_by_unit():
    from owb.tasks.guest_dessert_bench import GuestDessertConfig

    assert GuestDessertConfig().wm_window is None
    assert GuestDessertConfig(wm_window=4096).wm_window == {"decisions": 4096}  # a bare number: decisions
    assert GuestDessertConfig(wm_window={"seconds": 600}).wm_window == {"seconds": 600}
    with pytest.raises(ValueError, match="unknown units"):
        GuestDessertConfig(wm_window={"tokens": 10})


def test_wm_valid_through_make_env(env):
    """A window in decisions is judged on the bench's decision count; a declared unit with no
    measurement gives None (unknown), not False."""
    env.reset(seed=1)
    tracker = env.native.env.tracker
    tracker.wm_window = {"decisions": 10, "steps": 100}
    tracker.card_read_before_fetch = {"step": 0, "time": 0.0, "decision": None}
    tracker.first_fetch = {"step": 50, "time": 2.5, "decision": None}
    assert tracker.fruit_counts()["wm_valid"] is None
    tracker.card_read_before_fetch["decision"], tracker.first_fetch["decision"] = 0, 5
    assert tracker.fruit_counts()["wm_valid"] is True
    tracker.first_fetch["step"] = 500
    assert tracker.fruit_counts()["wm_valid"] is False
    env.reset(seed=1)


def test_native_config_flags_reach_the_environment():
    pytest.importorskip("robocasa")
    from owb.tasks.guest_dessert_bench import GuestDessertConfig

    cfg = GuestDessertConfig(count_control=True, session_break=True, wm_window=500, interface="native")
    with owb.make_env(TASK, seed=2, image_size=(32, 24), native_config=cfg) as env:
        obs, _ = env.reset()
        native = env.native.env
        assert native.count_control and native.session_break and native.seed == 2
        assert native.tracker.wm_window == {"decisions": 500}
        # the first session ends at the break: truncated, flagged; the native env goes on
        native.tracker.break_due = True
        obs, _, terminated, truncated, info = env.step(neutral_action())
        assert truncated and not terminated and info["native"]["session_break"] is True
        assert obs["instruction"].endswith("Time of day: afternoon.")
        _, _, terminated, truncated, info = env.native.step(np.zeros(12))
        assert not (terminated or truncated) and "session_break" not in info and info["time_of_day"] == "afternoon"
        assert "Take out" in obs["instruction"]
    with pytest.raises(TypeError):
        owb.make_env(TASK, seed=2, image_size=(32, 24), native_config=object())
