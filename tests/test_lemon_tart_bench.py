"""The lemon tart through the common interface (owb.make_env)."""
import numpy as np
import pytest

pytest.importorskip("robocasa")

import owb
from owb.bench.evaluation import restore_action
from owb.bench.framework import (CONTROLS, MODALITIES, ROBOT_ACTION_DIM, ROBOT_ACTION_LAYOUT,
                                 ROBOT_STATE_NAMES, neutral_action)
from owb.bench.tasks import get_task


def test_layout_is_contiguous_and_12_d():
    ends = [0] + [end for _, _, end in ROBOT_ACTION_LAYOUT]
    assert [start for _, start, _ in ROBOT_ACTION_LAYOUT] == ends[:-1]
    assert ROBOT_ACTION_DIM == 12 and neutral_action()["robot"].dtype == np.float64


def test_unrepresentable_decision_duration_is_rejected():
    with pytest.raises(ValueError, match="positive multiple"):
        owb.make_env("mobile_manipulation/lemon-tart-v1", image_size=(32, 24), decision_seconds=0.07)


def test_lemon_tart_native_interface():
    from owb.tasks.lemon_tart_bench import LemonTartConfig
    spec = get_task("mobile_manipulation/lemon-tart-v1")
    assert spec.environment == "mobile_manipulation" and not spec.demo_supported
    native = LemonTartConfig(interface="native")
    with owb.make_env(spec.id, seed=7, image_size=(64, 48), native_config=native) as env:
        obs, info = env.reset(seed=7)
        assert env.observation_space.contains(obs)
        assert dict(zip(CONTROLS, obs["control_mask"])) == dict(target=0, option=0, vector=0, robot=1)
        assert [m for m, on in zip(MODALITIES, obs["modality_mask"]) if on] == ["robot_state"]
        assert obs["robot_state"].shape == (len(ROBOT_STATE_NAMES),) and obs["rgb"].shape == (48, 64, 3)
        assert info["task_progress"] == 0 and info["success"] is False and info["success_defined"]
        assert "Make a lemon tart" in obs["instruction"] and "The recipe card reads" not in obs["instruction"]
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
        env.reset(seed=7)
        assert env.native.state_digest() == start  # every reset rebuilds the same episode


def test_schema_4_recordings_restore_without_robot():
    with owb.make_env("mobile_manipulation/lemon-tart-v1", seed=7, image_size=(64, 48)) as env:
        old = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in neutral_action().items() if k != "robot"}
        action = restore_action(env.action_space, old)
        assert env.action_space.contains(action) and not action["robot"].any()


def test_a_decision_is_action_repeat_native_steps_after_a_turn():
    """robosuite rotates the base command in place; each of a decision's control steps gets a fresh
    copy, so a turned base then driven forward moves as native steps with fresh copies do."""
    from owb.tasks.lemon_tart_bench import LemonTartBenchEnv, LemonTartConfig

    cfg = LemonTartConfig(seed=3, width=32, height=24, interface="native")
    bench, native = LemonTartBenchEnv(cfg), LemonTartBenchEnv(cfg)
    try:
        bench.reset()
        native.reset()
        assert bench.state_digest() == native.state_digest()
        turn, ahead = np.zeros(12), np.zeros(12)
        turn[9], ahead[7], turn[11], ahead[11] = 1.0, 1.0, 1.0, 1.0
        for a in [turn] * 15 + [ahead] * 3:
            bench.step(a)
            for _ in range(cfg.action_repeat):
                native.env.step(a.copy())
            assert bench.state_digest() == native.state_digest()
    finally:
        bench.close()
        native.close()
