import numpy as np

from open_world_bench.campaign_env import TeyvatCampaignEnv
from owb.render.scene_export import TEYVAT_CHASE_DISTANCE, VIEWS, teyvat_camera
from owb.scripts.teyvat_walkthrough import FPS, STRIDE, acting, chunk_steps, frame_plan, load_trace


def test_chase_view_shortens_the_orbit_boom_without_touching_state():
    assert "chase" in VIEWS
    with TeyvatCampaignEnv("summit", 7, render_enabled=False, width=32, height=18) as env:
        env.reset(seed=7)
        digest = env.state_digest()
        eye, pivot = teyvat_camera(env, "presentation")
        near, target = teyvat_camera(env, "chase")
        assert env.state_digest() == digest
    np.testing.assert_allclose(target, pivot)
    assert abs(np.linalg.norm(near - target) - TEYVAT_CHASE_DISTANCE) < 1e-4
    assert TEYVAT_CHASE_DISTANCE < np.linalg.norm(eye - pivot)
    # Same line of sight: the chase eye lies on the orbit camera's boom.
    boom, chase = eye - pivot, near - pivot
    np.testing.assert_allclose(boom / np.linalg.norm(boom), chase / np.linalg.norm(chase), atol=1e-5)


def test_frame_plan_holds_every_milestone_and_chunks_tile_it():
    _, rows = load_trace("summit")
    plan = frame_plan(rows)
    finishing = {r["step"] for r in rows if any(e["type"] == "milestone_complete" for e in r["events"])}
    assert finishing <= set(plan) and all(plan[s] > 1 for s in finishing)
    assert 0 in plan and rows[-1]["step"] in plan
    actions = {r["step"] for r in rows if acting(r)}
    assert actions and actions <= set(plan) and all(plan[s] > 1 for s in actions)
    assert all(s % STRIDE == 0 for s in plan if s not in finishing | actions | {0, rows[-1]["step"]})
    assert plan[rows[-1]["step"]] >= 2 * FPS
    tiles = [s for k in range(6) for s in chunk_steps(plan, k, 6)]
    assert tiles == list(plan)


def test_action_gestures_change_only_presentation_meshes():
    from open_world_bench.character import CharacterState
    from open_world_bench.render.meshes import MeshBatch, add_character
    from owb.render import pose

    def mesh(gesture=None):
        batch = MeshBatch()
        add_character(batch, CharacterState(pos=np.zeros(3, np.float32)), gesture=gesture)
        return np.concatenate([np.asarray(v).reshape(-1, 3, 3) for v in batch.verts])

    plain = mesh()
    assert np.array_equal(plain, mesh(None))
    for gesture in pose.TEYVAT_GESTURES:
        shaped = mesh(gesture)
        assert np.isfinite(shaped).all() and (shaped.shape != plain.shape or not np.allclose(shaped, plain)), gesture
    with TeyvatCampaignEnv("summit", 7, render_enabled=False, width=32, height=18) as env:
        env.reset(seed=7)
        digest = env.state_digest()
        pose.note_teyvat(env, [0, 0, 0, 1, 0, 1, 0])
        assert pose.teyvat_gesture(env) == "skill" and env.state_digest() == digest
        env.steps += 1
        assert pose.teyvat_gesture(env) is None
