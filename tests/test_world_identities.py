"""Identity, instrumentation and route checks without rendering a presentation."""
from types import SimpleNamespace

import numpy as np
import pytest

from open_world_bench.campaign_env import TeyvatCampaignEnv
from open_world_bench.character import CharacterState
from open_world_bench.render import campaign_assets, meshes
from owb.bench.framework import COMMANDS
from owb.bench.tasks import get_task, resolve_task
from owb.entities.npc import KINDS
from owb.env.skylands_reference import SkylandsReferenceEnv
from owb.render import creatures, hud, models, skylands_assets


def test_public_keys_resolve_to_existing_backends():
    for world, task, key in (
        ("sparshoal", "gale", "teyvat/cleansing-v1"),
        ("sparshoal", "meridian", "teyvat/desert-v1"),
        ("redpine", "task-a", "wildlands/task-a-v1"),
        ("rivetcliff", "task-b", "skylands/task-b-v1"),
    ):
        assert resolve_task(world, task) is get_task(key)
        assert get_task(f"{world}/{task}-v1") is get_task(key)
        record = get_task(key).metadata()
        assert record["public_id"] == f"{world}/{task}-v1"
        assert record["world_revision"].startswith(world + "-")


def test_forecast_depends_on_both_readings():
    with TeyvatCampaignEnv("cleansing", 7, render_enabled=False, geography_scale=.5) as env:
        env.reset(seed=7)
        c = env.campaign
        assert len(c.milestones) == 17
        assert set(c.sites["forecast"].requirements) == {"west", "east"}
        west, east = (c.sites[k].sequence for k in ("west", "east"))
        assert c.sites["forecast"].sequence == (west[0], east[1], west[2])
        assert c.milestones["final"].requires == ("forecast",)
        assert all("guard" not in station.entities for station in c.sites.values())


def test_cable_car_and_lift_are_station_bound():
    with SkylandsReferenceEnv("b", 7) as env:
        env.reset(seed=7)
        cars = [v for v in env.movers.values() if v["kind"] == "shuttle"]
        assert cars and all("history" not in v for v in cars)
        assert set(env.commands) <= set(COMMANDS)
        assert "dispatch" in env.commands and "reverse" not in env.commands
        assert env._ascend()[0]["reason"] == "board_at_service_stop"
        start, end = next(env._service_stops())
        env.agent.pos[:] = start
        assert env._ascend()[0]["type"] == "ascended"
        np.testing.assert_allclose(env.agent.pos, end)


@pytest.mark.parametrize("detail", [False, True])
def test_crew_and_station_meshes(detail):
    batch = models.ModelBatch()
    batch.presentation_detail = detail
    meshes.add_character(batch, CharacterState())
    for role in ("radio", "meter", "logbook"):
        campaign_assets.add_campaign_fixture(batch, role, np.zeros(3), 0, False, 1, role, 4)
    for coat in (models.PATROL_COAT, models.FREIGHT_COAT):
        color = np.asarray(coat)/255
        models.traveler(batch, np.zeros(3), 0, color=color)
        creatures.rider(batch, np.zeros(3), 0, color, fine=detail)
    for kind in ("thorn_runner", "crag_beetle", "fire_spore_crab"):
        spec = KINDS[kind]
        creatures.emit(batch, [dict(kind=kind, color=spec.color, height=spec.height, pos=(0,1,0))], 0)
    for draw in (skylands_assets.depot_control_terminal, skylands_assets.depot_hover_platform,
                 skylands_assets.depot_navigation_core):
        draw(batch, np.zeros(3))
    assert np.isfinite(np.concatenate(batch.verts)).all()


def test_gauges_preserve_frame_bounds():
    agent = SimpleNamespace(health=12, max_health=24, stamina=0, stamina_cap=100)
    rgb = np.zeros((48, 96, 3), dtype=np.uint8)
    hud.draw_hud(rgb, agent)
    assert np.any(rgb[:20]) and not np.any(rgb[20:])
    hud.draw_hud(rgb[:3, :4], agent, freight=True)


@pytest.mark.parametrize("kind,radius", [
    ("signal_mast", 3.6), ("stone_lantern", 1.1), ("frost_ruin", 3.8), ("desert_obelisk", 2.8),
])
def test_survey_landmarks_keep_reserved_footprints(kind, radius):
    from owb.render.dressing import structure_template
    vertices, *_ = structure_template(kind, 7)
    assert np.isfinite(vertices).all()
    assert np.linalg.norm(vertices[..., [0, 2]], axis=-1).max() < radius
