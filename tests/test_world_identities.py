"""Identity, instrumentation and route checks without rendering a presentation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from open_world_bench.campaign_env import SparshoalCampaignEnv
from open_world_bench.character import CharacterState
from open_world_bench.render import campaign_assets, meshes
from owb import available_environments, make_env, task_specs
from owb.bench.evaluation import load_suite, run_task, verify_task
from owb.bench.framework import COMMANDS
from owb.bench.tasks import get_task, resolve_task
from owb.entities.npc import KINDS
from owb.env.rivetcliff_reference import RivetcliffReferenceEnv
from owb.render import creatures, hud, models, rivetcliff_assets


def test_canonical_task_ids_in_registry_and_suites():
    worlds = {"sparshoal", "redpine", "rivetcliff"}
    assert set(available_environments("character")) == worlds
    specs = task_specs()
    assert len({s.id for s in specs}) == len(specs)
    for spec in specs:
        assert get_task(spec.id) is resolve_task(spec.environment, spec.name) is spec
        assert spec.id == spec.public_id == f"{spec.environment}/{spec.name}-v1"
        if spec.environment in worlds:
            record = spec.metadata()
            assert record["public_id"] == record["id"]
            assert record["world_revision"].startswith(spec.environment + "-")
    suite_ids = {entry["task"] for name in ("smoke-v1", "core-v1", "memory-v1")
                 for entry in load_suite(name)["tasks"]}
    assert suite_ids == {s.id for s in specs}


@pytest.mark.parametrize("task,slot", [("gale", "cleansing"), ("meridian", "desert")])
def test_survey_assignment_uses_native_slot(task, slot):
    with make_env("sparshoal", task=task, variant="small") as env:
        assert env.config.task == task
        assert env.native.task == slot


def test_recorded_task_identity_and_replay(tmp_path):
    output = tmp_path / "run"
    summary = run_task("sparshoal/gale-v1", output, agent="demo", max_steps=2)
    task = json.loads((output / "config.json").read_text())["task"]
    assert task["id"] == task["public_id"] == summary["task_id"] == "sparshoal/gale-v1"
    assert json.loads((output / "verification.json").read_text())["checked_actions"] == 2
    with (output / "actions.jsonl").open("a") as log:
        log.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        verify_task(output)
    assert not (output / "verification.json").exists()


def test_forecast_depends_on_both_readings():
    with SparshoalCampaignEnv("cleansing", 7, render_enabled=False, geography_scale=.5) as env:
        env.reset(seed=7)
        c = env.campaign
        assert len(c.milestones) == 17
        assert set(c.sites["forecast"].requirements) == {"west", "east"}
        west, east = (c.sites[k].sequence for k in ("west", "east"))
        assert c.sites["forecast"].sequence == (west[0], east[1], west[2])
        assert c.milestones["final"].requires == ("forecast",)
        assert all("guard" not in station.entities for station in c.sites.values())


def test_cable_car_and_lift_are_station_bound():
    with RivetcliffReferenceEnv("b", 7) as env:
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
    for draw in (rivetcliff_assets.depot_control_terminal, rivetcliff_assets.depot_hover_platform,
                 rivetcliff_assets.depot_navigation_core):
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
