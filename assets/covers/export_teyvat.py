"""Export Cycles scenes of the one shared Teyvat island (cover plus one still per region).

Each view resets the region's task at seed 7 (so its fixtures are live) and
moves only the presentation camera: no actions run, and the simulator state
and RNGs are checked unchanged. Usage: python -B assets/covers/export_teyvat.py OUT [VIEW ...]
"""
from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from export import sha, state_fingerprint
from open_world_bench.campaign_env import TeyvatCampaignEnv
from open_world_bench.campaign_world import REGION_NAMES, WORLD_VERSION
from owb.render.scene_export import capture_scene

SEED = 7


def _site(env, sid):
    return np.asarray(env.world.ground_pos(*env.campaign.sites[sid].center), float)


def _entity(env, eid):
    return np.asarray(env.world.get(eid).pos, float)


def overview(env):
    """Cover: the whole island from above the southern sea, looking north."""
    return np.array((-160.0, 640.0, 1180.0)), np.array((0.0, 20.0, -160.0))


def summit(env):
    """The snowy upper Frostfall massif: a summit shard and the spire beyond."""
    spire = _entity(env, 'final:spire')
    return spire + (-62.0, 20.0, 118.0), spire + (0.0, 3.0, 0.0)


def cleansing(env):
    """A shrine pavilion in Blightroot Valley, framed with its receivers."""
    centre = _site(env, 'shrine_2')
    return centre + (21.0, 8.5, 18.0), centre + (0.0, 2.2, -3.0)


def desert(env):
    """A Zenith desert temple: watchtower, archive door frame and closed seal."""
    centre = _site(env, 'temple_1')
    return centre + (-27.0, 10.0, 25.0), centre + (8.0, 3.0, 2.0)


VIEWS = dict(teyvat=('summit', overview), summit=('summit', summit),
             cleansing=('cleansing', cleansing), desert=('desert', desert))


def export(name, output, width=1920, height=1080):
    task, frame = VIEWS[name]
    # This small buffer is only for reset observations. Cycles exports at 1080p.
    with TeyvatCampaignEnv(task, SEED, width=32, height=18) as env:
        env.reset(seed=SEED)
        before = state_fingerprint(env)
        rng_before = pickle.dumps((env.rng.bit_generator.state, env.np_random.bit_generator.state,
                                   env.world.rng.bit_generator.state, env.campaign.rng.bit_generator.state))
        digest_before = env.state_digest()
        original_camera, original_render = env.cam, env.cfg.render
        eye, target = frame(env)
        try:
            env.cam = replace(original_camera, eye=eye.astype(np.float32), pivot=target.astype(np.float32))
            # Presentation-only reach for vegetation; the policy renderer is untouched.
            env.cfg.render = replace(original_render, prop_draw_distance=2200 if name.startswith('teyvat') else 420,
                                     max_view_distance=4000 if name.startswith('teyvat') else 1200)
            print(f"EXPORT {name}", eye.round(1).tolist(), target.round(1).tolist(), flush=True)
            scene = capture_scene(env, width=width, height=height)
            if name.startswith('teyvat'):
                # Island-scale views: ground-level haze (from 70 m) would hide the island.
                scene.metadata["haze"] = dict(start=500.0, distance=4000.0, amount=.6)
        finally:
            env.cam, env.cfg.render = original_camera, original_render
        after = state_fingerprint(env)
        assert before == after, "Export changed simulator state"
        assert digest_before == env.state_digest()
        assert rng_before == pickle.dumps((env.rng.bit_generator.state, env.np_random.bit_generator.state,
                                           env.world.rng.bit_generator.state, env.campaign.rng.bit_generator.state))
        region = REGION_NAMES[task]
        scope = ("Whole shared Teyvat island (all three regions)" if name.startswith('teyvat')
                 else f"{region}, {task} task at its seed-7 reset state")
        scene.metadata["cover"] = dict(scope=scope, camera_only=True, world=WORLD_VERSION,
            simulation_state_unchanged=True, simulation_rng_unchanged=True,
            agent_repositioned=False, actions_executed=0, state_sha256=before)
        path = output / f"{name}.npz"
        scene.save(path)
        return dict(scope=scope, task=task, seed=SEED, world=WORLD_VERSION,
                    island_extent_metres=env.world.terrain.cfg.size,
                    geography_scale=env.geography_scale, camera=scene.metadata["camera"],
                    time_of_day=scene.metadata["time_of_day"], state_sha256_before=before,
                    state_sha256_after=after, simulation_rng_unchanged=True,
                    agent_position=env.char.pos.tolist(), actions_executed=0, scene_sha256=sha(path))


def main():
    output = Path(sys.argv[1])
    names = sys.argv[2:] or list(VIEWS)
    output.mkdir(parents=True, exist_ok=False)
    sources = ["assets/covers/export_teyvat.py", "assets/covers/export.py", "assets/covers/render.py",
               "owb/render/scene_export.py", "owb/render/blender_scene.py",
               "open_world_bench/campaign_world.py", "open_world_bench/campaign_env.py",
               "open_world_bench/campaign_tasks.py", "open_world_bench/render/assets.py",
               "open_world_bench/render/campaign_assets.py", "open_world_bench/render/soft_renderer.py",
               "open_world_bench/world.py"]
    records = {name: export(name, output) for name in names}
    for record in records.values():
        record["source_sha256"] = {p: sha(ROOT / p) for p in sources}
    (output / "scenes.json").write_text(json.dumps(records, indent=2) + "\n")
    print("EXPORTED", ", ".join(records), "; simulator state and RNG preserved", flush=True)


if __name__ == "__main__":
    main()
