"""Export Cycles scenes of the latest shared Sparshoal island (sparshoal-shared-world-v2).

Each view resets an active benchmark task at seed 7 (cleansing or desert; the
removed summit task is not used) and moves only the presentation camera: no
actions run, and the simulator state and all RNGs are asserted unchanged.

Usage: python -B assets/covers/export_sparshoal.py OUT [VIEW ...]
"""
from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from export import sha
from open_world_bench.campaign_env import SparshoalCampaignEnv
from open_world_bench.campaign_world import REGION_NAMES, TOWN, WORLD_VERSION
from owb.render.scene_export import capture_scene

SEED = 7


def _site(env, sid):
    return np.asarray(env.world.ground_pos(*env.campaign.sites[sid].center), float)


def overview(env):
    """Whole shared island from above the southern sea, looking north."""
    return np.array((-160.0, 640.0, 1180.0)), np.array((0.0, 20.0, -160.0))


def cleansing(env):
    """Cover view: western valley station/shrine looking east-northeast toward
    the central massif across wildflowers, cobblestones, and pine forest."""
    sid = 'jetty' if 'jetty' in env.campaign.sites else (
        'shrine_1' if 'shrine_1' in env.campaign.sites else next(iter(env.campaign.sites))
    )
    centre = _site(env, sid)
    return centre + (-14.5, 3.8, 12.5), centre + (2.0, 2.3, -2.0)


def emberwick(env):
    """Emberwick town on the v2 camp road: stalls, timber houses, pavilion, windmill."""
    tx, tz = TOWN[0] * env.geography_scale, TOWN[1] * env.geography_scale
    centre = np.asarray(env.world.ground_pos(tx, tz), float)
    return centre + (-36.0, 6.2, -7.0), centre + (6.0, 3.2, 2.0)


def desert(env):
    """Zenith desert temple: watchtower, sandstone archway, sealed archive door."""
    centre = _site(env, 'temple_1')
    return centre + (-16.5, 4.6, 16.5), centre + (4.0, 2.6, 0.5)


VIEWS = dict(
    cleansing=('cleansing', cleansing),
    emberwick=('cleansing', emberwick),
    desert=('desert', desert),
    sparshoal=('cleansing', overview),
)


def export(name, output, width=1920, height=1080):
    task, frame = VIEWS[name]
    # Small policy buffer only for reset; Cycles exports at native 1080p.
    with SparshoalCampaignEnv(task, SEED, width=32, height=18) as env:
        env.reset(seed=SEED)
        rng_before = pickle.dumps((
            env.rng.bit_generator.state,
            env.np_random.bit_generator.state,
            env.world.rng.bit_generator.state,
            env.campaign.rng.bit_generator.state,
        ))
        digest_before = env.state_digest()
        original_camera, original_render = env.cam, env.cfg.render
        eye, target = frame(env)
        try:
            env.cam = replace(
                original_camera,
                eye=eye.astype(np.float32),
                pivot=target.astype(np.float32),
            )
            # Presentation-only reach for vegetation; policy renderer untouched.
            env.cfg.render = replace(
                original_render,
                prop_draw_distance=2200 if name == 'sparshoal' else 480,
                max_view_distance=4000 if name == 'sparshoal' else 1400,
            )
            print(f"EXPORT {name}", eye.round(1).tolist(), target.round(1).tolist(), flush=True)
            scene = capture_scene(env, width=width, height=height)
            if name == 'sparshoal':
                scene.metadata["haze"] = dict(start=500.0, distance=4000.0, amount=0.6)
        finally:
            env.cam, env.cfg.render = original_camera, original_render
        after = env.state_digest()
        assert digest_before == after, "Export changed simulator state"
        assert rng_before == pickle.dumps((
            env.rng.bit_generator.state,
            env.np_random.bit_generator.state,
            env.world.rng.bit_generator.state,
            env.campaign.rng.bit_generator.state,
        )), "Export changed simulator RNG"
        region = REGION_NAMES[task]
        scopes = dict(
            sparshoal="Whole shared Sparshoal island (sparshoal-shared-world-v2, cleansing reset)",
            cleansing=f"{region} shrine pavilion ({WORLD_VERSION}, cleansing seed-7 reset)",
            emberwick=f"Emberwick town on the camp road ({WORLD_VERSION}, cleansing seed-7 reset)",
            desert=f"{region} temple and archive ({WORLD_VERSION}, desert seed-7 reset)",
        )
        scope = scopes[name]
        scene.metadata["cover"] = dict(
            scope=scope, camera_only=True, world=WORLD_VERSION,
            simulation_state_unchanged=True, simulation_rng_unchanged=True,
            agent_repositioned=False, actions_executed=0, state_sha256=digest_before,
        )
        path = output / f"{name}.npz"
        scene.save(path)
        return dict(
            scope=scope, task=task, seed=SEED, world=WORLD_VERSION,
            island_extent_metres=env.world.terrain.cfg.size,
            geography_scale=env.geography_scale, camera=scene.metadata["camera"],
            time_of_day=scene.metadata["time_of_day"],
            state_sha256_before=digest_before, state_sha256_after=after,
            simulation_rng_unchanged=True, agent_position=env.char.pos.tolist(),
            actions_executed=0, scene_sha256=sha(path),
        )


def main():
    output = Path(sys.argv[1])
    names = sys.argv[2:] or list(VIEWS)
    output.mkdir(parents=True, exist_ok=False)
    sources = [
        "assets/covers/export_sparshoal.py", "assets/covers/export.py", "assets/covers/render.py",
        "owb/render/scene_export.py", "owb/render/blender_scene.py",
        "open_world_bench/campaign_world.py", "open_world_bench/campaign_env.py",
        "open_world_bench/campaign_tasks.py", "open_world_bench/render/assets.py",
        "open_world_bench/render/campaign_assets.py", "open_world_bench/render/figure.py",
        "open_world_bench/render/soft_renderer.py", "open_world_bench/world.py",
    ]
    records = {name: export(name, output) for name in names}
    for record in records.values():
        record["source_sha256"] = {p: sha(ROOT / p) for p in sources}
    (output / "scenes.json").write_text(json.dumps(records, indent=2) + "\n")
    print("EXPORTED", ", ".join(records), "; simulator state and RNG preserved", flush=True)


if __name__ == "__main__":
    main()
