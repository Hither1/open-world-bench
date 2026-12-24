"""Export faithful, camera-only cover views of the latest Redpine & Rivetcliff worlds.

Redpine exports the latest shared-mainland reference course (Task B, seed 7 reset:
crafted gates/columns, organic roads, wildflowers, finer traveler, Frostcrown peaks).
Rivetcliff exports the full-scale shared-mainland three-layer campaign (Task B, seed 7
reset) with three layer views (Sky archipelago, Surface mainland, Depths cavern).

Run from the repository root: python -B assets/covers/export.py OUTPUT_DIRECTORY
The output must be new. No simulator actions, lighting edits, or terrain edits.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from owb.core import blocks as B
from owb.env.redpine_reference import RedpineReferenceEnv
from owb.env.rivetcliff_campaign import RivetcliffCampaignEnv
from owb.render.scene_export import capture_scene
from owb.render.rivetcliff_campaign import static_scene, dynamic_scene, grass_prototypes, metadata as rivetcliff_meta

SEED = 7
WIDTH, HEIGHT = 1920, 1080


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def state_fingerprint(env):
    # Hash the whole environment except display/cache objects and camera callback.
    skip = {"renderer", "_renderer", "_frame", "presentation_camera", "_presentation_chase_rig"}
    state = {key: value for key, value in vars(env).items() if key not in skip}
    return hashlib.sha256(pickle.dumps(state, protocol=5)).hexdigest()


def _clear_view(env, target, offset, turns=12):
    """Pick the first rotated offset in open air with unobstructed sight line to target."""
    vox = env.world.vox
    for k in range(turns):
        angle = k * 2.0 * np.pi / turns
        c, s = np.cos(angle), np.sin(angle)
        eye = target + (offset[0] * c - offset[2] * s, offset[1], offset[0] * s + offset[2] * c)
        ray = target + (eye - target) * np.linspace(0.10, 1.0, 160)[:, None]
        cells = np.floor(ray).astype(int)
        inside = ((cells >= 0) & (cells < vox.shape)).all(axis=1)
        if not inside.all():
            continue
        if not B.SOLID[vox[cells[:, 0], cells[:, 1], cells[:, 2]]].any():
            return eye
    return target + offset


def export_redpine(output: Path) -> dict:
    sources = [
        "assets/covers/export.py", "assets/covers/render.py",
        "owb/env/redpine_reference.py", "owb/world/mainland.py",
        "owb/render/scene_export.py", "owb/render/blender_scene.py",
        "owb/render/redpine_assets.py", "owb/render/fixtures.py",
        "owb/render/models.py", "owb/render/dressing.py",
    ]
    with RedpineReferenceEnv("b", SEED, render_enabled=False) as env:
        env.reset(seed=SEED)
        digest_before = env.state_digest()
        rng_before = pickle.dumps(env.np_random.bit_generator.state)
        orig_cam = env.presentation_camera

        # Elevated 3/4 establishing view from the northwest edge of the start court,
        # clearing the gate pillars and looking south-east across the sunlit yard,
        # timber gates, horse, wildflowers, winding roads, and Frostcrown mountains.
        eye = _clear_view(env, np.array((32.0, 30.5, 38.0)), np.array((-16.5, 4.8, -22.5)))
        target = np.array((32.0, 30.5, 38.0))
        env.presentation_camera = lambda: (eye.copy(), target.copy())
        try:
            print("EXPORT redpine", np.round(eye, 1).tolist(), np.round(target, 1).tolist(), flush=True)
            scene = capture_scene(env, width=WIDTH, height=HEIGHT)
        finally:
            env.presentation_camera = orig_cam
        assert env.state_digest() == digest_before, "Redpine export changed simulator state"
        assert rng_before == pickle.dumps(env.np_random.bit_generator.state)
        scope = "Shared-mainland Redpine reference world (Task B, seed-7 reset)"
        scene.metadata["cover"] = dict(
            scope=scope, camera_only=True,
            simulation_state_unchanged=True, simulation_rng_unchanged=True,
            agent_repositioned=False, actions_executed=0, state_sha256=digest_before,
        )
        scene.save(output / "redpine.npz")
        rec = dict(
            scope=scope, task="b", seed=SEED, world_shape=list(env.world.shape),
            camera=scene.metadata["camera"], time_of_day=scene.metadata["time_of_day"],
            weather=scene.metadata.get("weather"),
            state_sha256_before=digest_before, state_sha256_after=env.state_digest(),
            simulation_rng_unchanged=True, agent_position=env.agent.pos.tolist(),
            actions_executed=0, scene_sha256=sha(output / "redpine.npz"),
            presentation_landscape=scene.metadata.get("presentation_landscape"),
            source_sha256={p: sha(ROOT / p) for p in sources},
        )
        print("EXPORTED redpine", flush=True)
        return rec


def export_rivetcliff(output: Path) -> dict:
    sources = [
        "assets/covers/export.py", "assets/covers/render_rivetcliff.py",
        "owb/env/rivetcliff_campaign.py", "owb/world/mainland.py",
        "owb/render/rivetcliff_campaign.py", "owb/render/rivetcliff_assets.py",
        "owb/render/blender_campaign.py", "owb/render/blender_campaign_baked.py",
        "owb/render/blender_scene.py", "owb/render/models.py",
        "owb/render/dressing.py",
    ]
    sky_dir = output / "rivetcliff_bundle"
    sky_dir.mkdir(parents=True, exist_ok=False)
    (sky_dir / "states").mkdir()

    with RivetcliffCampaignEnv("b", SEED, render_enabled=False) as env:
        env.reset(seed=SEED)
        digest_before = env.state_digest()
        rng_before = pickle.dumps(env.np_random.bit_generator.state)

        static, points, variants = static_scene(env)
        static.metadata["size"] = [WIDTH, HEIGHT]
        assert env.state_digest() == digest_before, "Rivetcliff static export changed state"
        static.save(sky_dir / "static.npz")
        np.savez_compressed(sky_dir / "ground-cover.npz", points=points, variants=variants)
        grass_prototypes().save(sky_dir / "grass-prototypes.npz")

        arch = env.architecture
        sites = list(env.world_sites())
        # Pick representative anchor structures on Sky, Surface, and Depths.
        sky_site = next((r for r in arch if r.get("layer") == 2), None)
        if sky_site is not None:
            sky_focus = np.asarray(sky_site["pos"], float) + (0.0, 5.0, 0.0)
        else:
            _, _, sx, sz, sy = next(s for s in sites if s[1] == 2)
            sky_focus = np.array((sx + 0.5, float(sy) + 5.0, sz + 0.5))
        sky_eye = _clear_view(env, sky_focus, np.array((-34.0, 14.0, -40.0)))

        castle = next((r for r in arch if r.get("kind") == "castle"), None)
        if castle is not None:
            surf_focus = np.asarray(castle["pos"], float) + (0.0, 6.0, 0.0)
            # Keep camera below the Sky cloud sea (levels[1] + 30 = 78 m).
            surf_eye = _clear_view(env, surf_focus, np.array((-58.0, -4.0, -64.0)))
            surf_eye[1] = min(surf_eye[1], float(env.levels[1]) + 20.0)
            surf_desc = "Rivetcliff Surface mainland: hilltop keep and rolling valley ridges"
        else:
            first = env.milestones[0]
            hamlet = [r for r in arch if r.get("id", "").startswith(first.id + "-")]
            surf_focus = np.mean([r["pos"] for r in hamlet], axis=0) + (0.0, 3.0, 0.0)
            surf_eye = _clear_view(env, surf_focus, np.array((-46.0, 26.0, -52.0)))
            surf_desc = "Rivetcliff Surface mainland: landing hamlet"

        depth_site = next((r for r in arch if r.get("layer") == 0), None)
        if depth_site is not None:
            depth_focus = np.asarray(depth_site["pos"], float) + (0.0, 4.0, 0.0)
        else:
            _, _, dx, dz, dy = next(s for s in sites if s[1] == 0)
            depth_focus = np.array((dx + 0.5, float(dy) + 4.0, dz + 0.5))
        depth_eye = _clear_view(env, depth_focus, np.array((-20.0, 8.0, -24.0)))

        view_specs = [
            ("rivetcliff", "Full-scale Rivetcliff Sky archipelago (Task B, seed-7 reset)",
             sky_eye, sky_focus, 50.0),
            ("rivetcliff-surface", f"{surf_desc} (Task B, seed-7 reset)",
             surf_eye, surf_focus, 50.0),
            ("rivetcliff-depths", "Full-scale Rivetcliff Depths outpost with bioluminescent flora (Task B, seed-7 reset)",
             depth_eye, depth_focus, 52.0),
        ]

        entries = []
        for idx, (name, scope, eye, focus, fov) in enumerate(view_specs):
            cam = dict(eye=eye.tolist(), target=focus.tolist(), fov_y=float(fov))
            state = dynamic_scene(env)
            # Recompute layer-accurate lighting, clouds, haze, and 1080p size for this camera.
            state.metadata = rivetcliff_meta(env, width=WIDTH, height=HEIGHT, camera=cam)
            state.metadata["cover"] = dict(
                scope=scope, camera_only=True,
                simulation_state_unchanged=True, simulation_rng_unchanged=True,
                agent_repositioned=False, actions_executed=0, state_sha256=digest_before,
            )
            assert env.state_digest() == digest_before, f"Rivetcliff view {name} changed state"
            assert rng_before == pickle.dumps(env.np_random.bit_generator.state)
            rel = f"states/{name}.npz"
            state.save(sky_dir / rel)
            entries.append(dict(
                index=idx, name=name, scope=scope, scene=rel,
                scene_sha256=sha(sky_dir / rel),
                camera=cam, layer=state.metadata["layer"],
                time_of_day=state.metadata["time_of_day"],
                digest=digest_before,
            ))
            print("EXPORT", name, np.round(eye, 1).tolist(), np.round(focus, 1).tolist(),
                  "layer", state.metadata["layer"], flush=True)

        bundle_manifest = dict(
            task="b", seed=SEED, world_shape=list(env.world.shape),
            initial_digest=digest_before,
            entries=entries,
            artifact_hashes={
                f: sha(sky_dir / f) for f in ("static.npz", "ground-cover.npz", "grass-prototypes.npz")
            },
            geometry_contract=static.metadata["geometry_contract"],
            presentation_landscape=static.metadata.get("presentation_landscape"),
            source_sha256={p: sha(ROOT / p) for p in sources},
        )
        (sky_dir / "frames.json").write_text(json.dumps(bundle_manifest, indent=2) + "\n")
        print("EXPORTED rivetcliff bundle (sky, surface, depths)", flush=True)
        return bundle_manifest


def main():
    output = Path(sys.argv[1])
    targets = set(sys.argv[2:]) if len(sys.argv) > 2 else {"redpine", "rivetcliff"}
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    if "redpine" in targets:
        records["redpine"] = export_redpine(output)
    if "rivetcliff" in targets:
        records["rivetcliff"] = export_rivetcliff(output)
    (output / "scenes.json").write_text(json.dumps(records, indent=2) + "\n")
    print("DONE:", ", ".join(records), flush=True)


if __name__ == "__main__":
    main()
