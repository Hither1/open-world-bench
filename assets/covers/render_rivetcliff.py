"""Run inside Blender: render Rivetcliff full-world campaign covers at 1080p / 128 spp.

Uses the exact full-world baked ground cover and PBR layer lighting from
``owb/render/blender_campaign_baked.py`` with Cycles GPU (OPTIX).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "owb/render"))
import blender_campaign as campaign
import blender_campaign_baked as baked
from blender_scene import setup_scene, build_materials, DEVICES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", choices=DEVICES, default="OPTIX")
    a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])

    manifest = json.loads((a.bundle / "frames.json").read_text())
    for rel, expected in manifest["artifact_hashes"].items():
        actual = hashlib.sha256((a.bundle / rel).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Scene artifact changed: {rel}")

    a.output.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    with np.load(a.bundle / "static.npz", allow_pickle=False) as d:
        static_meta = json.loads(str(d["metadata"]))

    scene = setup_scene(static_meta, a.samples, a.threads, a.device)
    scene.render.use_persistent_data = True
    preferences = bpy.context.preferences.addons["cycles"].preferences
    accelerators = [item.name for item in preferences.devices if item.type == a.device and item.use]

    # Seed renderer-report.json so bake_ground_cover can attach its geometry record.
    report_path = a.output / "renderer-report.json"
    report_path.write_text(json.dumps(dict(
        engine=scene.render.engine,
        blender_version=bpy.app.version_string,
        device=scene.cycles.device,
        compute_device=preferences.compute_device_type,
        accelerators=accelerators,
        samples=scene.cycles.samples,
        denoising=scene.cycles.use_denoising,
        max_bounces=scene.cycles.max_bounces,
        width=scene.render.resolution_x,
        height=scene.render.resolution_y,
        resolution_percentage=scene.render.resolution_percentage,
        view_transform=scene.view_settings.view_transform,
        look=scene.view_settings.look,
        exposure=scene.view_settings.exposure,
        transparent=scene.render.film_transparent,
        output_format=scene.render.image_settings.file_format,
        output_color_mode=scene.render.image_settings.color_mode,
    ), indent=2) + "\n")

    with np.load(a.bundle / "static.npz", allow_pickle=False) as d:
        materials = build_materials(static_meta, d)
    campaign.load_scene(a.bundle / "static.npz", materials)
    baked.bake_ground_cover(a.bundle, materials)

    dynamic_objs = []
    for entry in manifest["entries"]:
        name = entry["name"]
        t0 = time.monotonic()
        meta = campaign.load_dynamic(a.bundle / entry["scene"], materials, dynamic_objs)
        campaign.update_scene(scene, meta)
        out_png = (a.output / f"{name}.png").resolve()
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        elapsed = round(time.monotonic() - t0, 1)
        view_report = json.loads(report_path.read_text())
        view_report.update(
            name=name, scope=entry["scope"], layer=meta.get("layer"),
            exposure=scene.view_settings.exposure, render_seconds=elapsed,
            camera=meta["camera"],
        )
        out_png.with_suffix(".json").write_text(json.dumps(view_report, indent=2) + "\n")
        print(f"RENDERED {name} -> {out_png} ({elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
