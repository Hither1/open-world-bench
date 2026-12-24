"""Recreate the README screenshots: python -m owb.scripts.screenshots.

Requires the video extra for PNG output. Both scenes use seed 7 and fixed
showcase viewpoints. Sparshoal Survey and Redpine Patrol use Blender Cycles by default.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from ..core.config import EnvConfig, RenderConfig
from ..env.redpine import RedpineEnv
from ..env.rivetcliff import RivetcliffEnv, default_config as rivetcliff_config
from ..render.presentation import PresentationRenderer, add_render_arguments


SEED = 7
WIDTH, HEIGHT = 960, 540


def capture_redpine(style="landscape", quality="high", view="overlook", **rendering):
    env = RedpineEnv(EnvConfig(
        obs_rgb=False,
        render_cfg=RenderConfig(width=WIDTH, height=HEIGHT, max_dist=200 if view == "overlook" else 112,
                                style=style, quality=quality, supersample=2 if quality == "high" else 1,
                                third_person=True, cam_distance=5, cam_pitch_offset=-0.16, hud=True),
    ))
    try:
        env.reset(seed=SEED)
        if view == "overlook":
            # Look inland from the southernmost generated survey tower.
            tower = max((landmark for landmark in env.landmarks if landmark.kind == "tower"),
                        key=lambda landmark: landmark.pos[2])
            env.agent.pos = np.array(tower.pos, dtype=np.float32)
            env.agent.yaw = float(np.arctan2(
                env.world.size_z / 2 - env.agent.pos[2],
                env.world.size_x / 2 - env.agent.pos[0],
            ))
            env.agent.pitch = -0.12
        elif view == "woodland":
            # A ground-level viewpoint in the generated forest; no scene edits.
            env.agent.pos = np.array((40.5, env.world.spawn_y(40, 157) + 0.01, 157.5), np.float32)
            env.agent.yaw, env.agent.pitch = 0.66, -0.02
            env.cfg.render_cfg.cam_distance = 4.5
            env.cfg.render_cfg.cam_pitch_offset = -0.07
        else:
            env.cfg.render_cfg.cam_pitch_offset = -0.10
        env.elements.climate.time = 0.38
        with PresentationRenderer(width=WIDTH, height=HEIGHT, **rendering) as renderer:
            return renderer.render(env)
    finally:
        env.close()


def capture_sparshoal(**rendering):
    from open_world_bench.campaign_env import SparshoalCampaignEnv
    env = SparshoalCampaignEnv("summit", SEED, width=64, height=36)
    try:
        env.reset(seed=SEED)
        # The summit expedition camp on the shared island, looking north up the massif.
        env.char.yaw = 0.0
        env.cam = env.camera_rig.reset(env.char, yaw=env.char.yaw)
        with PresentationRenderer(width=WIDTH, height=HEIGHT, **rendering) as renderer:
            return renderer.render(env)
    finally:
        env.close()


def capture_rivetcliff(layer="sky", quality="balanced"):
    cfg = rivetcliff_config()
    cfg.obs_rgb = False
    cfg.render_cfg = RenderConfig(width=WIDTH, height=HEIGHT, max_dist=150,
                                  third_person=True, cam_distance=5, cam_pitch_offset=-0.10, hud=True,
                                  quality=quality)
    with RivetcliffEnv(cfg) as env:
        env.reset(seed=SEED)
        edge, sky, z, _ = env.world.meta["bridge"]
        surface = env.world.meta["layer_heights"][1]
        if layer == "sky":
            env.agent.pos = np.array((edge - 5.5, sky + 1.01, z + 0.5), np.float32)
            env.agent.yaw, env.agent.pitch = 0.0, -0.10
        elif layer == "surface":
            env.agent.pos = np.array((8.5, surface + 1.01, env.world.size_z - 9.5), np.float32)
            env.agent.yaw = float(np.arctan2(z + 0.5 - env.agent.pos[2], edge + 8 - env.agent.pos[0]))
            env.agent.pitch = 0.48
        else:
            env.agent.pos = np.array((6.5, 4.01, z + 8.5), np.float32)
            env.agent.yaw, env.agent.pitch = -0.5, 0.05
        env.elements.climate.time = 0.38
        env._frame = None
        return env.render()


def main():
    global WIDTH, HEIGHT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("assets/screenshots"))
    parser.add_argument("--environment", choices=("all", "redpine", "sparshoal", "rivetcliff"), default="all")
    parser.add_argument("--rivetcliff-layer", choices=("sky", "surface", "depths"), default="sky")
    parser.add_argument("--redpine-view", choices=("overlook", "camp", "woodland"), default="overlook")
    parser.add_argument("--quality", choices=("fast", "balanced", "high"), default="high",
                        help="Redpine Patrol presentation tier; high uses 2x supersampling")
    parser.add_argument("--size", type=int, nargs=2, default=(WIDTH, HEIGHT), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--rivetcliff-quality", choices=("fast", "balanced", "high"), default="balanced")
    parser.add_argument("--compare-redpine", action="store_true", help="also capture the voxel backend from the same camera")
    add_render_arguments(parser)
    args = parser.parse_args()
    if min(*args.size, args.samples, args.threads) <= 0:
        parser.error("image dimensions must be positive")
    WIDTH, HEIGHT = args.size
    rendering=dict(backend=args.renderer,blender=args.blender,samples=args.samples,threads=args.threads)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, capture in (("redpine", lambda: capture_redpine(quality=args.quality, view=args.redpine_view, **rendering)), ("sparshoal", lambda: capture_sparshoal(**rendering)),
                          ("rivetcliff", lambda: capture_rivetcliff(args.rivetcliff_layer, args.rivetcliff_quality))):
        if args.environment not in ("all", name):
            continue
        suffix = f"-{args.rivetcliff_layer}" if name == "rivetcliff" and args.rivetcliff_layer != "sky" else ""
        if name == "redpine" and args.redpine_view != "overlook":
            suffix = f"-{args.redpine_view}"
        path = args.output_dir / f"{name}{suffix}.png"
        iio.imwrite(path, capture())
        print(f"Saved {path} ({WIDTH} x {HEIGHT}, seed {SEED})", flush=True)
    if args.compare_redpine:
        suffix = f"-{args.redpine_view}" if args.redpine_view != "overlook" else ""
        path = args.output_dir / f"redpine{suffix}-voxel.png"
        iio.imwrite(path, capture_redpine(style="voxel", quality=args.quality, view=args.redpine_view, backend="cpu"))
        print(f"Saved {path} (same seed, camera, time, and HUD)", flush=True)


if __name__ == "__main__":
    main()
