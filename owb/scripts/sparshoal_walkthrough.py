"""Cycles walkthroughs of the verified Sparshoal Survey reference traces.

Each task's seed-7 full-scale trace under OWB_SURVEY_TRACES is
replayed with native actions only and checked action by action against its
recorded positions, events and state digests. Planned states are rendered in
Blender Cycles from the presentation-only ``chase`` view: the policy's orbit
camera with its boom shortened to 5 m (owb.render.scene_export.sparshoal_camera).
Exports are read-only; the state digest and every RNG are asserted unchanged.

  # Point to the campaign recorder output and use a fresh cache per revision.
  export OWB_SURVEY_TRACES=runs/sparshoal-full
  python -B -m owb.scripts.sparshoal_walkthrough render summit --chunk 0 4 --cache DIR
  python -B -m owb.scripts.sparshoal_walkthrough assemble summit --cache DIR --output DIR

tools/slurm/render_sparshoal_walkthrough.slurm runs the chunks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import textwrap
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRACES = Path(os.environ.get("OWB_SURVEY_TRACES", ROOT / "runs/sparshoal-full"))
TITLES = dict(summit="North Cap", cleansing="Sound the Gale", desert="Meridian Chart House")
SIZE = (1280, 720)
STRIDE, FPS = 5, 10          # one frame per simulated second, played at 10 fps: a 10x time-lapse
MILESTONE_HOLD, START_HOLD, END_HOLD = 1.5, 1.0, 2.5   # seconds of repeated real frames
ACTION_HOLD = 0.4            # an interact, attack, skill or burst gets its own frame, held this long
ACTION_BUTTONS = (2, 3, 5, 6)   # interact, attack, skill, burst in open_world_bench.env.PARTY_BUTTONS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trace_dir(task):
    return TRACES / f"{task}-seed-7-forward"


def load_trace(task):
    directory = trace_dir(task)
    manifest = json.loads((directory / "manifest.json").read_text())
    from open_world_bench.campaign_tasks import SUITE_VERSION
    if manifest["suite_version"] != SUITE_VERSION or manifest["geography_scale"] != 2:
        raise ValueError(f"Expected a full-scale {SUITE_VERSION} recording under OWB_SURVEY_TRACES")
    rows = [json.loads(line) for line in (directory / "actions.jsonl").open()]
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1)), "trace steps are not contiguous"
    return manifest, rows


def frame_plan(rows):
    """``{step: repeats}``; step 0 is the reset state. Holds repeat a real frame."""
    plan = {0: round(FPS * START_HOLD)}
    for row in rows:
        if any(e["type"] == "milestone_complete" for e in row["events"]):
            plan[row["step"]] = round(FPS * MILESTONE_HOLD)
        elif acting(row):
            plan[row["step"]] = round(FPS * ACTION_HOLD)     # the figure is drawn doing it (owb.render.pose)
        elif row["step"] % STRIDE == 0:
            plan[row["step"]] = 1
    plan[rows[-1]["step"]] = max(plan.get(rows[-1]["step"], 1), round(FPS * END_HOLD))
    return dict(sorted(plan.items()))


def acting(row):
    buttons = row["action"]["buttons"]
    return any(buttons[k] for k in ACTION_BUTTONS if k < len(buttons))


def chunk_steps(plan, index, count):
    steps = list(plan)
    return steps[index * len(steps) // count:(index + 1) * len(steps) // count]


def rng_state(env):
    return pickle.dumps((env.rng.bit_generator.state, env.np_random.bit_generator.state,
                         env.world.rng.bit_generator.state, env.campaign.rng.bit_generator.state))


def action_of(row):
    action = dict(row["action"])
    for key in ("move", "look"):
        action[key] = np.asarray(action[key], np.float32)
    action["buttons"] = np.asarray(action["buttons"], np.int8)
    return action


def render_chunk(task, index, count, cache, *, samples, threads):
    from open_world_bench.campaign_env import SparshoalCampaignEnv, plain
    from owb.render.cycles_batch import CyclesBatchRenderer
    from owb.render import pose
    from owb.render.scene_export import SPARSHOAL_CHASE_DISTANCE, sparshoal_camera

    manifest, rows = load_trace(task)
    plan = frame_plan(rows)
    frames = Path(cache) / task / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    mine = chunk_steps(plan, index, count)
    todo = {s for s in mine if not (frames / f"{s:05}.png").exists()}
    print(f"{task} chunk {index}/{count}: steps {mine[0]}-{mine[-1]}, {len(mine)} frames, {len(todo)} to render",
          flush=True)
    if not todo:
        return
    last = max(todo)
    renderer = CyclesBatchRenderer(width=SIZE[0], height=SIZE[1], samples=samples, threads=threads, view="chase")
    pending = None
    started = time.monotonic()

    def finish(item):
        ticket, meta = item
        from PIL import Image
        rgb = renderer.result(ticket)
        name = frames / f"{meta['step']:05}"
        Image.fromarray(rgb).save(f"{name}.partial.png")
        Path(f"{name}.json").write_text(json.dumps(meta) + "\n")
        os.replace(f"{name}.partial.png", f"{name}.png")   # the PNG marks the frame done
        timing = renderer.timings[-1]
        print(f"  step {meta['step']:5d}  build {timing['build_seconds']:.1f}s  "
              f"render {timing['render_seconds']:.1f}s", flush=True)

    with SparshoalCampaignEnv(task, manifest["seed"], render_enabled=False, width=32, height=18,
                           geography_scale=manifest["geography_scale"], max_steps=manifest["max_steps"]) as env:
        env.reset(seed=manifest["seed"])
        assert env.state_digest() == manifest["initial_digest"], "initial state differs from the trace"
        completed = []
        try:
            for step in range(0, last + 1):
                if step:
                    row = rows[step - 1]
                    info = env.step(action_of(row))[-1]
                    pose.note_sparshoal(env, row["action"]["buttons"])   # presentation only; not in the digest
                    assert env.char.pos.tolist() == row["position_after"], f"position diverged at {step}"
                    assert plain(info["event_details"]) == row["events"], f"events diverged at {step}"
                    assert env.state_digest() == row["state_digest"], f"state diverged at {step}"
                    completed += [e["milestone"] for e in row["events"] if e["type"] == "milestone_complete"]
                if step not in todo:
                    continue
                digest, rngs = env.state_digest(), rng_state(env)
                eye, target = sparshoal_camera(env, "chase")
                ticket = renderer.submit(env)
                assert env.state_digest() == digest and rng_state(env) == rngs, "export changed state or RNG"
                meta = dict(step=step, completed=list(completed), simulated_seconds=round(float(env.world.elapsed), 2),
                            time_of_day=round(float(env.world.time_of_day), 4), state_digest=digest,
                            agent_position=plain(env.char.pos),
                            camera=dict(view="chase", eye=np.round(eye, 3).tolist(), target=np.round(target, 3).tolist(),
                                        boom_metres=SPARSHOAL_CHASE_DISTANCE, policy_boom_metres=env.cfg.camera.distance,
                                        fov_y=env.cfg.camera.fov_y))
                if pending is not None:
                    finish(pending)
                pending = (ticket, meta)
            if pending is not None:
                finish(pending)
        finally:
            renderer.close()
    record = dict(task=task, chunk=index, chunks=count, steps=[mine[0], mine[-1]], rendered=len(todo),
                  renderer=renderer.metadata, wall_seconds=round(time.monotonic() - started, 1),
                  trace_actions_sha256=sha(trace_dir(task) / "actions.jsonl"))
    (Path(cache) / task / f"chunk-{index:02}-of-{count:02}.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{task} chunk {index}/{count} done in {record['wall_seconds']} s", flush=True)


def _font(size, bold=False):
    from PIL import ImageFont
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        import matplotlib
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)


MAP_WIDTH, MAP_MARGIN = 416, 62.0    # inset width in pixels; metres of sea kept around the island
SAND = (224, 198, 138)               # the Meridian flats's ground cover, as the Cycles scene dresses it


def _draw_star(pen, x, y, outer, inner, fill, outline):
    pts = []
    for k in range(8):
        a = k * np.pi / 4 - np.pi / 2
        r = outer if k % 2 == 0 else inner
        pts.append((x + np.cos(a) * r, y + np.sin(a) * r))
    pen.polygon(pts, fill=fill, outline=outline)


def route_map(manifest, rows=None):
    """coastal cartographic map of the three-region island, north up.

    Built from the same terrain surface as the policy's world map
    (open_world_bench.world_map.terrain_surface), enriched with presentation-only
    topographic contour lines, coastal bathymetry rings, camp road traces,
    waypoint/shrine sigils, Emberwick label, and a compass rose. Policy
    observations and the policy's own map are unchanged."""
    from PIL import Image, ImageDraw
    from open_world_bench.campaign_world import REGION_NAMES, REGIONS, TASKS, TOWN_NAME, sand_weight, shared_world
    from open_world_bench.world_map import terrain_surface
    scale = manifest["geography_scale"]
    world = shared_world(scale)
    terrain = world.terrain
    base, (x0, z0, x1, z1) = terrain_surface(terrain, world.props, world.architecture, resolution=2048)
    n = base.shape[0]
    axis = x0 + (np.arange(n) + 0.5) * (x1 - x0) / n
    gx, gz = np.meshgrid(axis, axis, indexing="ij")
    h = np.asarray(terrain.height_at(gx, gz), np.float32)
    sea = float(terrain.cfg.sea_level)
    land = h > sea
    snow = base.min(-1) > 200                      # the massif's snow reaches into the desert's blend band
    sand = (sand_weight(gx, gz, scale) * land * ~snow)[..., None] * 0.85
    arr = base.astype(np.float32)
    shade = arr.mean(-1, keepdims=True) / max(float(arr[land].mean()), 1.0)
    # Warm cartographic parchment-emerald tint in Sounding Bay, crisp glacial tint on snow, golden sand on the Meridian flats.
    arr = arr * (1 - sand) + np.asarray(SAND, np.float32) * np.clip(shade, 0.65, 1.25) * sand
    # Topographic elevation contour lines every 7 m on land.
    contour_step = 7.0
    level = np.floor(np.maximum(h - sea, 0.0) / contour_step)
    edge = np.zeros_like(land)
    edge[1:, :] |= level[1:, :] != level[:-1, :]
    edge[:, 1:] |= level[:, 1:] != level[:, :-1]
    contour = land & edge
    arr[contour & ~snow] *= 0.80
    arr[contour & snow] = arr[contour & snow] * 0.82 + np.array((155, 185, 220), np.float32) * 0.18
    # Coastal bathymetry & sea-chart ripple rings around the shoreline.
    depth = np.maximum(sea - h, 0.0)
    water = ~land
    sea_t = np.clip(depth / 9.5, 0.0, 1.0)[..., None]
    sea_rgb = np.array((124, 198, 212), np.float32) * (1 - sea_t) + np.array((40, 86, 126), np.float32) * sea_t
    chart_ring = water & (depth > 0.4) & (depth < 7.5) & (np.abs(((depth / 2.2) % 1.0) - 0.5) < 0.07)
    sea_rgb[chart_ring] = sea_rgb[chart_ring] * 0.84 + np.array((218, 236, 240), np.float32) * 0.16
    shore_foam = water & (depth < 0.65)
    sea_rgb[shore_foam] = np.array((236, 244, 240), np.float32)
    arr = np.where(water[..., None], sea_rgb, arr)
    # Crisp dark shoreline stroke where land meets water.
    coast_edge = np.zeros_like(land)
    coast_edge[1:, :] |= land[1:, :] != land[:-1, :]
    coast_edge[:, 1:] |= land[:, 1:] != land[:, :-1]
    arr[coast_edge] = np.array((56, 78, 86), np.float32)
    base = arr.clip(0, 255).astype(np.uint8)
    # Crop to the shore.
    ix, iz = np.nonzero(land.any(1))[0], np.nonzero(land.any(0))[0]
    pad = int(round(MAP_MARGIN / (x1 - x0) * n))
    box = [max(ix[0] - pad, 0), max(iz[0] - pad, 0), min(ix[-1] + pad, n), min(iz[-1] + pad, n)]
    size = (MAP_WIDTH, int(round(MAP_WIDTH * (box[3] - box[1]) / (box[2] - box[0]))))
    image = Image.fromarray(np.ascontiguousarray(base.transpose(1, 0, 2))).crop(box).resize(size, Image.LANCZOS)
    cell = (x1 - x0) / n

    def to_pixel(x, z):
        return (((x - x0) / cell - box[0]) / (box[2] - box[0]) * size[0],
                ((z - z0) / cell - box[1]) / (box[3] - box[1]) * size[1])

    pen = ImageDraw.Draw(image)
    # Draw winding camp roads cleanly on the map.
    for road in world.roads:
        pts = [to_pixel(p[0], p[1]) for p in road]
        if len(pts) > 1:
            pen.line(pts, fill=(120, 96, 68), width=3, joint="curve")
            pen.line(pts, fill=(230, 212, 168), width=1, joint="curve")
    # Building footprints as warm terracotta/slate dots.
    for building in world.buildings:
        q = to_pixel(building.pos[0], building.pos[2])
        pen.rectangle((q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2), fill=(166, 92, 68), outline=(48, 34, 28))
    # Regional camps / Teleport Waypoints as crisp cyan-gold four-point stars.
    for t in TASKS:
        sx, sz = world.regions[t].spawn
        q = to_pixel(sx, sz)
        _draw_star(pen, q[0], q[1], 5.5, 2.2, fill=(104, 224, 240), outline=(26, 48, 62))
    # Active task sites as luminous Sparshoal diamond sigils (final site larger gold star).
    sites = world.regions[manifest["task"]].sites
    site_fill = (128, 220, 250) if manifest["task"] == "summit" else (246, 210, 114)
    for idx, (_, (x, z)) in enumerate(sites):
        q = to_pixel(x, z)
        if idx == len(sites) - 1:
            _draw_star(pen, q[0], q[1], 7.0, 3.2, fill=(252, 222, 120), outline=(72, 46, 18))
        else:
            pen.polygon([(q[0], q[1] - 5.5), (q[0] + 4.5, q[1]), (q[0], q[1] + 5.5), (q[0] - 4.5, q[1])],
                        fill=site_fill, outline=(46, 36, 20))
    # Region headers and Emberwick town label.
    font = _font(13, True)
    small = _font(11, True)
    north = to_pixel(0, float(axis[iz[0]]))[1]
    for task in TASKS:
        name = REGION_NAMES[task].split()[0]        # Sounding, North, Meridian: the full names collide
        x = to_pixel(REGIONS[task][0] * scale, 0)[0] - pen.textlength(name, font=font) / 2
        pen.text((x, north + 12), name, font=font, fill=(252, 248, 234), stroke_width=2, stroke_fill=(24, 34, 42))
    if world.town is not None:
        tx, ty = to_pixel(world.town[0], world.town[1])
        tw = pen.textlength(TOWN_NAME, font=small)
        pen.text((tx - tw / 2, ty + 6), TOWN_NAME, font=small, fill=(252, 238, 198),
                 stroke_width=2, stroke_fill=(32, 26, 22))
    # Subtle cartographic compass rose in the top-right corner & inner gold hairline frame.
    cx, cy = size[0] - 20, 20
    _draw_star(pen, cx, cy, 8, 2.6, fill=(238, 214, 148), outline=(44, 38, 26))
    pen.text((cx - 4, cy - 19), "N", font=_font(10, True), fill=(246, 232, 188),
             stroke_width=1, stroke_fill=(24, 34, 42))
    pen.rectangle((2, 2, size[0] - 3, size[1] - 3), outline=(218, 192, 132), width=1)
    return image, to_pixel


class Captions:
    """A quiet Sparshoal-styled overlay: task and goal top-left, progress top-right,
    the cartographic route map bottom-right, provenance bottom."""

    def __init__(self, task, manifest, renderer, rows=None):
        self.map, self.trail = (route_map(manifest, rows) if rows else (None, None)), []
        self.task, self.manifest = task, manifest
        self.titles = {m["id"]: m["title"] for m in manifest["milestones"]}
        self.total = len(manifest["milestones"])
        self.fonts = {k: _font(k) for k in (14, 17)}
        self.bold = {k: _font(k, True) for k in (17, 24)}
        self.footer = (f"Blender Cycles {renderer['samples']} spp, {renderer['device']}  |  "
                       f"seed-7 reference trace, native actions, replay-verified  |  {STRIDE * 0.2 * FPS:g}x time-lapse, actions held")

    def _panel(self, image, box):
        from PIL import Image, ImageDraw
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        ImageDraw.Draw(layer).rounded_rectangle(box, 8, fill=(16, 24, 34, 168),
                                                outline=(216, 188, 128, 165), width=1)
        return Image.alpha_composite(image, layer)

    def __call__(self, rgb, meta, fresh):
        from PIL import Image, ImageDraw
        image = Image.fromarray(rgb).convert("RGBA")
        goal = textwrap.shorten(self.manifest["goal"], 70)
        width = max(ImageDraw.Draw(image).textlength(goal, font=self.fonts[17]), 260) + 36
        image = self._panel(image, (20, 18, 20 + width, 86))
        done = meta["completed"]
        status = f"Milestones {len(done)} / {self.total}"
        latest = ("Completed: " + self.titles[done[-1]]) if fresh else ""
        right = max(ImageDraw.Draw(image).textlength(t, font=f) for t, f in
                    ((status, self.bold[17]), (latest, self.fonts[17]))) + 36
        image = self._panel(image, (SIZE[0] - 20 - right, 18, SIZE[0] - 20, 86 if latest else 58))
        image = self._panel(image, (20, SIZE[1] - 44, SIZE[0] - 20, SIZE[1] - 16))
        if self.map[0] is not None:
            # Route walked so far and the character, over the island map.
            picture, to_pixel = self.map
            point = to_pixel(meta["agent_position"][0], meta["agent_position"][2])
            if not self.trail or self.trail[-1] != point:
                self.trail.append(point)
            wide, tall = picture.size
            left, top = SIZE[0] - 20 - wide - 12, SIZE[1] - 56 - tall - 12
            image = self._panel(image, (left, top, left + wide + 12, top + tall + 12))
            inset = picture.copy()
            pen = ImageDraw.Draw(inset)
            if len(self.trail) > 1:
                pen.line(self.trail, fill=(250, 240, 200), width=2, joint="curve")
            x, y = point
            pen.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(226, 84, 60), outline=(255, 255, 255), width=1)
            image.paste(inset, (left + 6, top + 6))
        draw = ImageDraw.Draw(image)
        draw.text((38, 26), TITLES[self.task], font=self.bold[24], fill=(247, 244, 230))
        draw.text((38, 58), goal, font=self.fonts[17], fill=(206, 222, 218))
        draw.text((SIZE[0] - 2 - right, 29), status, font=self.bold[17], fill=(232, 205, 140))
        if latest:
            draw.text((SIZE[0] - 2 - right, 56), latest, font=self.fonts[17], fill=(247, 244, 230))
        draw.text((36, SIZE[1] - 39), self.footer, font=self.fonts[14], fill=(190, 206, 204))
        return np.asarray(image.convert("RGB"))


def assemble(task, cache, output):
    from PIL import Image
    from owb.render.video import H264Writer
    manifest, rows = load_trace(task)
    plan = frame_plan(rows)
    frames = Path(cache) / task / "frames"
    missing = [s for s in plan if not (frames / f"{s:05}.png").exists()]
    assert not missing, f"{len(missing)} frames missing, first {missing[:5]}"
    chunks = [json.loads(p.read_text()) for p in sorted((Path(cache) / task).glob("chunk-*.json"))]
    assert chunks, "no chunk records"
    digest = sha(trace_dir(task) / "actions.jsonl")
    assert all(c["trace_actions_sha256"] == digest for c in chunks), "frames come from a different trace"
    renderer = {k: v for k, v in chunks[0]["renderer"].items() if k not in ("threads",)}
    assert all({k: v for k, v in c["renderer"].items() if k != "threads"} == renderer for c in chunks), \
        "chunks used different render settings"
    captions = Captions(task, manifest, renderer, rows)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    partial = output / "walkthrough.partial.mp4"
    partial.unlink(missing_ok=True)
    writer = H264Writer(partial, size=SIZE, fps=FPS)
    chapters, count, seen, poster = [], 0, 0, None
    try:
        for step, repeats in plan.items():
            meta = json.loads((frames / f"{step:05}.json").read_text())
            fresh = len(meta["completed"]) > seen
            if fresh:
                for milestone in meta["completed"][seen:]:
                    chapters.append(dict(milestone=milestone, title=captions.titles[milestone], action=step,
                                         simulated_seconds=meta["simulated_seconds"], video_seconds=count / FPS))
                seen = len(meta["completed"])
            with Image.open(frames / f"{step:05}.png") as image:
                rgb = np.asarray(image.convert("RGB"))
            if poster is None and fresh:
                poster = rgb
            frame = captions(rgb, meta, fresh)
            for _ in range(repeats):
                writer.append_data(frame)
                count += 1
    finally:
        writer.close()
    final = json.loads((frames / f"{list(plan)[-1]:05}.json").read_text())
    summary = json.loads((trace_dir(task) / "summary.json").read_text())
    assert final["state_digest"] == summary["final_digest"], "final state differs from the trace summary"
    assert [c["milestone"] for c in chapters] == [m["id"] for m in summary["milestone_order"]]
    os.replace(partial, output / "walkthrough.mp4")
    Image.fromarray(poster).save(output / "poster.webp", "WEBP", quality=86, method=6)
    record = dict(
        task=task, title=TITLES[task], goal=manifest["goal"], suite_version=manifest["suite_version"],
        seed=manifest["seed"], geography_scale=manifest["geography_scale"],
        trace=str(trace_dir(task).relative_to(ROOT)), trace_actions_sha256=digest,
        final_state_digest=final["state_digest"], replay_verified="position, events and state digest at every action",
        renderer=dict(engine="CYCLES", **renderer, resolution=list(SIZE), upscaled=False),
        camera=dict(view="chase", description="policy orbit camera direction and pivot, boom shortened "
                    f"from {final['camera']['policy_boom_metres']} m to {final['camera']['boom_metres']} m; "
                    "presentation only, policy observations unchanged",
                    boom_metres=final["camera"]["boom_metres"], fov_y=final["camera"]["fov_y"]),
        video=dict(file="walkthrough.mp4", fps=FPS, frames=count, seconds=count / FPS,
                   rendered_states=len(plan), action_stride=STRIDE, time_lapse=STRIDE * 0.2 * FPS,
                   holds_seconds=dict(start=START_HOLD, milestone=MILESTONE_HOLD, action=ACTION_HOLD, end=END_HOLD)),
        chapters=chapters, chunks=[{k: c[k] for k in ("chunk", "steps", "rendered", "wall_seconds")} for c in chunks],
        sources={p: sha(ROOT / p) for p in ("owb/scripts/sparshoal_walkthrough.py", "owb/render/scene_export.py",
                                            "owb/render/blender_scene.py", "owb/render/cycles_batch.py",
                                            "owb/render/blender_batch.py", "owb/render/pose.py",
                                            "open_world_bench/render/meshes.py", "open_world_bench/campaign_env.py",
                                            "open_world_bench/campaign_world.py", "open_world_bench/campaign_tasks.py")})
    (output / "walkthrough.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{output / 'walkthrough.mp4'}: {count} frames, {count / FPS:.1f} s, {len(chapters)} milestones", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    render = sub.add_parser("render")
    render.add_argument("task", choices=sorted(TITLES))
    render.add_argument("--chunk", nargs=2, type=int, metavar=("INDEX", "COUNT"), default=(0, 1))
    render.add_argument("--cache", type=Path, required=True)
    render.add_argument("--samples", type=int, default=64)
    render.add_argument("--threads", type=int, default=8)
    plan = sub.add_parser("plan")
    plan.add_argument("task", choices=sorted(TITLES))
    join = sub.add_parser("assemble")
    join.add_argument("task", choices=sorted(TITLES))
    join.add_argument("--cache", type=Path, required=True)
    join.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "render":
        index, count = args.chunk
        if not 0 <= index < count:
            parser.error("--chunk needs 0 <= INDEX < COUNT")
        render_chunk(args.task, index, count, args.cache, samples=args.samples, threads=args.threads)
    elif args.mode == "plan":
        frames = frame_plan(load_trace(args.task)[1])
        print(f"{args.task}: {len(frames)} rendered states, {sum(frames.values()) / FPS:.1f} s of video")
    else:
        assemble(args.task, args.cache, args.output)


if __name__ == "__main__":
    main()
