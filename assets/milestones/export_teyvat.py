"""Export one Cycles scene per milestone from the verified Teyvat reference traces.

Each task's seed-7 full-scale trace (assets/evaluation/teyvat-campaign-v2) is
replayed with native actions only and checked step by step against its recorded
positions, events and state digests. At the action where a milestone fires, the
scene is captured with a presentation camera framed on the agent and the
milestone's entity. Only the camera and the presentation draw distance change;
the simulator state, state digest and every RNG are asserted unchanged.

Usage: python -B assets/milestones/export_teyvat.py OUT [--preview] [TASK ...]
``--preview`` writes the cheap soft-renderer framing check instead of NPZ scenes
(internal QA only, never published). After render_teyvat.slurm has rendered
OUT, ``--publish OUT`` stores WebP copies at the rendered size plus teyvat.json.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "assets/covers"))
from export import sha, state_fingerprint  # noqa: E402
from open_world_bench.campaign_env import TeyvatCampaignEnv, plain  # noqa: E402
from open_world_bench.campaign_world import WORLD_VERSION  # noqa: E402
from owb.render.scene_export import capture_scene  # noqa: E402

TRACES = ROOT / "assets/evaluation/teyvat-campaign-v2/full-seed7"
TASKS = dict(summit="frostfall-spire", cleansing="fivefold-cleansing")  # the tasks on the website
SOURCES = ["assets/milestones/export_teyvat.py", "assets/covers/export.py", "assets/covers/render.py",
           "owb/render/scene_export.py", "owb/render/blender_scene.py",
           "open_world_bench/campaign_world.py", "open_world_bench/campaign_env.py",
           "open_world_bench/campaign_tasks.py", "open_world_bench/render/assets.py",
           "open_world_bench/render/campaign_assets.py", "open_world_bench/render/soft_renderer.py",
           "open_world_bench/world.py"]


def rng_state(env):
    return pickle.dumps((env.rng.bit_generator.state, env.np_random.bit_generator.state,
                         env.world.rng.bit_generator.state, env.campaign.rng.bit_generator.state))


def focus_entity(events, milestone):
    """The entity the milestone is about, from the same action's event stream."""
    for event in events:
        if event.get("entity") and event["type"] in ("interact", "charged_ice_hit", "receiver_accepted", "defeat"):
            return event["entity"]
    return None


# Roofs are not colliders: (radius, band above ground) for the open-sided kinds.
ROOFS = dict(pavilion=(4.2, 3.3, 6.8), market_stall=(3.0, 2.6, 4.5))


def _blocked(env, eye, point):
    """True when terrain, a structure's collider or an open roof hides a point."""
    samples = eye + (point - eye) * np.linspace(0.03, 0.9, 60)[:, None]
    if np.any(samples[:, 1] < env.world.terrain.height_at(samples[:, 0], samples[:, 2]) - 0.05):
        return True
    if np.any(env.world.architecture.blocked(samples, margin=0.15)):
        return True
    for building in env.world.architecture.buildings:
        if building.kind in ROOFS:
            radius, low, high = ROOFS[building.kind]
            centre = np.asarray(building.pos, float)
            inside = np.hypot(samples[:, 0] - centre[0], samples[:, 2] - centre[2]) < radius
            if np.any(inside & (samples[:, 1] > centre[1] + low) & (samples[:, 1] < centre[1] + high)):
                return True
    return False


def framing(env, focus):
    """A raised three-quarter view showing the agent and the milestone entity.

    Candidate viewpoints orbit the pair; the first with a clear line of sight to
    both the agent and the entity is used. Presentation only.
    """
    char = np.asarray(env.char.pos, float)
    target = char if focus is None else np.asarray(focus, float)
    flat = target - char
    flat[1] = 0.0
    gap = float(np.linalg.norm(flat))
    if gap < 0.5:  # Entity at the agent: use the agent's heading.
        flat = np.array([np.sin(env.char.yaw), 0.0, np.cos(env.char.yaw)])
        gap = 0.0
    forward = flat / np.linalg.norm(flat)
    look = (char + target) / 2 + np.array([0.0, 1.3, 0.0])
    points = [char + np.array([0.0, 1.2, 0.0]), target + np.array([0.0, 0.8, 0.0])]
    # A close entity (pedestal, console) would hide behind the agent: look from the side.
    close = gap < 3.0
    back = 7.5 if close else 9.0 + 0.35 * gap
    turns = (70, -70, 110, -110, 40, -40, 150, -150) if close else (20, -20, 55, -55, 90, -90, 130, -130, 180)
    for distance, lift in ((back, 3.5 + 0.18 * back), (0.75 * back, 1.9), (0.55 * back, 1.2)):
        for turn in turns:
            angle = np.radians(turn)
            direction = forward * np.cos(angle) + np.array([forward[2], 0.0, -forward[0]]) * np.sin(angle)
            eye = look - direction * distance
            eye[1] = max(look[1] + lift, float(env.world.ground_pos(eye[0], eye[2])[1]) + 1.6)
            if not any(_blocked(env, eye, p) for p in points):
                return eye.astype(np.float32), look.astype(np.float32), True
    eye = look - forward * back + np.array([0.0, 3.5, 0.0])
    return eye.astype(np.float32), look.astype(np.float32), False


def action_of(row):
    action = dict(row["action"])
    for key in ("move", "look"):
        action[key] = np.asarray(action[key], np.float32)
    action["buttons"] = np.asarray(action["buttons"], np.int8)
    return action


def export_task(task, output, preview=False, width=1280, height=720):
    trace = TRACES / f"{task}-seed-7-forward"
    manifest = json.loads((trace / "manifest.json").read_text())
    rows = [json.loads(line) for line in (trace / "actions.jsonl").open()]
    records = []
    # The tiny observation buffer is never rendered; Cycles exports at full size.
    with TeyvatCampaignEnv(task, manifest["seed"], render_enabled=False, width=32, height=18,
                           geography_scale=manifest["geography_scale"], max_steps=manifest["max_steps"]) as env:
        env.reset(seed=manifest["seed"])
        assert env.state_digest() == manifest["initial_digest"], "initial state differs from the trace"
        for row in rows:
            milestones = [e["milestone"] for e in row["events"] if e["type"] == "milestone_complete"]
            entity = focus_entity(row["events"], milestones[0]) if milestones else None
            focus = np.asarray(env.world.get(entity).pos, float) if entity in env.world.entities else None
            pending = {}
            if focus is not None:
                # Pickups remove their entity on this action; keep the moment just before it.
                for milestone in milestones:
                    pending[milestone] = capture(env, task, milestone, row, entity, focus, output, preview,
                                                 width, height, "before", ".pre")
            _, reward, terminated, truncated, info = env.step(action_of(row))
            assert env.char.pos.tolist() == row["position_after"], f"position diverged at {row['step']}"
            assert plain(info["event_details"]) == row["events"], f"events diverged at {row['step']}"
            assert env.state_digest() == row["state_digest"], f"state diverged at {row['step']}"
            vanished = focus is not None and entity not in env.world.entities
            for milestone in milestones:
                name = f"{TASKS[task]}--{milestone}"
                suffix = ".png" if preview else ".npz"
                if vanished:
                    (output / f"{name}.pre{suffix}").rename(output / f"{name}{suffix}")
                    record = pending[milestone]
                    if not preview:
                        record["scene_sha256"] = sha(output / f"{name}{suffix}")
                    records.append(record)
                    continue
                if milestone in pending:
                    (output / f"{name}.pre{suffix}").unlink()
                records.append(capture(env, task, milestone, row, entity, focus, output, preview,
                                       width, height, "after"))
    assert [r["milestone"] for r in records] == [m["id"] for m in json.loads((trace / "summary.json").read_text())["milestone_order"]]
    return records


def capture(env, task, milestone, row, entity, focus, output, preview, width, height, when, tag=""):
    before, digest, rngs = state_fingerprint(env), env.state_digest(), rng_state(env)
    camera, render_cfg = env.cam, env.cfg.render
    eye, look, clear = framing(env, focus)
    name = f"{TASKS[task]}--{milestone}{tag}"
    try:
        env.cam = replace(camera, eye=eye, pivot=look)
        env.cfg.render = replace(render_cfg, prop_draw_distance=420, max_view_distance=1200)
        if preview:  # Cheap framing check with a detached soft renderer.
            from PIL import Image
            from open_world_bench.env import make_renderer
            renderer = make_renderer(replace(env.cfg.render, width=960, height=540), env.cfg.backend)
            frame = renderer.render(env.world, env.char, env.cam, fov_y=env.cfg.camera.fov_y)
            Image.fromarray(np.asarray(frame)[..., :3]).save(output / f"{name}.png")
        else:
            scene = capture_scene(env, width=width, height=height)
            scene.metadata["milestone"] = dict(task=task, milestone=milestone, action=row["step"],
                                               state=when, camera_only=True, world=WORLD_VERSION)
            scene.save(output / f"{name}.npz")
    finally:
        env.cam, env.cfg.render = camera, render_cfg
    assert state_fingerprint(env) == before, "export changed simulator state"
    assert env.state_digest() == digest and rng_state(env) == rngs, "export changed state or RNG"
    print(f"EXPORT {name} action={row['step']} {when} entity={entity} clear_view={clear}", flush=True)
    record = dict(task=task, site_task=TASKS[task], milestone=milestone, action=row["step"],
                  state=("immediately before the completing action (the item is picked up on it)"
                         if when == "before" else "immediately after the completing action"),
                  focus_entity=entity, clear_line_of_sight=clear, seed=7, world=WORLD_VERSION, geography_scale=env.geography_scale,
                  simulated_seconds=round(float(env.world.elapsed), 1), time_of_day=float(env.world.time_of_day),
                  camera=dict(eye=eye.round(2).tolist(), target=look.round(2).tolist()),
                  agent_position=env.char.pos.tolist(), state_digest=digest,
                  simulation_state_unchanged=True, simulation_rng_unchanged=True)
    if not preview:
        record["scene_sha256"] = sha(output / f"{name}.npz")
    return record


TITLES = {"frostfall-spire": "Frostfall Spire", "fivefold-cleansing": "Fivefold Cleansing"}


def publish(rendered):
    """Copy Cycles renders into assets/milestones as WebP, with their provenance."""
    from PIL import Image
    scenes = json.loads((rendered / "scenes.json").read_text())
    published = []
    for record in scenes["records"]:
        name = f"{record['site_task']}--{record['milestone']}"
        report = json.loads((rendered / f"{name}.json").read_text())
        assert report["engine"] == "CYCLES" and report["compute_device"] == "OPTIX"
        target = ROOT / "assets/milestones" / record["site_task"] / f"{record['milestone']}.webp"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.open(rendered / f"{name}.png").convert("RGB").save(target, "WEBP", quality=82, method=6)
        caption = (f"Current shared Teyvat island, {TITLES[record['site_task']]} reference trace "
                   f"(privileged controller, seed 7, full scale), action {record['action']:,}, {record['state']}. "
                   "Presentation camera only; simulator state and RNG unchanged.")
        renderer = (f"Blender {report['blender_version'].split()[0]} Cycles · OptiX GPU · {report['samples']} samples"
                    f"{' · denoised' if report['denoising'] else ''} · {report['width']} × {report['height']}")
        published.append(dict(record, image=str(target.relative_to(ROOT)), image_sha256=sha(target),
                              caption=caption, renderer=renderer,
                              render=dict((k, report[k]) for k in ("engine", "blender_version", "compute_device",
                                          "accelerators", "samples", "denoising", "max_bounces", "width", "height",
                                          "view_transform", "look", "exposure"))))
    (ROOT / "assets/milestones/teyvat.json").write_text(json.dumps(dict(
        method="Verified seed-7 full-scale traces replayed exactly; one Cycles still per milestone with a "
               "presentation-only camera. See assets/milestones/export_teyvat.py and render_teyvat.slurm.",
        records=published, source_sha256=scenes["source_sha256"], trace_sha256=scenes["trace_sha256"]),
        indent=2) + "\n")
    print(f"Published {len(published)} Teyvat milestone stills", flush=True)


def main():
    args = sys.argv[1:]
    if args[:1] == ["--publish"]:
        return publish(Path(args[1]))
    preview = "--preview" in args
    args = [a for a in args if a != "--preview"]
    output, tasks = Path(args[0]), args[1:] or list(TASKS)
    output.mkdir(parents=True, exist_ok=False)
    records = [r for task in tasks for r in export_task(task, output, preview)]
    sources = {p: sha(ROOT / p) for p in SOURCES}
    traces = {t: hashlib.sha256((TRACES / f"{t}-seed-7-forward/actions.jsonl").read_bytes()).hexdigest() for t in tasks}
    (output / "scenes.json").write_text(json.dumps(dict(records=records, source_sha256=sources,
                                                        trace_sha256=traces), indent=2) + "\n")
    print(f"EXPORTED {len(records)} milestone scenes; replay exact; simulator state and RNG preserved", flush=True)


if __name__ == "__main__":
    main()
