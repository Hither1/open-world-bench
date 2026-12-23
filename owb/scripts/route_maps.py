"""Route-map stills for the Redpine Patrol and Rivetcliff Freight seed-7 reference traces.

Each map is painted from the reset world (owb.render.route_map) and the
recorded positions of a trace whose action log matches its manifest and its
replay verification. The world is reset and checked against the trace's initial
digest; it is never stepped. Output goes next to the trace:

  python -B -m owb.scripts.route_maps                  # all four
  python -B -m owb.scripts.route_maps wildlands-a skylands-b
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRACES = {
    "wildlands-a": ("wildlands", ROOT / "assets/demos/wildlands-reference/task-a-seed-7"),
    "wildlands-b": ("wildlands", ROOT / "assets/demos/wildlands-reference/task-b-seed-7"),
    "skylands-a": ("skylands", ROOT / "assets/demos/skylands-campaign/task-a-seed-7"),
    "skylands-b": ("skylands", ROOT / "assets/demos/skylands-campaign/task-b-seed-7"),
}
TITLES = {("wildlands", "a"): "Redpine Patrol · Task A", ("wildlands", "b"): "Redpine Patrol · Task B",
          ("skylands", "a"): "Rivetcliff Freight · Task A", ("skylands", "b"): "Rivetcliff Freight · Task B"}
SOURCES = ("owb/render/route_map.py", "owb/scripts/route_maps.py", "owb/sim/world_map.py")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reset_env(world, manifest):
    if world == "wildlands":
        from owb.env.wildlands_reference import WildlandsReferenceEnv as Env
    else:
        from owb.env.skylands_campaign import SkylandsCampaignEnv as Env
    env = Env(manifest["task"], manifest["seed"])
    env.reset(seed=manifest["seed"])
    if env.state_digest() != manifest["initial_digest"]:
        env.close()
        raise RuntimeError("the reset world differs from the one the trace was recorded in")
    return env


def route_map_for(world, directory):
    """``(RouteMap, manifest, rows)`` for a trace folder, after checking the log is the verified one."""
    from owb.render.route_map import RouteMap, voxel_layers
    directory = Path(directory)
    manifest = json.loads((directory / "reference-manifest.json").read_text())
    verification = json.loads((directory / "verification.json").read_text())
    digest = sha(directory / "actions.jsonl")
    if not (digest == manifest["actions_sha256"] == verification["actions_sha256"] and verification["success"]):
        raise RuntimeError(f"{directory}: action log, manifest and replay verification disagree")
    rows = [json.loads(line) for line in (directory / "actions.jsonl").open()]
    env = reset_env(world, manifest)
    try:
        layers, layer_of = voxel_layers(env)
        size = (env.world.size_x, env.world.size_z)
    finally:
        env.close()
    route = RouteMap(layers, size, rows, layer_of)
    expected = [m["id"] if isinstance(m, dict) else m for m in manifest["milestones"]]
    assert [m.id for m in route.milestones] == expected, "milestone order differs"
    return route, manifest, rows


def build(name):
    world, directory = TRACES[name]
    route, manifest, rows = route_map_for(world, directory)
    digest = manifest["actions_sha256"]
    layers = route.layers
    minutes = manifest["simulated_seconds"] / 60
    subtitle = (f"Seed-7 reference route · {manifest['required']} milestones · {len(rows):,} actions · "
                f"{minutes:.1f} simulated minutes")
    footer = ("Top-down map painted from the world's voxels (not a Cycles render) · positions from the "
              "replay-verified action log · north up")
    image = route.poster(TITLES[world, manifest["task"]], subtitle, footer)
    image.save(directory / "route-map.png", optimize=True)
    x0, z0, x1, z1 = route.bounds
    record = dict(kind="route map", world=world, task=manifest["task"], seed=manifest["seed"],
                  file="route-map.png", size=list(image.size), renderer="PIL top-down voxel map (diagnostic)",
                  trace="actions.jsonl", actions_sha256=digest, initial_digest=manifest["initial_digest"],
                  replay_verified=True, map_bounds_metres=[round(v, 2) for v in (x0, z0, x1, z1)],
                  layers=[l[0] for l in layers], layers_used=[layers[i][0] for i in route.layers_used()],
                  milestones=[dict(id=m.id, title=m.title, step=route.steps[m.index], layer=layers[m.layer][0],
                                   x=round(float(m.xz[0]), 2), z=round(float(m.xz[1]), 2)) for m in route.milestones],
                  sources={p: sha(ROOT / p) for p in SOURCES})
    (directory / "route-map.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"{name}: {directory / 'route-map.png'} {image.size}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="NAME", help=f"any of {', '.join(sorted(TRACES))} (default: all)")
    names = parser.parse_args().names or sorted(TRACES)
    unknown = sorted(set(names) - set(TRACES))
    if unknown:
        parser.error(f"unknown trace {', '.join(unknown)}")
    for name in names:
        build(name)


if __name__ == "__main__":
    main()
