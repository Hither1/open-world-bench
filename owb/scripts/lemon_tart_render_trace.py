"""Replay a lemon-tart reference trace and render it to mp4.

The video is made only from the logged native actions. After every skill row the
state digest and the milestones are checked against the recording, so the video
shows exactly the verified run (rendering only moves a free camera).

usage: MUJOCO_GL=egl PYTHONPATH=. python owb/scripts/lemon_tart_render_trace.py TRACE_DIR OUT.mp4 [--every 4] [--fps 30]
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

from owb.scripts.lemon_tart_skill_oracle import make_env, digest
from owb.scripts.lemon_tart_model import milestones
from owb.scripts.lemon_tart_reference import Driver, FollowCamera, VideoSink

p = argparse.ArgumentParser()
p.add_argument("trace")
p.add_argument("out")
p.add_argument("--every", type=int, default=4)
p.add_argument("--fps", type=int, default=30)
p.add_argument("--width", type=int, default=1280)
p.add_argument("--height", type=int, default=720)
p.add_argument("--max-rows", type=int, default=None)
args = p.parse_args()

trace = Path(args.trace)
manifest = json.loads((trace / "manifest.json").read_text())
summary = json.loads((trace / "summary.json").read_text())
seed = manifest["seed"]
env = make_env(seed, offscreen=True, horizon=manifest["environment_horizon"])
d0 = digest(env)
assert d0 == manifest["initial_digest"], "initial state differs"


class Shim:
    """What FollowCamera and VideoSink read from a driver."""

    def __init__(self, env):
        self.steps = 0
        self.latched = []
        drv = Driver(env, verbose=False)
        assert digest(env) == d0, "Driver() changed the state"
        self._drv = drv

    def base_pos(self):
        return self._drv.base_pos()

    def eef_pos(self):
        return self._drv.eef_pos()


shim = Shim(env)
cam = FollowCamera(env, every=args.every, width=args.width, height=args.height)
sink = VideoSink(args.out, args.width, args.height, args.fps)
cam.sink = sink
speed = args.every * args.fps / 20.0
rows = [json.loads(l) for l in gzip.open(trace / "actions.jsonl.gz", "rt")]
N_ALL = rows[-1]["i"] + 1
if args.max_rows:
    rows = rows[:args.max_rows]
n = len(rows)
order = list(manifest.get("knob_order") or [])
cur = {"row": None}


def status(drv):
    s = drv.steps / 20.0
    last = drv.latched[-1] if drv.latched else "-"
    return (f"milestones {len(drv.latched)}/21 (latest: {last})   step {drv.steps}   "
            f"sim {int(s // 60)}:{int(s % 60):02d}   {speed:.0f}x   replay of the recorded actions")


def title(row):
    tgt = row.get("target")
    tgt = "/".join(map(str, tgt)) if isinstance(tgt, (list, tuple)) else (tgt or "")
    dst = row.get("destination")
    dst = "/".join(map(str, dst)) if isinstance(dst, (list, tuple)) else dst
    retry = f" (retry {row['retry']})" if row.get("retry") else ""
    return (f"Lemon tart, seed {seed}   skill {row['i'] + 1}/{N_ALL}: {row['skill']} {tgt}"
            + (f" -> {dst}" if dst else "") + retry)


sink.status = status
t0 = time.time()
steps = 0
marks = []   # (video second, control step, milestone)
skills = []  # (video second, label)
for k, row in enumerate(rows):
    sink.title = title(row)
    skills.append([round(sink.frames / args.fps, 2), title(row).split("   ", 1)[1]])
    for native in row["native"]:
        env.step(np.array(native, dtype=np.float64))
        steps += 1
        shim.steps = steps
        cam.tick(shim)
    if steps != row["control_step"]:
        sys.exit(f"row {k}: control step {steps} vs {row['control_step']}")
    if digest(env) != row["digest"]:
        sys.exit(f"replay diverged at row {k} (skill {row['i']}), step {steps}")
    done = [m for m, v in milestones(env).items() if v]
    for m in done:
        if m not in shim.latched:
            shim.latched.append(m)
            marks.append([round(sink.frames / args.fps, 2), steps, m])
    if sorted(done) != sorted(row["milestones"]):
        sys.exit(f"milestones differ after row {k}")
    if k % 10 == 0:
        print(f"row {k}/{n} step {steps} milestones {len(done)} wall {time.time() - t0:.0f}s", flush=True)

final = milestones(env)
if not args.max_rows:
    assert digest(env) == summary["final_digest"], "final digest differs"
sink.title = f"Lemon tart, seed {seed}: done, {sum(final.values())}/21 milestones, success {all(final.values())}"
frame = cam.render()
for _ in range(args.fps * 3):
    sink(frame, shim)
sink.close()
info = dict(seed=seed, trace=str(trace), video=str(args.out), frames=sink.frames, fps=args.fps,
            every=args.every, speedup=speed, control_steps=steps, rows=n,
            milestones_completed=sum(final.values()), success=all(final.values()),
            digests_checked=True, knob_order=order, code_commit=manifest["code_commit"],
            final_digest=digest(env), wall_seconds=round(time.time() - t0, 1),
            video_seconds=round(sink.frames / args.fps, 1), milestones=marks, skills=skills,
            evaluator=json.loads(json.dumps({k: env.evaluator_state().get(k) for k in ("knob_memory", "wrong_opens", "opens_during_restore")}, default=str)))
Path(args.out).with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps(info))
env.close()
