"""Render a guest-dessert reference trace to a video, from its action log alone (spec, plan
row 6: the video comes from the replay, never from the oracle run).

    MUJOCO_GL=egl PYTHONPATH=. python -m owb.scripts.guest_dessert_trace_video \
        assets/evaluation/guest-dessert-v1/skill-oracle-seed-1 runs/trace/seed1.mp4

A fresh environment (offscreen renderer on) replays every logged 12-D native action. Every
`--every` control steps it draws two of the robot's cameras side by side, with the skill being
run, the milestones so far and the time of day written on the frame. The state digest is
checked after every row of the log, as `--verify` does, so a video is only written for a
replay that stays on the recorded trajectory.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from owb.scripts.lemon_tart_skill_oracle import ACTIONS, digest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", help="directory with manifest.json and actions.jsonl.gz")
    p.add_argument("out", help="the .mp4 to write")
    p.add_argument("--every", type=int, default=10, help="draw a frame every this many control steps")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--size", type=int, default=384, help="pixels per camera view (square)")
    p.add_argument("--cameras", default="robot0_agentview_left,robot0_eye_in_hand")
    p.add_argument("--max-rows", type=int, default=None, help="stop after this many log rows (a preview)")
    p.add_argument("--start-row", type=int, default=0, help="draw frames only from this log row on (all rows are replayed)")
    p.add_argument("--follow", action="store_true", help="render a trace while it is being recorded (as --verify --follow)")
    p.add_argument("--chain", action="store_true",
                   help="render a trace recorded segment by segment while it is recorded, from the first segment's "
                        "directory on through each one's NEXT (as --verify --chain)")
    p.add_argument("--replay-from", default=None,
                   help="an exact (version 3) checkpoint the recorder saved at the end of a row of this trace: "
                        "start there instead of replaying the rows before it (no frames for them; the frames after "
                        "are those a render from reset draws, so the two can be joined)")
    args = p.parse_args()

    import cv2
    import imageio.v2 as imageio
    import contextlib

    from owb.scripts.guest_dessert_skill_oracle import ChainRows, follow_rows, make_env

    trace = Path(args.trace)
    manifest = json.loads((trace / "manifest.json").read_text())
    # built as recorded (no offscreen renderer: with it the reset state differs); a separate
    # MuJoCo renderer draws from the same model and data
    env = make_env(manifest["seed"], offscreen=bool(manifest["environment"].get("has_offscreen_renderer")),
                   horizon=manifest["environment_horizon"])
    if digest(env) != manifest["initial_digest"]:
        raise SystemExit("the initial state differs from the trace's: not the recorded build")
    import mujoco
    model, data = env.sim.model._model, env.sim.data._data
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), args.size)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), args.size)
    renderer = mujoco.Renderer(model, args.size, args.size)
    cams = args.cameras.split(",")
    writer = imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=7, macro_block_size=8)
    steps = frames = rows = 0
    skip = 0
    if args.replay_from:
        from owb.bench.baselines.guest_dessert_skills_full import GuestSkillsFull
        from owb.scripts import guest_dessert_checkpoint as ckpt

        snap = ckpt.load(args.replay_from, env, GuestSkillsFull(env))
        extra = snap.get("extra") or {}
        skip, steps = int(extra["rows"]), int(extra["steps"])
        if digest(env) != extra["digest"]:
            raise SystemExit("the checkpoint's state is not the digest it was saved with")

    def frame(label):
        views = []
        for c in cams:
            renderer.update_scene(data, camera=c)
            views.append(np.ascontiguousarray(renderer.render()))
        img = np.concatenate(views, axis=1)
        bar = np.zeros((44, img.shape[1], 3), np.uint8)
        done = sum(1 for v in env.evaluator_state()["milestones"].values() if v)
        text = f"{label}   milestones {done}/30   {getattr(env, 'time_of_day', '')}   step {steps}"
        cv2.putText(bar, text[:110], (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        writer.append_data(np.concatenate([bar, img], axis=0))

    try:
        if args.chain:
            src = ChainRows(trace)
        else:
            src = follow_rows(trace) if args.follow else gzip.open(trace / ACTIONS, "rt")
        with contextlib.closing(src) as f:
            for line in f:
                row = line if args.chain else json.loads(line)
                if rows < skip:  # before the checkpoint: its state is the end of row `skip`
                    rows += 1
                    if rows == skip and row["digest"] != extra["digest"]:
                        raise SystemExit(f"the checkpoint is not the state after row {skip} of the trace")
                    continue
                label = f"{row['i']}: {row['skill']}({row['target'][1]}" + (f", {row['destination'][1]})" if row.get("destination") else ")")
                for native in row["native"]:
                    env.step(np.array(native, dtype=np.float64))
                    steps += 1
                    if steps % args.every == 0 and rows >= args.start_row:
                        frame(label)
                        frames += 1
                rows += 1
                if digest(env) != row["digest"]:
                    raise SystemExit(f"replay diverged after row {rows} (skill {row['i']}): no video")
                if args.max_rows and rows >= args.max_rows:
                    break
        if args.chain and not args.max_rows:
            src.check_final()  # every row of the last segment's action log was drawn
            trace = src.directory
        for _ in range(args.fps):  # a second on the final state
            frame("end")
            frames += 1
    finally:
        writer.close()
        env.close()
    print(json.dumps(dict(out=args.out, trace=str(trace), rows=rows, control_steps=steps, frames=frames,
                          seconds=round(frames / args.fps, 1))), flush=True)


if __name__ == "__main__":
    main()
