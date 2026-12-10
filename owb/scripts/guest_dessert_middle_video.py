"""Render a guest-dessert middle-interface trace by replay (MuJoCo's offscreen renderer).

    MUJOCO_GL=egl PYTHONPATH=. python -m owb.scripts.guest_dessert_middle_video \
        --trace assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1 \
        --out videos/guest-dessert/middle/guest-dessert-middle-seed-1.mp4

The trace's common actions are replayed from reset through a GuestMiddleInterface on an env
built as the oracle's (no offscreen renderer at build time: with one the reset state differs);
the render context is attached after reset by guest_dessert_bench.attach_renderer, which leaves
the simulation untouched. The state digest is checked after every call, so the video shows
the recorded episode. The camera is the guest progress video's (the lemon follow camera in the
kitchen, a camera inside the room elsewhere), on robot0_agentview_center, which the interface
does not use; a frame every `--every` control steps. Writes the mp4 and a JSON with the
milestone times (control step, simulated seconds, video seconds).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from owb.bench.baselines.guest_dessert_interact import GuestMiddleInterface
from owb.scripts.guest_dessert_middle_oracle import digest, done_list, internal_action, make_env, read_rows, _flow
from owb.scripts.lemon_tart_reference import Recorder, VideoSink
from owb.tasks import guest_dessert_world as W
from owb.tasks.guest_dessert_bench import attach_renderer

STAGE_TITLES = dict(
    rooms="Find the living room, read the four name cards, back to the kitchen",
    recipe="Read the recipe card, put it away", tools="Tools out: knife, whisk, 4 saucepans, 4 tart pans, bowl",
    ingredients="Ingredients out; egg and sugar into each saucepan; blueberries in",
    cut="Cut the butters, lemons and strawberries", crusts="Four crusts: flour, sugar, butter; stir; tip",
    bake_crusts="First bake: four crusts", fillings="Fillings on the stove: butter, fruit; stir",
    off_stove="Saucepans off the stove", before_break="Before the break: put away, fridge, dishwasher",
    afternoon_out="Afternoon: out of the fridge", fill_tarts="Fill the four tarts",
    bake_tarts="Second bake: four tarts", saucepans="Saucepans washed and home",
    serve="Serve each guest the tart they asked for")


class GuestCamera(Recorder):
    """The guest progress video's camera: in the kitchen the lemon follow camera; in another
    room a camera inside it, on the far side of the robot from the room centre, looking at the
    robot."""

    def tick(self, driver):
        if driver.steps % self.every:
            return
        env = self.env
        base, hand = driver.base_pos(), driver.eef_pos()
        room = env.room_of(base[:2], getattr(self, "_room", "kitchen"))
        if room != getattr(self, "_room", None):
            self._room, self._reset = room, True
        if room == "kitchen":
            side = -1.0 if base[0] > 3.6 else 1.0
            want_pos = np.array([np.clip(base[0] + side * 1.25, 0.9, 5.0), np.clip(base[1] - 0.85, -2.7, -1.9), 2.1])
            want_look = np.array([0.5 * (base[0] + hand[0]), -0.55, 0.5 * (hand[2] + 0.95)])
            if base[1] < -2.6:  # at the front doorway: look down it from inside the kitchen
                want_pos = np.array([np.clip(base[0], 1.0, 4.6), -0.9, 2.1])
                want_look = np.array([base[0], base[1] - 0.6, 0.9])
        else:
            door = next(d for d, r in env.room_by_door.items() if r == room)
            x0, x1, y0, y1 = W.room_rect(door)
            centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1)])
            away = centre - base[:2]
            n = np.linalg.norm(away)
            away = away / n if n > 1e-6 else np.array([1.0, 0.0])
            p = base[:2] + 1.7 * away + 0.6 * np.array([-away[1], away[0]])
            p = np.array([np.clip(p[0], x0 + 0.3, x1 - 0.3), np.clip(p[1], y0 + 0.3, y1 - 0.3)])
            want_pos = np.array([p[0], p[1], 2.3])
            want_look = np.array([base[0], base[1], 0.75])
        if getattr(self, "_reset", True) or not hasattr(self, "_p"):
            self._p, self._l, self._reset = want_pos, want_look, False
        self._p = 0.92 * self._p + 0.08 * want_pos
        self._l = 0.85 * self._l + 0.15 * want_look
        self.aim(self._p, self._l, 62.0)
        super().tick(driver)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--every", type=int, default=6, help="a frame every N control steps (0.05 s each)")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    p.add_argument("--max-calls", type=int, default=None, help="a preview: stop after this many calls")
    a = p.parse_args()
    manifest = json.loads((a.trace / "manifest.json").read_text())
    rows = read_rows(a.trace)
    if a.max_calls:
        rows = rows[:a.max_calls]
    seed = manifest["seed"]
    total = len(_flow().MILESTONES)
    t0 = time.time()
    env = make_env(seed)
    if digest(env) != manifest["initial_digest"]:
        raise RuntimeError("initial state differs")
    attach_renderer(env)
    if digest(env) != manifest["initial_digest"]:
        raise RuntimeError("attaching the renderer changed the state")
    ui = GuestMiddleInterface(env)
    labels = {tid: ui.targets.kind(key) for key, tid in ui.targets.ids.items()}
    driver = ui.chef.d
    shim = SimpleNamespace(steps=0, latched=[], base_pos=driver.base_pos, eef_pos=driver.eef_pos)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sink = VideoSink(a.out, a.width, a.height, a.fps)
    cam = GuestCamera(env, every=a.every, width=a.width, height=a.height, sink=sink)
    speed = a.every * 0.05 * a.fps
    state = dict(call=0, decision=0)

    def status(_):
        last = shim.latched[-1] if shim.latched else "-"
        s = float(env.sim.data.time)
        return (f"milestones {len(shim.latched)}/{total} (latest: {last})   call {state['call']}   decision "
                f"{state['decision']}   {getattr(env, 'time_of_day', '')}   sim {int(s // 60)}:{int(s % 60):02d}"
                f"   middle interface, {speed:g}x")

    sink.status = status
    raw = env.step

    def stepped(action):
        out = raw(action)
        shim.steps += 1
        cam.tick(shim)
        return out

    env.step = stepped
    times = []
    done = []
    try:
        for row in rows:
            act = row["action"]
            state["call"] = row["call"]
            what = "drive" if act["command"] == "none" else f"{act['command']} {labels.get(act['target'], act['target'])}"
            sink.title = f"{STAGE_TITLES.get(row['stage'], row['stage'])}  |  {what}"
            before = set(done_list(env))
            for _ in range(row["executed"]):
                state["decision"] += 1
                env.decision_count = state["decision"]  # as the oracle and the bench count decisions
                ui.step(internal_action(act))
            if digest(env) != row["digest"]:
                raise RuntimeError(f"replay diverged at call {row['call']}")
            for m in done_list(env):
                if m not in before:
                    shim.latched.append(m)
                    times.append(dict(milestone=m, call=row["call"], decision=state["decision"],
                                      control_step=ui.control_steps, simulated_seconds=round(float(env.sim.data.time), 2),
                                      video_seconds=round(sink.frames / a.fps, 2)))
        done = done_list(env)
        sink.title = f"Done: {total}/{total} milestones" if len(done) == total else f"Stopped at {len(done)}/{total}"
        frame = cam.render()
        for _ in range(3 * a.fps):
            sink(frame, shim)
        sim_seconds = round(float(env.sim.data.time), 2)
    finally:
        sink.close()
        env.close()
    out = dict(seed=seed, trace=str(a.trace), video=str(a.out), width=a.width, height=a.height, fps=a.fps,
               frame_every_control_steps=a.every, speed=f"{speed:g}x simulated time", frames=sink.frames,
               video_seconds=round(sink.frames / a.fps, 1), calls=len(rows), decisions=state["decision"],
               control_steps=ui.control_steps, simulated_seconds=sim_seconds,
               digests_checked=len(rows), milestones=times, success=len(done) == total,
               bytes=a.out.stat().st_size, renderer="MuJoCo native offscreen renderer (EGL), attached after reset",
               wall_seconds=round(time.time() - t0, 1))
    (a.json or a.out.with_suffix(".json")).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("frames", "video_seconds", "bytes", "success", "wall_seconds")}), flush=True)


if __name__ == "__main__":
    main()
