"""Render a middle-interface trace by replay (MuJoCo's offscreen renderer).

    MUJOCO_GL=egl python -m owb.scripts.lemon_tart_middle_video \
        --trace assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-1 \
        --out videos/lemon-tart/middle/lemon-tart-middle-seed-1.mp4

The trace's common actions are replayed from reset through a MiddleInterface on an env built
as the oracle's, plus the offscreen renderer; the state digest is checked after every call,
so the video shows the recorded episode. A free camera follows the robot
(lemon_tart_reference.FollowCamera's, set back and higher, on robot0_agentview_center, which
the interface does not use); a frame every `--every` control steps. Writes the mp4 and a JSON with the milestone
times (control step, simulated seconds, video seconds).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import time

from owb.bench.baselines.lemon_tart_interact import MiddleInterface
from owb.scripts.lemon_tart_middle_oracle import digest, done_list, internal_action, make_env, read_rows
import numpy as np

from owb.scripts.lemon_tart_reference import Recorder, VideoSink
from owb.tasks import lemon_tart_flow as flow

STAGE_TITLES = dict(recipe="Read the recipe card, put it back", fetch="Tools and ingredients out",
                    cut="Cut the butter and the lemon", crust="Crust: flour, sugar, butter; stir; tip into the pan",
                    bake_crust="First bake: oven unlocked, knobs in order, knobs off",
                    curd="Curd in the saucepan: egg, sugar, lemon, butter; stir; tip",
                    bake_tart="Second bake", ingredients_home="Ingredients back home",
                    wash="Tools into the dishwasher", tools_home="Tools back home")


class WideCamera(Recorder):
    """FollowCamera's free camera, set further back and higher: the middle interface's arm
    stays tucked, so the view frames the counter ahead of the base rather than the hand."""

    def tick(self, driver):
        if driver.steps % self.every:
            return
        base = driver.base_pos()
        side = -1.0 if base[0] > 3.2 else 1.0
        want_pos = np.array([np.clip(base[0] + side * 0.9, 0.5, 4.8), -2.65, 2.35])
        want_look = np.array([base[0] - side * 0.15, -0.55, 0.95])
        if not hasattr(self, "_p"):
            self._p, self._l = want_pos, want_look
        self._p = 0.94 * self._p + 0.06 * want_pos
        self._l = 0.90 * self._l + 0.10 * want_look
        self.aim(self._p, self._l, 66.0)
        super().tick(driver)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--every", type=int, default=3, help="a frame every N control steps (0.05 s each)")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--width", type=int, default=960)
    p.add_argument("--height", type=int, default=540)
    a = p.parse_args()
    manifest = json.loads((a.trace / "manifest.json").read_text())
    rows = read_rows(a.trace)
    seed = manifest["seed"]
    t0 = time.time()
    env = make_env(seed, has_offscreen_renderer=True)
    if digest(env) != manifest["initial_digest"]:
        raise RuntimeError("initial state differs")
    ui = MiddleInterface(env)
    labels = {tid: ui.targets.kind(key) for key, tid in ui.targets.ids.items()}
    driver = ui.chef.d
    shim = SimpleNamespace(steps=0, latched=[], base_pos=driver.base_pos, eef_pos=driver.eef_pos)
    sink = VideoSink(a.out, a.width, a.height, a.fps)
    cam = WideCamera(env, every=a.every, width=a.width, height=a.height, sink=sink)
    speed = a.every * 0.05 * a.fps
    state = dict(call=0, decision=0)

    def status(_):
        last = shim.latched[-1] if shim.latched else "-"
        s = float(env.sim.data.time)
        return (f"milestones {len(shim.latched)}/21 (latest: {last})   call {state['call']}   decision "
                f"{state['decision']}   sim {int(s // 60)}:{int(s % 60):02d}   middle interface, {speed:g}x")

    sink.status = status
    raw = env.step

    def stepped(action):
        out = raw(action)
        shim.steps += 1
        cam.tick(shim)
        return out

    env.step = stepped
    times = []
    try:
        for row in rows:
            act = row["action"]
            state["call"] = row["call"]
            what = "drive" if act["command"] == "none" else f"{act['command']} {labels.get(act['target'], act['target'])}"
            sink.title = f"{STAGE_TITLES.get(row['stage'], row['stage'])}  |  {what}"
            before = set(done_list(env))
            for _ in range(row["executed"]):
                ui.step(internal_action(act))
                state["decision"] += 1
            if digest(env) != row["digest"]:
                raise RuntimeError(f"replay diverged at call {row['call']}")
            for m in done_list(env):
                if m not in before:
                    shim.latched.append(m)
                    times.append(dict(milestone=m, call=row["call"], decision=state["decision"],
                                      control_step=ui.control_steps, simulated_seconds=round(float(env.sim.data.time), 2),
                                      video_seconds=round(sink.frames / a.fps, 2)))
        done = done_list(env)
        sink.title = "Done: 21/21 milestones" if len(done) == len(flow.MILESTONES) else f"Stopped at {len(done)}/21"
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
               digests_checked=len(rows), milestones=times, success=len(done) == len(flow.MILESTONES),
               bytes=a.out.stat().st_size, renderer="MuJoCo native offscreen renderer (EGL)",
               wall_seconds=round(time.time() - t0, 1))
    (a.json or a.out.with_suffix(".json")).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("frames", "video_seconds", "bytes", "success", "wall_seconds")}), flush=True)


if __name__ == "__main__":
    main()
