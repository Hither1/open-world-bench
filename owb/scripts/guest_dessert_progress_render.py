"""Progress video of the guest-dessert skill oracle: one continuous run from reset
on seed 1, rendered live, until the first skill that still fails (or --steps).

Runs the oracle module unchanged; it only adds an offscreen renderer and a
camera that follows the robot from room to room. Rendering moves a free camera
and does not touch the physics.

usage: MUJOCO_GL=egl PYTHONPATH=. python owb/scripts/guest_dessert_progress_render.py OUT.mp4 [oracle args...]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1])
ORACLE_ARGS = sys.argv[2:]

from owb.scripts import guest_dessert_skill_oracle as O
from owb.scripts import lemon_tart_reference as R
from owb.tasks import guest_dessert_world as W

FPS, EVERY, WIDTH, HEIGHT = 30, 4, 1280, 720
STATE = dict(env=None, sink=None, cam=None, skill="reset", count=0, latched=[], marks=[], skills=[], t0=time.time())


class GuestCamera(R.Recorder):
    """Kitchen: the lemon tart's follow camera. Other rooms: a camera inside that
    room, on the far side of the robot from the room centre's direction, looking at the hand."""

    def tick(self, driver):
        if driver.steps % self.every:
            return
        env = self.env
        base, hand = driver.base_pos(), driver.eef_pos()
        room = env.room_of(base[:2], getattr(self, "_room", "kitchen"))
        if room != getattr(self, "_room", None):
            self._room = room
            self._reset = True
        if room == "kitchen":
            side = -1.0 if base[0] > 3.6 else 1.0
            want_pos = np.array([np.clip(base[0] + side * 1.25, 0.9, 5.0), np.clip(base[1] - 0.85, -2.7, -1.9), 2.0])
            want_look = np.array([0.5 * (base[0] + hand[0]), -0.55, 0.5 * (hand[2] + 0.95)])
            if base[1] < -2.6:  # at the front doorway: look down the doorway from inside the kitchen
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
            want_look = np.array([0.5 * (base[0] + hand[0]), 0.5 * (base[1] + hand[1]), 0.5 * (hand[2] + 0.8)])
        if getattr(self, "_reset", True) or not hasattr(self, "_p"):
            self._p, self._l, self._reset = want_pos, want_look, False
        self._p = 0.92 * self._p + 0.08 * want_pos
        self._l = 0.85 * self._l + 0.15 * want_look
        self.aim(self._p, self._l, 62.0)
        super().tick(driver)


def status(driver):
    env = STATE["env"]
    done = [k for k, v in O.milestones(env).items() if v]
    for k in done:
        if k not in STATE["latched"]:
            STATE["latched"].append(k)
            STATE["marks"].append([round(STATE["sink"].frames / FPS, 2), int(driver.steps), k])
    s = driver.steps / 20.0
    last = STATE["latched"][-1] if STATE["latched"] else "-"
    return (f"milestones {len(done)}/30 (latest: {last})   step {driver.steps}   sim {int(s // 3600)}:"
            f"{int(s % 3600 // 60):02d}:{int(s % 60):02d}   {EVERY * FPS // 20}x   live oracle run from reset")


_init = R.Driver.__init__


def patched_init(self, env, recorder=None, verbose=True):
    _init(self, env, recorder, verbose)
    if STATE["cam"] is None:
        STATE["env"] = env
        sink = R.VideoSink(OUT, WIDTH, HEIGHT, FPS)
        sink.status = status
        sink.title = "Guest dessert, seed 1: reset"
        cam = GuestCamera(env, every=EVERY, width=WIDTH, height=HEIGHT, sink=sink)
        STATE.update(sink=sink, cam=cam)
    self.recorder = STATE["cam"]


R.Driver.__init__ = patched_init

_make_env = O.make_env
O.make_env = lambda seed, offscreen=False, horizon=O.HORIZON: _make_env(seed, offscreen=True, horizon=horizon)


def wrap_run(cls):
    _run = cls.run

    def run(self, action):
        by_id = self.targets.by_id
        tgt = by_id.get(action.get("target"))
        dst = by_id.get(action.get("destination")) if action.get("destination") else None
        name = lambda k: k[1] if isinstance(k, tuple) else str(k)
        STATE["count"] += 1
        label = f"{action['skill']} {name(tgt) if tgt else ''}" + (f" -> {name(dst)}" if dst else "")
        if STATE["sink"] is not None:
            STATE["sink"].title = f"Guest dessert, seed 1   skill call {STATE['count']}: {label}"
            STATE["skills"].append([round(STATE["sink"].frames / FPS, 2), label])
        return _run(self, action)

    cls.run = run


from owb.bench.baselines.guest_dessert_skills_full import GuestSkillsFull
wrap_run(GuestSkillsFull)

err = None
sys.argv = ["guest_dessert_skill_oracle"] + ORACLE_ARGS
try:
    O.main()
except SystemExit as e:
    err = f"exit {e.code}"
except Exception as e:  # keep the video of what ran
    err = f"{type(e).__name__}: {e}"
finally:
    sink, cam, env = STATE["sink"], STATE["cam"], STATE["env"]
    if sink is not None:
        done = [k for k, v in O.milestones(env).items() if v]
        sink.title = f"Guest dessert, seed 1: stopped after {STATE['count']} skill calls, {len(done)}/30 milestones"
        frame = cam.render()
        drv = type("D", (), {"steps": env.timestep if hasattr(env, "timestep") else 0, "latched": []})()
        for _ in range(FPS * 3):
            sink(frame, drv)
        sink.close()
        info = dict(task="guest_dessert", seed=1, video=str(OUT), frames=sink.frames, fps=FPS, every=EVERY,
                    speedup=EVERY * FPS / 20, video_seconds=round(sink.frames / FPS, 1), skill_calls=STATE["count"],
                    milestones_completed=len(done), milestones=STATE["marks"], skills=STATE["skills"],
                    stopped=err, oracle_args=ORACLE_ARGS, wall_seconds=round(time.time() - STATE["t0"], 1),
                    kind="live progress run from reset with the current development code (not a verified trace)")
        OUT.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")
        print(json.dumps({k: v for k, v in info.items() if k not in ("skills", "milestones")}), flush=True)
