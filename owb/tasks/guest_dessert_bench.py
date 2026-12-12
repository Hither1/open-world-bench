"""The 30-milestone guest dessert behind the common OWB interface.

`owb.make_env("mobile_manipulation/guest-dessert-v1")` wraps this class in a
BenchmarkEnv through `owb.bench.framework.GuestDessertAdapter`, exactly as the
lemon tart is wrapped (`owb/tasks/lemon_tart_bench.py`, which this class
extends): the same schema 5 `robot` control (the PandaOmron's native 12-D
float64 action, ROBOT_ACTION_LAYOUT), the same `robot_state`, the same
decision timing (`action_repeat` control steps of 0.05 s per decision) and
the same feedback phrases (`lemon_tart_model.Senses`).

What the agent gets each decision:
- `rgb`: one camera (default robot0_agentview_center), the right way up;
- `instruction`: the task text, then the guest dessert's text channels
  (docs/guest-dessert-task.md, Observation): the recipe card while it is
  legible, the held name card while it can be read, the room the base is in
  and the time of day; with the `door_control` matched control, also the door
  plaque's text while the base is within 1 m of one;
- `robot_state`: ROBOT_STATE_NAMES;
- `info["feedback"]`: what the robot felt or heard during the decision;
  `info["name_card"]`, `info["recipe_card"]`, `info["room"]`,
  `info["time_of_day"]`: the text channels on their own; `info["session_break"]`
  on the decision in which the break happened, with `session_break=True` only:
  that decision is then truncated (the first session ends there).

`info["milestones"]` is the public 30-milestone state the common interface
scores from. Homes, guest orders, the door mapping, the knob order and object
poses are never in the observation; `evaluator_state()` has them and every
evaluator-only score, and `memory_report()` the memory probes in the shared
summary format (docs/working-memory-probes.md).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass

import numpy as np

from ..bench.tasks import GUEST_DESSERT_NATIVE_BUDGET
from .lemon_tart_bench import ACTION_DIM, CONTROL_DT, LemonTartBenchEnv, LemonTartConfig

# The verified skill oracle needs 211,156 control steps (seed 1): robosuite's own horizon is far
# above twice that; the common interface's max_steps ends the episode.
HORIZON = 1_000_000
# The native 12-D interface's episode budget in 0.2 s decisions (2x the verified skill oracle's
# 52,789, owb/bench/tasks.GUEST_DESSERT_NATIVE_BUDGET); the middle interface's is the task's
# own (owb/bench/tasks.py, 2x the middle oracle).
NATIVE_MAX_STEPS = GUEST_DESSERT_NATIVE_BUDGET
TEXT_CHANNELS = ("recipe_card", "name_card", "room", "time_of_day")


@dataclass
class GuestDessertConfig(LemonTartConfig):
    seed: int = 7
    # Matched controls (spec, "Matched controls"): diagnostic only, never in a scored run.
    seat_control: bool = False
    order_control: bool = False
    count_control: bool = False
    door_control: bool = False
    # End the session at the break: that decision is truncated, with info["session_break"].
    session_break: bool = False
    # The agent's declared recent-context window, for fruit_counts.wm_valid (evaluator only):
    # limits by unit, e.g. {"decisions": 4096} or {"seconds": 600}; a bare number is decisions.
    wm_window: dict[str, float] | None = None
    # "middle" (default; docs/guest-middle-interface.md): model-driven base, rule-resolved
    # interactions on target ids, as the lemon tart's; "native": the PandaOmron's 12-D action.
    interface: str = "middle"

    @property
    def task_max_steps(self):
        """The episode budget make_env uses when none is given: None means the task's own (the
        middle interface's, owb/bench/tasks.py); the native interface keeps NATIVE_MAX_STEPS."""
        return NATIVE_MAX_STEPS if self.interface == "native" else None

    def __post_init__(self):
        from .guest_dessert_flow import window_limits

        self.wm_window = window_limits(self.wm_window)


def native_kwargs(cfg: GuestDessertConfig) -> dict:
    """GuestDessert's own flags (everything else is the construction of the reference traces)."""
    return dict(knob_control=cfg.knob_control, seat_control=cfg.seat_control, order_control=cfg.order_control,
                count_control=cfg.count_control, door_control=cfg.door_control, session_break=cfg.session_break,
                wm_window=cfg.wm_window)


class GuestDessertBenchEnv(LemonTartBenchEnv):
    def __init__(self, cfg: GuestDessertConfig | None = None):
        super().__init__(cfg or GuestDessertConfig())
        self.decisions = 0

    # ---- construction ----
    def _build(self, seed):
        from .guest_dessert_env import GuestDessert

        if self.env is not None:
            self.env.close()
        c = self.cfg
        # Exactly the skill oracle's construction (guest_dessert_skill_oracle.make_env), so a reference
        # trace's actions replay here and its bank restores here. The offscreen renderer changes the
        # reset state (robosuite's render context runs an mj_forward while the scene is being reset;
        # seed 1: b1486f... without, b3546f... with), so it is on at construction only when the bank's
        # trace was recorded with it (checkpoints.json `has_offscreen_renderer`); otherwise the camera's
        # renderer is attached after reset (attach_renderer, which changes nothing in the simulation).
        self.offscreen_at_build = self._bank_offscreen()
        self.env = GuestDessert(has_renderer=False, has_offscreen_renderer=self.offscreen_at_build,
                                use_camera_obs=False, seed=seed, horizon=HORIZON, renderer="mujoco",
                                **native_kwargs(c))
        self.seed = seed

    def _bank_offscreen(self):
        """The bank's trace construction: has_offscreen_renderer from its checkpoints.json (False,
        the oracle's default and the --no-offscreen reference trace's, without a bank)."""
        bank = self.cfg.checkpoint_bank
        if not bank:
            return False
        from pathlib import Path

        from ..scripts.guest_dessert_checkpoints import INDEX, load_index

        if not (Path(bank) / INDEX).exists():
            raise FileNotFoundError(f"{bank} has no {INDEX}: index the verified trace first "
                                    "(python -m owb.scripts.guest_dessert_checkpoints index DIR)")
        return bool(load_index(bank).get("has_offscreen_renderer", True))

    def reset(self, *, seed=None, options=None):
        self.decisions = 0  # (a middle checkpoint's replayed calls count from here)
        obs, info = super().reset(seed=seed, options=options)
        # the agent's decisions, for the tracker's delays in decisions (as the model runner counts
        # them: events in decision n carry n; the reset and a skill checkpoint's prefix are decision
        # 0 / None). A middle checkpoint start goes on with its trace's count, as the middle
        # interface's own counters do, so the delays are the uninterrupted run's.
        self.decisions = int((self.checkpoint or {}).get("decisions") or 0)
        self.env.decision_count = self.decisions
        self.info.update(self._text_info())
        info.update(self._text_info())
        return obs, info

    def _start_from_checkpoint(self):
        from ..scripts.guest_dessert_checkpoints import restore

        if not self.cfg.checkpoint_bank:
            raise ValueError("start_milestones needs checkpoint_bank (a verified trace directory)")
        entry = restore(self.env, self.cfg.checkpoint_bank, int(self.cfg.start_milestones))  # no camera yet
        self.checkpoint = dict(bank=str(self.cfg.checkpoint_bank), milestones=entry["milestones"],
                               milestone=entry["milestone"], actions=entry["actions"], digest=entry["digest"],
                               restored_by=entry.get("restored_by", "replay"))
        return self.env._get_observations(force_update=True)

    def _middle_class(self):
        from ..bench.baselines.guest_dessert_interact import GuestMiddleInterface

        return GuestMiddleInterface

    @contextlib.contextmanager
    def _camera_off(self):
        """No camera image while a middle checkpoint's calls are replayed (the guest renders its
        camera itself, in _observation, not through a robosuite observable)."""
        self._no_camera = True
        try:
            yield
        finally:
            self._no_camera = False

    # ---- acting ----
    def step(self, action):
        if self.env is None:
            raise RuntimeError("call reset() first")
        if self.middle is not None:
            return self._step_middle(action)
        action = np.asarray(action, np.float64)
        if action.shape != (ACTION_DIM,):
            raise ValueError(f"the PandaOmron action is {ACTION_DIM}-D; got shape {action.shape}")
        action = np.clip(action, -1.0, 1.0)
        self._grip.command(1.0 if action[10] > 0 else -1.0)
        before = self._base()
        self.decisions += 1
        self.env.decision_count = self.decisions
        reward, done, steps, raw, native, broke = 0.0, False, 0, None, {}, False
        for _ in range(self.cfg.action_repeat):
            # a fresh copy each control step: robosuite rotates the base command in place
            raw, r, done, native = self.env.step(action.copy())
            reward += float(r)
            steps += 1
            broke = broke or bool(native.get("session_break"))
            if done:
                break
        self.elapsed = float(self.env.sim.data.time) - self.t0
        self._fingers = tuple(raw["robot0_gripper_qpos"])
        self._grip.settle(float(np.abs(raw["robot0_gripper_qvel"]).max()), steps * CONTROL_DT)
        self.base_velocity = (self._base() - before) / (steps * CONTROL_DT)
        self._pose()
        public = native.get("guest_dessert", self.env.tracker.public_state())
        success = bool(public["success"])
        self.info = dict(milestones=dict(public["milestones"]), success=success,
                         feedback=self.senses.update(), control_steps=steps, **self._text_info())
        if broke:  # session_break=True only (the native env flags the break only then)
            self.info["session_break"] = True
        terminated = success
        # the first session ends at the break: truncated (the task goes on in the afternoon; a
        # two-session runner continues this same native env with the agent's context cleared)
        truncated = bool((done or broke) and not success)
        return self._observation(raw), reward, terminated, truncated, dict(self.info)

    def _step_middle(self, action):
        """One middle-interface decision (the lemon tart's, without the camera observable: the guest
        renders its camera itself, after the decision)."""
        if not isinstance(action, dict):
            raise ValueError("the middle interface takes dict(base, command, target, option)")
        env = self.env
        before, done_before = self._base(), sum(env.tracker.done.values())
        steps0, t0 = self.middle.control_steps, float(env.sim.data.time)
        morning = env.time_of_day
        self.decisions += 1
        env.decision_count = self.decisions
        feedback = self.middle.step(action)
        raw = env._get_observations(force_update=True)
        steps = self.middle.control_steps - steps0
        seconds = float(env.sim.data.time) - t0
        self.elapsed = float(env.sim.data.time) - self.t0
        self._fingers = tuple(raw["robot0_gripper_qpos"])
        self.base_velocity = (self._base() - before) / seconds if seconds > 0 else np.zeros(3)
        self._pose()
        public = env.tracker.public_state()
        success = bool(public["success"])
        reward = float(sum(public["milestones"].values()) - done_before)
        self.info = dict(milestones=dict(public["milestones"]), success=success, feedback=feedback,
                         control_steps=steps, **self._text_info())
        broke = bool(self.cfg.session_break and env.time_of_day != morning)
        if broke:
            self.info["session_break"] = True
        truncated = bool((env.done or broke) and not success)
        return self._observation(raw), reward, success, truncated, dict(self.info)

    # ---- observing ----
    def _text_info(self):
        env = self.env
        out = dict(recipe_card=env.read_recipe(), name_card=env.read_name_card(), room=env.base_room,
                   time_of_day=env.time_of_day)
        if env.door_control:
            out["door_plaque"] = env.read_plaque()
        return out

    def _observation(self, raw):
        if getattr(self, "_no_camera", False):
            return None  # replaying a checkpoint prefix: nothing reads the observation
        attach_renderer(self.env)  # after reset and any checkpoint restore
        raw = dict(raw)
        raw[f"{self.cfg.camera}_image"] = camera_image(self.env, self.cfg.camera, self.cfg.width, self.cfg.height)
        obs = super()._observation(raw)  # the task text and the recipe card, as in the lemon tart
        env = self.env
        text = obs["instruction"]
        card = env.read_name_card()
        if card:
            text += "\n\nThe name card reads: " + card
        plaque = env.read_plaque()  # door_control only
        if plaque:
            text += "\n\n" + plaque[0].upper() + plaque[1:] + "."
        text += f"\n\nRoom: {env.base_room}. Time of day: {env.time_of_day}."
        obs["instruction"] = text
        return obs

    def memory_report(self):
        """The guest dessert's memory probes, each with the shared summary fields of the other
        tasks (docs/working-memory-probes.md, contract section 7; `memory_report` below).
        Evaluator-only."""
        return memory_report(self.env.evaluator_state())


def attach_renderer(env):
    """robosuite's offscreen render context for an environment built without one, made without the
    mj_forward its constructor runs: the simulation (state, derived data, warm start) is left exactly
    as it is. Same visual options as robosuite's own (visual meshes, no collision meshes)."""
    sim = env.sim
    if sim._render_context_offscreen is not None:
        return
    from robosuite.utils.binding_utils import MjRenderContextOffscreen

    sim.forward = lambda: None  # shadows MjSim.forward for the constructor only
    try:
        context = MjRenderContextOffscreen(sim, device_id=env.render_gpu_device_id)
    finally:
        del sim.forward
    context.vopt.geomgroup[0] = 1 if env.render_collision_mesh else 0
    context.vopt.geomgroup[1] = 1 if env.render_visual_mesh else 0


def camera_image(env, camera, width, height):
    """What robosuite's `<camera>_image` observable returns (its camera_rgb sensor)."""
    from robosuite import macros
    from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

    img = env.sim.render(camera_name=camera, width=width, height=height, depth=False)
    return img[::IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]]


# docs/working-memory-probes.md, contract section 7: the fields of every per-probe summary
SUMMARY_FIELDS = ("milestone", "kind", "load", "solved", "attempts", "first_attempt_correct", "cue_reads",
                  "first_attempt_delay", "solve_delay")
KNOB_CUE = {"down1": "up1", "up2": "up1", "down2": "up2"}  # the turn-up whose order the phase recalls


def _delay(d):
    """A tracker delay ({steps, seconds, decisions}) as {decisions, control_steps, seconds}."""
    if not d:
        return None
    return dict(decisions=d.get("decisions"), control_steps=d.get("steps", d.get("control_steps")),
                seconds=d.get("seconds"))


def _span(start, end):
    """Control steps start -> end as a delay (no decisions: the knob record keeps steps only)."""
    if start is None or end is None:
        return None
    return dict(decisions=None, control_steps=int(end - start), seconds=round((end - start) * CONTROL_DT, 3))


def memory_report(state: dict) -> dict:
    """{probe: summary} from GuestDessert.evaluator_state(), each with the shared summary fields
    (SUMMARY_FIELDS; docs/working-memory-probes.md, contract section 7) and the probe's own extras:

    - `WM-GD1`: the four orders held from the name cards to the fridge (scored at fillings_mixed:
      `first_attempt_correct` is `fruit_counts.exact_total`; `valid` is `wm_valid`);
    - `knobs-down1`, `knobs-up2`, `knobs-down2`: the knob order (procedural; `across_break`);
    - `door_return`: the first door moved in the afternoon (route);
    - `seat_binding`: the first placement of each tart at its guest's seat (binding; `correct`,
      `first_placement_correct_count`, `chance`);
    - `restore_opens`: the morning restore (spatial; `opens`, `wrong_opens`; its first attempt is
      the first storage door opened during the restore).

    `cue_reads` counts name-card reads for the probes cued by the cards and is None for the
    others (their cue is the agent's own find). A field the tracker does not record is None:
    `solve_delay` except for the knobs, delays in decisions where decisions were not counted.
    `first_attempt_correct` is None until the probe can be scored."""
    ms = state.get("milestones", {})
    g = state.get("guest_dessert", {})
    fruit, knobs = g.get("fruit_counts", {}), g.get("knob_memory", {}).get("phases", {})
    door, seats = g.get("door_return", {}), g.get("seat_binding", {})
    restore = g.get("restore_opens", {}).get("morning", {})
    card_reads = sum(int(c.get("reads", 0)) for c in g.get("card_reads", {}).values())
    load = len(seats.get("orders") or {}) or None

    def summary(**fields):
        return {k: fields.pop(k, None) for k in SUMMARY_FIELDS} | fields

    scored = fruit.get("exact_total")
    out = {"WM-GD1": summary(milestone="fillings_mixed", kind="hold", load=load,
                             solved=bool(ms.get("fillings_mixed")), attempts=int(scored is not None),
                             first_attempt_correct=scored, cue_reads=card_reads,
                             first_attempt_delay=_delay(fruit.get("delay_since_cards")),
                             valid=fruit.get("wm_valid"))}
    for phase, phase_state in knobs.items():
        if phase == "up1":
            continue  # exploration, not memory
        cue = knobs.get(KNOB_CUE.get(phase), {})
        solved = bool(phase_state.get("solved"))
        out[f"knobs-{phase}"] = summary(
            milestone=phase_state.get("milestone"), kind="procedural", load=3, solved=solved,
            attempts=int(phase_state.get("wrong_turns") or 0) + int(solved),
            first_attempt_correct=phase_state.get("first_attempt_correct"),
            first_attempt_delay=_delay(phase_state.get("delay")),  # up2: knobs_zeroed to the first touch
            solve_delay=_span(cue.get("solved_step"), phase_state.get("solved_step")),
            across_break=phase_state.get("across_break"), across_session=phase_state.get("across_session"))
    first_door = door.get("first_door")
    out["door_return"] = summary(
        milestone="living_room_returned", kind="route", load=1, solved=bool(ms.get("living_room_returned")),
        attempts=(1 + int(door.get("wrong_opens") or 0)) if first_door is not None else 0,
        first_attempt_correct=door.get("first_door_correct"), first_attempt_delay=_delay(door.get("delay")),
        first_door=first_door, wrong_opens=door.get("wrong_opens"),
        entered_through_open_door=door.get("entered_through_open_door"))
    placed = seats.get("first_placement") or {}
    first_correct = seats.get("first_placement_correct_count")
    out["seat_binding"] = summary(
        milestone="tarts_served", kind="binding", load=load, solved=bool(ms.get("tarts_served")),
        attempts=len(placed) + int(seats.get("moves") or 0),
        first_attempt_correct=(first_correct == load) if load and len(placed) == load else None,
        cue_reads=card_reads, first_attempt_delay=_delay(seats.get("delay")),
        correct=seats.get("correct"), first_placement_correct_count=first_correct, chance=seats.get("chance"))
    events = restore.get("events") or []
    out["restore_opens"] = summary(
        milestone="ingredients_restored", kind="spatial", solved=bool(ms.get("ingredients_restored")),
        attempts=restore.get("opens"),
        first_attempt_correct=(events[0].get("verdict") != "wrong") if events else None,
        opens=restore.get("opens"), wrong_opens=restore.get("wrong_opens"), neutral_opens=restore.get("neutral_opens"))
    return out
