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

from dataclasses import dataclass

import numpy as np

from .lemon_tart_bench import ACTION_DIM, CONTROL_DT, LemonTartBenchEnv, LemonTartConfig

# The skill oracle needs about 150,000 control steps (spec, "What one reference trace needs"):
# robosuite's own horizon is far above that; the common interface's max_steps ends the episode.
HORIZON = 1_000_000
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
        obs, info = super().reset(seed=seed, options=options)
        # the agent's decisions, for the tracker's delays in decisions (as the model runner counts
        # them: events in decision n carry n; the reset and a checkpoint's prefix are decision 0 / None)
        self.decisions = 0
        self.env.decision_count = 0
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

    # ---- acting ----
    def step(self, action):
        if self.env is None:
            raise RuntimeError("call reset() first")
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

    # ---- observing ----
    def _text_info(self):
        env = self.env
        out = dict(recipe_card=env.read_recipe(), name_card=env.read_name_card(), room=env.base_room,
                   time_of_day=env.time_of_day)
        if env.door_control:
            out["door_plaque"] = env.read_plaque()
        return out

    def _observation(self, raw):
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
        """The guest dessert's memory scores in the shared summary format of the other tasks
        (docs/working-memory-probes.md, contract section 7). Evaluator-only."""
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


def _delay(d):
    if not d:
        return None
    return dict(decisions=d.get("decisions"), control_steps=d.get("steps", d.get("control_steps")),
                seconds=d.get("seconds"))


def memory_report(state: dict) -> dict:
    """{probe: summary} from GuestDessert.evaluator_state(): WM-GD1 (orders held to the fridge),
    the knob order across the break (procedural), the door back to the living room (route),
    the seats (binding) and the morning restore (spatial). Each has `solved`,
    `first_attempt_correct` (None until it can be scored) and its delay where the tracker has one."""
    g = state.get("guest_dessert", {})
    fruit, knobs = g.get("fruit_counts", {}), g.get("knob_memory", {}).get("phases", {})
    door, seats = g.get("door_return", {}), g.get("seat_binding", {})
    restore = g.get("restore_opens", {}).get("morning", {})
    out = {"WM-GD1": dict(kind="hold", milestone="fillings_mixed", solved=fruit.get("exact_total") is not None,
                          first_attempt_correct=fruit.get("exact_total"), valid=fruit.get("wm_valid"),
                          delay=_delay(fruit.get("delay_since_cards")))}
    for phase, phase_state in knobs.items():
        if phase == "up1":
            continue  # exploration, not memory
        out[f"knobs-{phase}"] = dict(kind="procedural", milestone=phase_state.get("milestone"),
                                     solved=bool(phase_state.get("solved")),
                                     first_attempt_correct=phase_state.get("first_attempt_correct"),
                                     across_break=phase_state.get("across_break"))
    out["door_return"] = dict(kind="route", solved=door.get("first_door") is not None,
                              first_attempt_correct=door.get("first_door_correct"), delay=_delay(door.get("delay")))
    out["seat_binding"] = dict(kind="binding", correct=seats.get("correct"),
                               first_placement_correct_count=seats.get("first_placement_correct_count"),
                               delay=_delay(seats.get("delay")))
    out["restore_opens"] = dict(kind="spatial", opens=restore.get("opens"), wrong_opens=restore.get("wrong_opens"))
    return out
