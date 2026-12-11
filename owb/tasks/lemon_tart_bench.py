"""The 21-milestone lemon tart behind the common OWB interface.

`owb.make_env("mobile_manipulation/lemon-tart-v1")` wraps this class in a
BenchmarkEnv through `owb.bench.framework.LemonTartAdapter`. It can also be used
on its own: `reset(seed=...)` and `step(action)` follow gymnasium.

Two interfaces (`LemonTartConfig.interface`):
- "middle" (the default; docs/middle-interface.md): `action` is a dict
  base=[forward, left, turn_left] in [-1, 1], command (one of
  lemon_tart_interact.COMMANDS), target (an id from the listing) and option
  (0 up, 1 down, 2 out, 3 in). "none" drives the base for one decision;
  any other command is one rule-resolved interaction
  (owb/bench/baselines/lemon_tart_interact.py, information condition
  `assisted_interactions`).
- "native": `action` is the PandaOmron's native 12-D vector (ROBOT_ACTION_LAYOUT
  in owb/bench/framework.py, documented in docs/mobile-manipulation-tasks.md),
  held for `action_repeat` control steps.

What the agent gets each decision:
- `rgb`: one camera (default robot0_agentview_center), the right way up;
- `instruction`: the task text, plus the recipe card's text while the card is
  legible (in the hand, or in its home with that door open); in the middle
  interface also what the hand holds and the targets within reach and in view;
- `robot_state`: ROBOT_STATE_NAMES;
- `info["feedback"]`: what the robot felt or heard during the decision (gripper,
  oven clicks, knob stops, doors, cuts), the same phrases as the model pilots'
  low-level interface (owb/bench/baselines/lemon_tart_model.py, `Senses`); in
  the middle interface, first the interaction's own outcome ("take: done", or a
  neutral reason it did not happen).

Homes, milestones' internals and the knob order are never in the observation.
`info["milestones"]` is the public 21-milestone state the common interface
scores from (as in the other environments' info).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib

import numpy as np

CONTROL_DT = 0.05  # robosuite control_freq 20
ACTION_DIM = 12
# The skill oracle uses about 58,000 control steps; robosuite's own horizon is
# set far above that, and the common interface's max_steps ends the episode.
HORIZON = 1_000_000
INTERFACES = ("middle", "native")
# The native 12-D interface's episode budget in 0.2 s decisions (the middle interface's
# is the task's own, twice its oracle: owb/bench/tasks.py).
NATIVE_MAX_STEPS = 30000
GRIPPER_EMPTY = 0.004  # finger opening (m) below which a closed gripper holds nothing
TORSO_JOINT = "mobilebase0_joint_torso_height"


@dataclass
class LemonTartConfig:
    seed: int = 7
    width: int = 320
    height: int = 180
    camera: str = "robot0_agentview_center"
    action_repeat: int = 4  # control steps per decision (0.2 s decisions)
    # The matched control of the knob-memory probe: the instruction states the knob
    # order (docs/working-memory-probes.md). Off for the scored task.
    knob_control: bool = False
    # Checkpoint start (docs/checkpoint-starts.md): replay a verified trace directory's
    # prefix to the state after `start_milestones` milestones before the agent acts.
    # Label such episodes apart from full ones (it is in the recorded native config).
    # A middle-oracle bank (assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-S,
    # owb/scripts/lemon_tart_middle_checkpoints.py) restores its saved exact state, or replays the
    # middle calls with checkpoint_replay=True or without saved states; a skill-oracle bank
    # (owb/scripts/lemon_tart_checkpoints.py) replays its native prefix.
    checkpoint_bank: str | None = None
    start_milestones: int = 0
    checkpoint_replay: bool = False
    # "middle" (default): model-driven base, rule-resolved interactions on target ids;
    # "native": the PandaOmron's 12-D action.
    interface: str = "middle"

    @property
    def task_max_steps(self):
        """The episode budget make_env uses when none is given: None means the task's own."""
        return NATIVE_MAX_STEPS if self.interface == "native" else None

    @property
    def information_condition(self):
        """The label a run records, as the model runner does: the middle interface resolves
        interactions by rule from simulator state; the native 12-D control does not."""
        return "assisted_interactions" if self.interface == "middle" else "native_observation"


FINGERS_STILL = 0.01  # finger speed (m/s) below which a commanded grip has settled
GRIP_MIN_SECONDS = 0.2  # ...but not before the fingers have had time to start moving


class _Grip:
    """The little of the model pilots' controller that `Senses` reads.

    `grip` follows the commanded gripper sign only once the fingers have stopped,
    so "the gripper closes on something / nothing" is said when it is known: a
    closing gripper passes through every opening on its way shut."""

    def __init__(self, bench):
        self.bench, self.grip, self.commanded, self.since = bench, -1.0, -1.0, 0.0

    def command(self, sign):
        if sign != self.commanded:
            self.commanded, self.since = sign, 0.0

    def settle(self, finger_speed, seconds):
        self.since += seconds
        if (self.commanded != self.grip and self.since >= GRIP_MIN_SECONDS - 1e-9
                and finger_speed < FINGERS_STILL):
            self.grip = self.commanded

    def holding(self):
        left, right = self.bench._fingers
        return self.grip > 0 and float(left - right) > GRIPPER_EMPTY


class LemonTartBenchEnv:
    def __init__(self, cfg: LemonTartConfig | None = None):
        self.cfg = cfg or LemonTartConfig()
        if self.cfg.action_repeat < 1:
            raise ValueError("action_repeat must be at least 1")
        if self.cfg.interface not in INTERFACES:
            raise ValueError(f"interface must be one of {INTERFACES}")
        self.middle = None
        self.env = None
        self._fingers = (0.0, 0.0)
        self.base_velocity = np.zeros(3)
        self.base_yaw = 0.0
        self.elapsed = 0.0

    # ---- construction ----
    def _build(self, seed):
        from .lemon_tart_env import LemonTart

        if self.env is not None:
            self.env.close()
        c = self.cfg
        # Same construction as the skill oracle's traces, plus the camera.
        self.env = LemonTart(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
                             camera_names=[c.camera], camera_widths=c.width, camera_heights=c.height,
                             seed=seed, flow="full", horizon=HORIZON, renderer="mujoco",
                             knob_control=c.knob_control)
        self.seed = seed

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("reset options are not supported")
        seed = self.cfg.seed if seed is None else int(seed)
        # A fresh build per episode: the same seed always gives the same episode,
        # exactly as the recorded reference traces were built (build, then reset).
        self._build(seed)
        raw = self.env.reset()
        m = self.env.sim.model  # robosuite builds the sim in reset
        self._torso_qadr = m.get_joint_qpos_addr(TORSO_JOINT)
        self._center = m.site_name2id("mobilebase0_center")
        self.checkpoint = None
        middle_bank = False
        if self.cfg.start_milestones:
            from ..scripts.middle_checkpoints import is_middle_bank

            if not self.cfg.checkpoint_bank:
                raise ValueError("start_milestones needs checkpoint_bank (a verified trace directory)")
            middle_bank = is_middle_bank(self.cfg.checkpoint_bank)
            if not middle_bank:
                raw = self._start_from_checkpoint()
        self._fingers = tuple(raw["robot0_gripper_qpos"])
        from ..bench.baselines.lemon_tart_model import Senses

        self._grip = _Grip(self)
        self.senses = Senses(self.env, self._grip)
        self.middle = None
        if self.cfg.interface == "middle":
            self.middle = self._middle_class()(self.env, decision_steps=self.cfg.action_repeat)
        if middle_bank:
            raw = self._start_from_middle_checkpoint()
            self._fingers = tuple(raw["robot0_gripper_qpos"])
        self.t0 = float(self.env.sim.data.time)
        self.elapsed = 0.0
        self.base_velocity = np.zeros(3)
        self._pose()
        self.info = dict(milestones=dict(self.env.tracker.public_state()["milestones"]), success=False,
                         feedback=[], control_steps=0, checkpoint=self.checkpoint)
        return self._observation(raw), dict(self.info)

    def _middle_class(self):
        from ..bench.baselines.lemon_tart_interact import MiddleInterface

        return MiddleInterface

    def _start_from_checkpoint(self):
        from ..scripts.lemon_tart_checkpoints import restore

        camera = f"{self.cfg.camera}_image"
        self.env.modify_observable(camera, "active", False)  # no rendering while replaying
        try:
            entry = restore(self.env, self.cfg.checkpoint_bank, int(self.cfg.start_milestones))
        finally:
            self.env.modify_observable(camera, "active", True)
        self.checkpoint = dict(bank=str(self.cfg.checkpoint_bank), milestones=entry["milestones"],
                               milestone=entry["milestone"], actions=entry["actions"], digest=entry["digest"],
                               restored_by="replay")
        return self.env._get_observations(force_update=True)

    def _start_from_middle_checkpoint(self):
        """A middle-oracle bank: the saved exact state, or the trace's calls replayed through the
        middle interface (owb/scripts/lemon_tart_middle_checkpoints.py)."""
        from ..scripts import middle_checkpoints as mc

        if self.middle is None:
            raise ValueError("a middle-oracle checkpoint bank needs the middle interface")
        bank, k = self.cfg.checkpoint_bank, int(self.cfg.start_milestones)
        index = mc.load_index(bank)
        entry = mc.entry_of(index, k)
        if index["seed"] != self.seed or self.state_digest() != index["initial_digest"]:
            raise RuntimeError("Bank was collected from a different initial state")
        if mc.state_path(bank, k).exists() and not self.cfg.checkpoint_replay:
            from .lemon_tart_state import restore

            restore(mc.load_state(bank, k, index), self)
            restored_by = "state"
        else:
            from ..scripts.lemon_tart_middle_oracle import read_rows

            self.t0 = float(self.env.sim.data.time)  # (the replayed decisions read it)
            with self._camera_off():  # no rendering while replaying
                mc.replay_calls(self, [r for r in read_rows(bank) if r["call"] <= entry["call"]])
            restored_by = "replay"
        if self.state_digest() != entry["digest"]:
            raise RuntimeError(f"checkpoint {k}: restored state differs from the bank")
        self.checkpoint = dict(bank=str(bank), milestones=entry["milestones"], milestone=entry["milestone"],
                               calls=entry["call"], decisions=entry["decisions"],
                               actions=entry["control_steps"], digest=entry["digest"], restored_by=restored_by)
        return self.env._get_observations(force_update=True)

    @contextlib.contextmanager
    def _camera_off(self):
        camera = f"{self.cfg.camera}_image"
        self.env.modify_observable(camera, "active", False)
        try:
            yield
        finally:
            self.env.modify_observable(camera, "active", True)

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
        reward, done, steps, raw, native = 0.0, False, 0, None, {}
        for _ in range(self.cfg.action_repeat):
            # a fresh copy each control step: robosuite rotates the base command in place
            raw, r, done, native = self.env.step(action.copy())
            reward += float(r)
            steps += 1
            if done:
                break
        self.elapsed = float(self.env.sim.data.time) - self.t0
        self._fingers = tuple(raw["robot0_gripper_qpos"])
        self._grip.settle(float(np.abs(raw["robot0_gripper_qvel"]).max()), steps * CONTROL_DT)
        self.base_velocity = (self._base() - before) / (steps * CONTROL_DT)
        self._pose()
        public = native.get("lemon_tart", self.env.tracker.public_state())
        success = bool(public["success"])
        self.info = dict(milestones=dict(public["milestones"]), success=success,
                         feedback=self.senses.update(), control_steps=steps)
        terminated = success
        truncated = bool(done and not success)  # robosuite's own horizon (not reached in practice)
        return self._observation(raw), reward, terminated, truncated, dict(self.info)

    def _step_middle(self, action):
        if not isinstance(action, dict):
            raise ValueError("the middle interface takes dict(base, command, target, option)")
        before, done_before = self._base(), sum(self.env.tracker.done.values())
        steps0, t0 = self.middle.control_steps, float(self.env.sim.data.time)
        camera = f"{self.cfg.camera}_image"
        self.env.modify_observable(camera, "active", False)  # render once, after the decision
        try:
            feedback = self.middle.step(action)
        finally:
            self.env.modify_observable(camera, "active", True)
        raw = self.env._get_observations(force_update=True)
        steps = self.middle.control_steps - steps0
        seconds = float(self.env.sim.data.time) - t0
        self.elapsed = float(self.env.sim.data.time) - self.t0
        self._fingers = tuple(raw["robot0_gripper_qpos"])
        self.base_velocity = (self._base() - before) / seconds if seconds > 0 else np.zeros(3)
        self._pose()
        public = self.env.tracker.public_state()
        success = bool(public["success"])
        reward = float(sum(public["milestones"].values()) - done_before)
        self.info = dict(milestones=dict(public["milestones"]), success=success, feedback=feedback,
                         control_steps=steps)
        truncated = bool(self.env.done and not success)
        return self._observation(raw), reward, success, truncated, dict(self.info)

    def listing(self):
        """The middle interface's targets: {"within_reach": [...], "in_view": [...]} ("id: kind")."""
        return self.middle.targets.listing() if self.middle is not None else None

    # ---- observing ----
    def _base(self):
        return np.array(self.env.sim.data.site_xpos[self._center])

    def _pose(self):
        R = np.array(self.env.sim.data.site_xmat[self._center]).reshape(3, 3)
        self.base_yaw = float(np.arctan2(R[1, 0], R[0, 0]))

    def _observation(self, raw):
        env = self.env
        # MuJoCo's offscreen buffer is bottom-up (robosuite's OpenGL convention)
        rgb = np.ascontiguousarray(raw[f"{self.cfg.camera}_image"][::-1])
        text = env.instruction()
        recipe = env.read_recipe()
        if recipe:
            text += "\n\nThe recipe card reads:\n" + recipe
        if self.middle is not None:
            listing = self.middle.targets.listing()
            text += ("\n\nHolding: " + (self.middle.holding_label() or "nothing")
                     + "\nWithin reach: " + (", ".join(listing["within_reach"]) or "nothing")
                     + "\nIn view: " + (", ".join(listing["in_view"]) or "nothing"))
        q = env.sim.data.qpos
        base = self._base()
        state = np.concatenate([
            raw["robot0_base_to_eef_pos"], raw["robot0_base_to_eef_quat"],
            raw["robot0_gripper_qpos"], raw["robot0_joint_pos"],
            [q[self._torso_qadr]], base[:2], [np.sin(self.base_yaw), np.cos(self.base_yaw)],
        ]).astype(np.float32)
        self._rgb = rgb
        return dict(rgb=rgb, instruction=text, robot_state=state)

    def render(self):
        return np.array(self._rgb, copy=True)

    def state_digest(self):
        """sha256 of the simulator time, qpos and qvel (as in the reference traces)."""
        d = self.env.sim.data
        return hashlib.sha256(np.concatenate([[d.time], d.qpos, d.qvel]).astype(np.float64).tobytes()).hexdigest()

    def evaluator_state(self):
        """Milestones plus what only the evaluator sees: homes, restore door opens,
        the spatial wrong_opens and the knob-memory summary; in the middle interface also
        its own diagnostics (`interface`: first requests, door moves, refusals)."""
        state = self.env.evaluator_state()
        if self.middle is not None:
            state = dict(state, interface=self.middle.evaluator())
        return state

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None
