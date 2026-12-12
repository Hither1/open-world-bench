"""Versioned agent interface shared by the independent OWB simulators.

Adapters translate controls and observations; native simulation code, rewards,
and task definitions remain owned by each environment.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
import math
import string
from typing import Callable

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ..env import INVENTORY_COLUMNS, SURVIVAL_NAMES
from ..sim.construction import MAX_PARTS, PART_COLUMNS, BUILD_STATE_NAMES, BUILD_COMMANDS

# 3: pointer/click controls for the on-screen world map.
# 4: the Wildlands and Skylands authored tasks: target/option/vector controls,
#    their interaction commands (appended, so earlier indices are unchanged),
#    and control_mask.
# 5: the mobile-manipulation lemon tart: the `robot` control (the PandaOmron's
#    native 12-D action, passed through), the `robot_state` modality, and room
#    for the recipe card in `instruction` (max_length 4096). Appended, so earlier
#    indices are unchanged.
# 6: the lemon tart's middle interface, its default: the base driven by `move`
#    ([forward, right]) and `look[0]` (turn, positive right), and the interaction
#    commands open, close, put, pour, cut, stir, tip, press, turn and slide
#    (appended; `take` already existed) on a `target` with an `option`.
SCHEMA_VERSION = 6
BUTTONS = ("jump", "sprint", "climb", "glide", "dive", "crouch")
# Interactions of the Wildlands and Skylands authored tasks, then riding.
TASK_COMMANDS = (
    "inspect", "operate", "grip", "drag", "drop", "install",
    "pick", "mount", "turn_part", "load", "unload", "drive", "use", "take", "cache", "retrieve",
    "reverse", "cancel", "haul", "release",
    "feed", "ride", "dismount", "whistle",
    # the lemon tart's middle interface (schema 6); with "none" and "take" above
    "open", "close", "put", "pour", "cut", "stir", "tip", "press", "turn", "slide",
)
# The lemon tart's middle-interface commands (owb/bench/baselines/lemon_tart_interact.py).
LEMON_TART_COMMANDS = ("none", "open", "close", "take", "put", "pour", "cut", "stir", "tip", "press", "turn",
                       "slide")
COMMANDS = ("none", "interact", "attack", "skill", "burst", "eat", "cook", "equip", "stow") + BUILD_COMMANDS + TASK_COMMANDS
MODALITIES = ("party", "inventory", "survival", "minimap", "goal", "construction", "build_state", "robot_state")
# Controls that only some tasks accept. `target` names an object by the id the
# instruction text lists among nearby controls; 0 means no target. `robot` is a
# robot's native continuous action, passed through unchanged (ROBOT_ACTION_LAYOUT).
CONTROLS = ("target", "option", "vector", "robot")
# The PandaOmron's 12-D action (RoboCasa HYBRID_MOBILE_BASE controller), each in
# [-1, 1]: (name, start, end). See docs/mobile-manipulation-tasks.md.
ROBOT_ACTION_LAYOUT = (
    ("arm_position", 0, 3),     # end-effector goal delta in the base frame, x 0.05 m
    ("arm_rotation", 3, 6),     # end-effector goal rotation (axis-angle), base frame, x 0.5 rad
    ("torso", 6, 7),            # torso height goal delta, x 0.05 m
    ("base_velocity", 7, 10),   # base forward, left, yaw rate
    ("gripper", 10, 11),        # -1 open, +1 close
    ("base_mode", 11, 12),      # > 0: arm goal held while the base moves; <= 0: arm moves with the base
)
ROBOT_ACTION_DIM = ROBOT_ACTION_LAYOUT[-1][2]
# `robot_state`, in this order. Positions in metres, quaternions x, y, z, w.
ROBOT_STATE_NAMES = (
    "eef_x", "eef_y", "eef_z",                      # end effector in the base frame
    "eef_qx", "eef_qy", "eef_qz", "eef_qw",
    "gripper_left", "gripper_right",                # finger joint positions
    *(f"arm_joint_{i}" for i in range(1, 8)),
    "torso_height",
    "base_x", "base_y", "base_yaw_sin", "base_yaw_cos",  # base in the world (kitchen) frame
)
MAX_TARGETS = 512
DEFAULT_MAX_STEPS = 3000  # environments registered without tasks
PROPRIO_NAMES = (
    "velocity_forward", "velocity_right", "velocity_up", "health_fraction", "stamina_fraction",
    "grounded", "airborne", "swimming", "climbing", "gliding", "day_sin", "day_cos",
)


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int = 0
    variant: str = "small"
    image_size: tuple[int, int] = (96, 72)  # width, height
    max_steps: int | None = None  # None: the task's own step budget (see `owb list`)
    decision_seconds: float = 0.2
    include_goal_hint: bool = False
    render_quality: str = "fast"
    # Task name within the environment, as in `owb list` without the prefix and
    # version: teyvat summit/cleansing/desert, wildlands survival/task-a/task-b/
    # probe-<family>, skylands bridge/task-a/task-b. None means the default task.
    task: str | None = None

    def __post_init__(self):
        if self.task is not None and not isinstance(self.task, str):
            raise ValueError("task must be a task name or None")
        if self.variant not in ("small", "full"):
            raise ValueError("variant must be 'small' or 'full'")
        if self.render_quality not in ("fast", "presentation"):
            raise ValueError("render_quality must be 'fast' or 'presentation'")
        if (len(self.image_size) != 2 or any(not isinstance(n, int) or n <= 0 for n in self.image_size)
                or (self.max_steps is not None and (not isinstance(self.max_steps, int) or self.max_steps <= 0))
                or not math.isfinite(self.decision_seconds) or self.decision_seconds <= 0):
            raise ValueError("image dimensions, max_steps, and decision_seconds must be positive")


def jsonable(value):
    """Detach simulator values and convert them to JSON-compatible data."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return deepcopy(value)


def neutral_action() -> dict:
    """A new, valid no-op action in the common schema."""
    return dict(move=np.zeros(2, np.float32), look=np.zeros(2, np.float32),
                buttons=np.zeros(len(BUTTONS), np.int8), command=0, swap=0, slot=0,
                ingredients=np.zeros(5, np.int64), part=0, build_move=np.zeros(3, np.float32),
                pointer=np.zeros(2, np.float32), click=0, target=0, option=0, vector=np.zeros(3, np.float32),
                robot=np.zeros(ROBOT_ACTION_DIM, np.float64))


# Action fields added after schema 2, with the neutral value that older actions get.
_LATER_FIELDS = {key: value for key, value in neutral_action().items()
                 if key in ("pointer", "click") + CONTROLS}


def _map_controls(native, action):
    """Pointer and click for the native map logo, when that env has one."""
    cfg = getattr(native, "cfg", None)
    if not getattr(cfg, "world_map", False):
        return {}
    return dict(pointer=np.asarray(action["pointer"], np.float32).copy(), click=int(action["click"]))


def _repeat(seconds, dt):
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("native physics timestep must be positive")
    count = round(seconds / dt)
    if count < 1 or not math.isclose(count * dt, seconds, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"decision_seconds={seconds} must be a positive multiple of native dt={dt}")
    return count


class NativeAdapter:
    """Implement this contract to add another simulator to the common pipeline."""
    commands = ("none", "interact", "attack")
    buttons = BUTTONS
    modalities: tuple[str, ...] = ()
    controls: tuple[str, ...] = ()  # subset of CONTROLS this backend accepts
    target_count = 0  # targets are 1..target_count-1 when "target" is a control

    def __init__(self, native, config):
        self.native, self.config = native, config

    def translate(self, action):
        raise NotImplementedError

    def state(self):
        """Return velocity, view forward/right, health/cap, stamina/cap,
        grounded, airborne, swimming, climbing, gliding, and time of day."""
        raise NotImplementedError

    def project(self, observation):
        """Return common observation fields supplied by this backend."""
        raise NotImplementedError

    def metrics(self, info):
        """Return success (bool or None), task progress, and native metrics."""
        raise NotImplementedError

    def elapsed(self):
        raise NotImplementedError

    def events(self, info):
        return info.get("events", [])

    def swap_mask(self):
        return np.array([1, 0, 0, 0, 0], np.int8)


class TeyvatAdapter(NativeAdapter):
    buttons = BUTTONS[:-1]

    def __init__(self, native, config):
        super().__init__(native, config)
        self.commands = ("none", "interact", "attack") + (("skill", "burst") if native.party else ())
        self.modalities = (("party",) if native.party else ()) + (("goal",) if config.include_goal_hint else ())

    def translate(self, action):
        from open_world_bench.character import MoveState

        command = COMMANDS[int(action["command"])]
        jump, sprint, climb, glide, dive, _ = action["buttons"]
        state = self.native.char.state
        jump = bool(jump or (glide and state in (MoveState.AIRBORNE, MoveState.GLIDING))
                    or (dive and state == MoveState.SWIMMING))
        buttons = [jump, sprint, command == "interact", command == "attack", climb]
        if self.native.party:
            buttons += [command == "skill", command == "burst"]
        out = dict(move=np.asarray(action["move"])[::-1].copy(),
                   look=np.asarray(action["look"]) * np.array([1, -1], np.float32),
                   buttons=np.asarray(buttons, np.int8))
        if self.native.party:
            out["swap"] = int(action["swap"])
        out.update(_map_controls(self.native, action))
        return out

    def state(self):
        from open_world_bench.character import MoveState

        env, ch = self.native, self.native.char
        yaw = env.cam.yaw
        forward = np.array([np.sin(yaw), 0, -np.cos(yaw)])
        right = np.array([np.cos(yaw), 0, np.sin(yaw)])
        return (ch.vel, forward, right, ch.hp, env.controller.cfg.max_hp,
                ch.stamina, env.controller.cfg.stamina_max,
                ch.state == MoveState.GROUNDED, ch.state == MoveState.AIRBORNE,
                ch.state == MoveState.SWIMMING, ch.state == MoveState.CLIMBING,
                ch.state == MoveState.GLIDING, env.world.time_of_day)

    def project(self, observation):
        out = dict(instruction=self.native.instruction)
        if hasattr(self.native, "campaign"):
            out["instruction"] += "\n" + observation["local_text"]
        if self.native.party:
            out["party"] = observation["party"]
        if self.config.include_goal_hint:
            out["goal"] = observation["task"]
        return out

    def metrics(self, info):
        return bool(self.native.quests.all_complete), info["quest_completion"], {
            key: info[key] for key in ("quests_done", "objectives_done")}

    def elapsed(self):
        return self.native.world.elapsed

    def events(self, info):
        return info.get("event_details", [])

    def swap_mask(self):
        mask = super().swap_mask()
        if self.native.party:
            mask[1:1 + len(self.native.party.members)] = 1
        return mask


class WildlandsAdapter(NativeAdapter):
    commands = ("none", "interact", "attack", "eat", "cook", "equip", "stow")
    modalities = ("inventory", "survival", "minimap")

    def translate(self, action):
        jump, sprint, climb, glide, dive, crouch = action["buttons"]
        return dict(move=np.asarray(action["move"]).copy(), look=np.asarray(action["look"]).copy(),
                    buttons=np.array([jump, sprint, climb, glide, bool(dive or crouch)], np.int8),
                    command=self.native.commands.index(COMMANDS[int(action["command"])]),
                    slot=int(action["slot"]), ingredients=np.asarray(action["ingredients"]).copy(),
                    **_map_controls(self.native, action))

    def state(self):
        a = self.native.agent
        forward = np.array([np.cos(a.yaw), 0, np.sin(a.yaw)])
        right = np.array([-np.sin(a.yaw), 0, np.cos(a.yaw)])
        airborne = not (a.on_ground or a.in_water or a.climbing or a.gliding)
        return (a.vel, forward, right, a.health, a.max_health, a.stamina, a.stamina_cap,
                a.on_ground, airborne, a.in_water, a.climbing, a.gliding,
                self.native.elements.climate.time)

    def project(self, observation):
        return dict(instruction=observation["text"], inventory=observation["inventory"],
                    survival=observation["survival"], minimap=observation["minimap"])

    def metrics(self, info):
        # Survival has no task victory predicate yet. Do not label survival success.
        return None, None, {key: info[key] for key in ("visited_cells", "discovered_landmarks")}

    def elapsed(self):
        return self.native.elapsed


class SkylandsAdapter(WildlandsAdapter):
    commands = WildlandsAdapter.commands + BUILD_COMMANDS
    modalities = WildlandsAdapter.modalities + ("construction", "build_state")

    def translate(self, action):
        out = super().translate(action)
        out.update(part=int(action["part"]), build_move=np.asarray(action["build_move"]).copy())
        return out

    def project(self, observation):
        out = super().project(observation)
        out.update(construction=observation["construction"], build_state=observation["build_state"])
        return out

    def metrics(self, info):
        return info["success"], info["task_progress"], {key: info[key] for key in (
            "visited_cells", "discovered_landmarks", "layer", "bridge_complete", "visited_cells_by_layer")}


class _AuthoredTask:
    """Shared parts of the Wildlands and Skylands authored-task adapters.

    These tasks name the object an interaction acts on (`target`) instead of
    resolving it from the view, as Teyvat does. The instruction lists the ids
    of controls in reach; the simulator still checks reach and line of sight.
    """

    def _setup(self, native):
        self.commands = tuple(c for c in COMMANDS if c in native.commands)
        missing = set(native.commands) - set(self.commands)
        if missing:
            raise ValueError(f"common COMMANDS lacks native commands {sorted(missing)}")
        self.target_count = native.action_space["target"].n

    def _task_metrics(self, info, *keys):
        return bool(info["success"]), float(info["task_progress"]), dict(
            milestones=[m["id"] for m in info["milestones"]], **{key: info[key] for key in keys})


class WildlandsTaskAdapter(_AuthoredTask, WildlandsAdapter):
    """Wildlands authored tasks A and B and the memory probes."""
    controls = ("target", "vector")

    def __init__(self, native, config):
        super().__init__(native, config)
        self._setup(native)

    def translate(self, action):
        out = super().translate(action)
        out.update(target=int(action["target"]), vector=np.asarray(action["vector"], np.float32).copy())
        return out

    def metrics(self, info):
        return self._task_metrics(info, "visited_cells", "discovered_landmarks")


class SkylandsTaskAdapter(_AuthoredTask, SkylandsAdapter):
    """Skylands full-scale tasks A and B."""
    controls = ("target", "option")

    def __init__(self, native, config):
        super().__init__(native, config)
        self._setup(native)

    def translate(self, action):
        out = super().translate(action)
        out.update(target=int(action["target"]), option=int(action["option"]))
        return out

    def metrics(self, info):
        return self._task_metrics(info, "visited_cells", "discovered_landmarks")


def _teyvat(config, native_config):
    # Every Teyvat task runs on the one shared island; with no task, summit is used.
    from open_world_bench.campaign_env import TeyvatCampaignEnv

    if native_config is not None:
        raise ValueError("teyvat takes no native_config; choose task='summit', 'cleansing', or 'desert'")
    env = TeyvatCampaignEnv(config.task or "summit", config.seed, width=config.image_size[0],
                            height=config.image_size[1],
                            geography_scale=.5 if config.variant == "small" else 2.0,
                            max_steps=config.max_steps, presentation=config.render_quality == "presentation")
    env.cfg.action_repeat = _repeat(config.decision_seconds, env.cfg.dt)
    return env


def _wildlands(config, native_config):
    from ..core.config import EnvConfig, RenderConfig
    from ..env.wildlands_reference import WildlandsWorldEnv

    if native_config is not None and not isinstance(native_config, EnvConfig):
        raise TypeError("wildlands native_config must be owb.EnvConfig")
    # Every Wildlands task runs in the one Wildlands world; the variant only
    # changes rendering, never the world.
    cfg = deepcopy(native_config) if native_config is not None else EnvConfig()
    if native_config is None and config.variant == "small":
        cfg.render_cfg = RenderConfig(max_dist=72)
    cfg.render_cfg = replace(cfg.render_cfg, width=config.image_size[0], height=config.image_size[1])
    if config.render_quality == "presentation":
        cfg.render_cfg = replace(cfg.render_cfg, supersample=2, shadows=True)
    cfg.seed, cfg.max_steps = config.seed, config.max_steps
    cfg.frame_skip = _repeat(config.decision_seconds, cfg.sim_cfg.dt)
    cfg.action_space = "multi"
    cfg.obs_rgb = cfg.obs_inventory = cfg.obs_minimap = cfg.obs_text = True
    cfg.obs_depth = cfg.obs_semantic = False
    cfg.minimap_size = 32
    return WildlandsWorldEnv(cfg)


def _skylands(config, native_config):
    from ..core.config import EnvConfig
    from ..env.skylands import default_config
    from ..env.skylands_world import SkylandsWorldEnv

    if native_config is not None and not isinstance(native_config, EnvConfig):
        raise TypeError("skylands native_config must be owb.EnvConfig")
    # The bridge trial runs in the one Skylands world; the variant only changes rendering.
    cfg = deepcopy(native_config) if native_config is not None else default_config(config.variant == "small")
    cfg.render_cfg = replace(cfg.render_cfg, width=config.image_size[0], height=config.image_size[1],
                             quality="high" if config.render_quality == "presentation" else "fast")
    if config.render_quality == "presentation":
        cfg.render_cfg = replace(cfg.render_cfg, supersample=2, shadows=True)
    cfg.seed, cfg.max_steps = config.seed, config.max_steps
    cfg.frame_skip = _repeat(config.decision_seconds, cfg.sim_cfg.dt)
    cfg.action_space = "multi"
    cfg.obs_rgb = cfg.obs_inventory = cfg.obs_minimap = cfg.obs_text = True
    cfg.obs_depth = cfg.obs_semantic = False
    cfg.minimap_size = 32
    return SkylandsWorldEnv(cfg)


def _fit_task_env(native, config):
    """Apply the shared image, timing and step settings to an authored task env.

    The task's world, camera and simulation settings stay as the task defines
    them. The renderer is rebuilt at the requested image size before any reset.
    """
    from gymnasium import spaces as gym_spaces
    from ..render import make_renderer

    cfg = native.cfg
    render = replace(cfg.render_cfg, width=config.image_size[0], height=config.image_size[1])
    if config.render_quality == "presentation":
        render = replace(render, quality="high", supersample=2, shadows=True)
    cfg.render_cfg = render
    native.renderer = make_renderer(render)
    cfg.max_steps = config.max_steps
    cfg.frame_skip = _repeat(config.decision_seconds, cfg.sim_cfg.dt)
    cfg.obs_rgb = cfg.obs_inventory = cfg.obs_minimap = cfg.obs_text = True
    cfg.obs_depth = cfg.obs_semantic = False
    cfg.minimap_size = 32
    native.observation_space["rgb"] = gym_spaces.Box(0, 255, (render.height, render.width, 3), np.uint8)
    native.observation_space["minimap"] = gym_spaces.Box(0, 255, (32, 32), np.uint8)
    return native


def _no_native_config(name, native_config):
    if native_config is not None:
        raise ValueError(f"{name} authored tasks take no native_config; their world and settings are fixed")


def _wildlands_task(config, native_config, task):
    from ..env.wildlands_reference import WildlandsReferenceEnv

    _no_native_config("wildlands", native_config)
    return _fit_task_env(WildlandsReferenceEnv(task, config.seed, render_enabled=True), config)


def _wildlands_probe(config, native_config, family):
    from ..env.wildlands_probes import WildlandsProbeEnv

    _no_native_config("wildlands", native_config)
    # The seed selects the probe instance; the world is fixed.
    return _fit_task_env(WildlandsProbeEnv(family, config.seed, render_enabled=True), config)


def _skylands_task(config, native_config, task):
    from ..env.skylands_campaign import SkylandsCampaignEnv

    _no_native_config("skylands", native_config)
    return _fit_task_env(SkylandsCampaignEnv(task, config.seed, render_enabled=True), config)


class LemonTartAdapter(NativeAdapter):
    """The RoboCasa lemon tart (owb/tasks/lemon_tart_bench.py), in one of two interfaces.

    Middle (the default, docs/middle-interface.md): `move` = [forward, right] and
    `look[0]` (turn, positive right) drive the base for one 0.2 s decision with
    command "none"; any other of LEMON_TART_COMMANDS is one rule-resolved
    interaction on `target` (an id the instruction lists as within reach) with
    `option` (0 up, 1 down for turn; 2 out, 3 in for slide). Ids the scene does not
    have are refused by the task ("out of reach or blocked from here").
    Native (LemonTartConfig(interface="native")): the agent acts only through
    `robot`, the PandaOmron's native 12-D action; `move`, `look`, buttons and
    commands do nothing.

    `proprio` reports the base's velocity on the floor; health and stamina are 1
    and the robot is grounded. `robot_state` has the arm, gripper, torso and base
    (ROBOT_STATE_NAMES). The recipe card's text is appended to `instruction` while
    the card is readable; in the middle interface also what the hand holds and the
    targets within reach and in view.
    """
    buttons = ()
    modalities = ("robot_state",)

    def __init__(self, native, config):
        super().__init__(native, config)
        self.middle = getattr(native.cfg, "interface", "native") == "middle"
        if self.middle:
            self.commands = LEMON_TART_COMMANDS
            self.controls = ("target", "option")
            self.target_count = MAX_TARGETS
        else:
            self.commands = ("none",)
            self.controls = ("robot",)

    def translate(self, action):
        if self.middle:
            move, look = np.asarray(action["move"], float), np.asarray(action["look"], float)
            return dict(base=[float(move[0]), -float(move[1]), -float(look[0])],
                        command=COMMANDS[int(action["command"])], target=int(action["target"]),
                        option=int(action["option"]))
        return np.asarray(action["robot"], np.float64).copy()

    def state(self):
        n = self.native
        v, yaw = n.base_velocity, n.base_yaw
        # the common proprio frame is y-up: (east, up, -north) for a z-up world
        forward = np.array([np.cos(yaw), 0, -np.sin(yaw)])
        right = np.array([np.sin(yaw), 0, np.cos(yaw)])
        return (np.array([v[0], v[2], -v[1]]), forward, right, 1.0, 1.0, 1.0, 1.0,
                True, False, False, False, False, 0.0)

    def project(self, observation):
        return dict(instruction=observation["instruction"], robot_state=observation["robot_state"])

    def events(self, info):
        """The task reports a {name: latched} milestone state; the milestones that latched in this
        decision are also given as the worlds' `milestone_complete` events (in info["events"], for
        owb.bench.milestones; never in the observation). The baseline is the last metrics() call:
        the reset's, so a checkpoint start's milestones are not counted as gained."""
        from .milestones import latch_events
        return list(info.get("events", [])) + latch_events(info["milestones"], getattr(self, "_latched", ()))

    def metrics(self, info):
        done = info["milestones"]
        self._latched = {name for name, flag in done.items() if flag}
        return bool(info["success"]), sum(done.values()) / len(done), dict(
            milestones=[name for name, flag in done.items() if flag])

    def elapsed(self):
        return self.native.elapsed


def _lemon_tart_task(config, native_config, task):
    from ..tasks.lemon_tart_bench import CONTROL_DT, LemonTartBenchEnv, LemonTartConfig

    if task != "lemon-tart":
        raise ValueError(f"unknown mobile_manipulation task {task!r}")
    if native_config is not None and not isinstance(native_config, LemonTartConfig):
        raise TypeError("mobile_manipulation native_config must be owb.tasks.lemon_tart_bench.LemonTartConfig")
    # LemonTartConfig() is the middle interface; LemonTartConfig(interface="native") the 12-D robot action
    cfg = deepcopy(native_config) if native_config is not None else LemonTartConfig()
    cfg.seed, (cfg.width, cfg.height) = config.seed, config.image_size
    cfg.action_repeat = _repeat(config.decision_seconds, CONTROL_DT)
    return LemonTartBenchEnv(cfg)


def _lemon_tart(config, native_config):
    return _lemon_tart_task(config, native_config, "lemon-tart")


class GuestDessertAdapter(LemonTartAdapter):
    """The RoboCasa guest dessert (owb/tasks/guest_dessert_bench.py): the lemon tart's
    interface, with the guest dessert's text channels (the held name card, the room, the time
    of day) appended to `instruction`, and 30 milestones. As for the lemon tart, the default
    middle interface (GuestDessertConfig(interface="middle"), docs/guest-middle-interface.md)
    takes `move`/`look` for the base and the `target` and `option` controls (the listing is appended to
    `instruction`); interface="native" takes the `robot` control (`robot_state`, the base's
    velocity in `proprio`)."""


def _guest_dessert_task(config, native_config, task):
    from ..tasks.guest_dessert_bench import CONTROL_DT, GuestDessertBenchEnv, GuestDessertConfig

    if task != "guest-dessert":
        raise ValueError(f"unknown mobile_manipulation task {task!r}")
    if native_config is not None and not isinstance(native_config, GuestDessertConfig):
        raise TypeError("guest-dessert native_config must be owb.tasks.guest_dessert_bench.GuestDessertConfig")
    cfg = deepcopy(native_config) if native_config is not None else GuestDessertConfig()
    cfg.seed, (cfg.width, cfg.height) = config.seed, config.image_size
    cfg.action_repeat = _repeat(config.decision_seconds, CONTROL_DT)
    return GuestDessertBenchEnv(cfg)


@dataclass(frozen=True)
class EnvironmentSpec:
    name: str
    factory: Callable | None
    adapter: type[NativeAdapter] | None
    description: str
    #: Task backends (TaskSpec.backend) built by their own factory instead of
    #: `factory`: backend -> (factory(config, native_config, native_task), adapter).
    task_backends: dict = field(default_factory=dict)
    #: "character" (move/look/buttons/commands, PROPRIO_NAMES) or "robot" (`robot_state`;
    #: by default the lemon tart's middle interface: move/look drive the base and the
    #: commands act on `target`; with interface="native", the `robot` control only).
    embodiment: str = "character"

    @property
    def implemented(self):
        return self.factory is not None and self.adapter is not None


_REGISTRY = {
    "teyvat": EnvironmentSpec("teyvat", _teyvat, TeyvatAdapter, "Party combat and traversal on one island; three branching tasks"),
    "wildlands": EnvironmentSpec(
        "wildlands", _wildlands, WildlandsAdapter, "Voxel exploration, weather, and survival; authored repair tasks A and B",
        {"wildlands_reference": (_wildlands_task, WildlandsTaskAdapter),
         "wildlands_probe": (_wildlands_probe, WildlandsTaskAdapter)}),
    "skylands": EnvironmentSpec(
        "skylands", _skylands, SkylandsAdapter, "Layered islands, construction, and ascent; full-scale tasks A and B",
        {"skylands_campaign": (_skylands_task, SkylandsTaskAdapter)}),
    # Planned: listed so make_env explains where they run today.
    "minecraft": EnvironmentSpec(
        "minecraft", None, None, "Real Minecraft through MineStudio; tasks run with MFM's harness "
        "(docs/minecraft-long-horizon-tasks.md)"),
    "mobile_manipulation": EnvironmentSpec(
        "mobile_manipulation", _lemon_tart, LemonTartAdapter, "RoboCasa PandaOmron kitchen: the 21-milestone "
        "lemon tart (docs/mobile-manipulation-tasks.md) and the 30-milestone guest dessert "
        "(docs/guest-dessert-task.md); needs robosuite and robocasa",
        {"lemon_tart": (_lemon_tart_task, LemonTartAdapter),
         "guest_dessert": (_guest_dessert_task, GuestDessertAdapter)}, embodiment="robot"),
}


def environment_specs() -> tuple[EnvironmentSpec, ...]:
    return tuple(_REGISTRY.values())


def available_environments(embodiment: str | None = None) -> tuple[str, ...]:
    """Runnable environments; `embodiment` ("character" or "robot") filters them."""
    return tuple(name for name, spec in _REGISTRY.items()
                 if spec.implemented and embodiment in (None, spec.embodiment))


def register_environment(spec: EnvironmentSpec) -> None:
    """Add a backend, or supply an implementation for a planned entry."""
    if spec.name in _REGISTRY and _REGISTRY[spec.name].implemented:
        raise ValueError(f"environment {spec.name!r} is already implemented")
    if not spec.implemented or not issubclass(spec.adapter, NativeAdapter):
        raise ValueError("registration requires a native factory and a NativeAdapter subclass")
    _REGISTRY[spec.name] = spec


def make_env(environment: str, *, config: BenchmarkConfig | None = None,
             native_config=None, **overrides) -> "BenchmarkEnv":
    """Construct a common-schema environment without changing either native API.

    `environment` is an environment name with an optional `task=`, or a full
    task id from `owb list`: make_env("wildlands", task="task-a") and
    make_env("wildlands/task-a-v1") build the same env.
    """
    from .tasks import get_task, resolve_task

    if "/" in environment:
        if "task" in overrides or (config is not None and config.task is not None):
            raise ValueError("a full task id already names the task; do not also pass task")
        task_spec = get_task(environment)
        environment = task_spec.environment
        overrides["task"] = task_spec.name
    if environment not in _REGISTRY:
        raise ValueError(f"unknown environment {environment!r}; choose from {tuple(_REGISTRY)}")
    spec = _REGISTRY[environment]
    if not spec.implemented:
        raise NotImplementedError(f"{environment} is planned but not wired into make_env: {spec.description}")
    cfg = replace(config or BenchmarkConfig(), **overrides)
    task_spec = resolve_task(environment, cfg.task)
    if task_spec is None:  # an externally registered environment without registered tasks
        if cfg.task is not None:
            raise ValueError(f"{environment} has no registered tasks")
        cfg = replace(cfg, max_steps=cfg.max_steps or DEFAULT_MAX_STEPS)
        adapter, native = spec.adapter, spec.factory(cfg, native_config)
    else:
        # a native config may set its own default budget (the lemon tart's native interface)
        budget = getattr(native_config, "task_max_steps", None)
        cfg = replace(cfg, task=task_spec.name, max_steps=cfg.max_steps or budget or task_spec.max_steps)
        if task_spec.backend in spec.task_backends:
            factory, adapter = spec.task_backends[task_spec.backend]
            native = factory(cfg, native_config, task_spec.task)
        else:
            adapter, native = spec.adapter, spec.factory(cfg, native_config)
    try:
        return BenchmarkEnv(spec.name, native, adapter(native, cfg), cfg)
    except Exception:
        native.close()
        raise


class BenchmarkEnv(gym.Env):
    """Identical spaces and episode bookkeeping across supported environments."""
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, name, native, adapter, config):
        super().__init__()
        self.name, self.native, self.adapter, self.config = name, native, adapter, config
        self.render_mode = "rgb_array"
        self.metadata = dict(self.metadata, render_fps=max(1, round(1 / config.decision_seconds)))
        self.action_space = spaces.Dict({
            "move": spaces.Box(-1, 1, (2,), np.float32),  # forward, right
            "look": spaces.Box(-1, 1, (2,), np.float32),  # right, up
            "buttons": spaces.MultiBinary(len(BUTTONS)),
            "command": spaces.Discrete(len(COMMANDS)),
            "swap": spaces.Discrete(5), "slot": spaces.Discrete(32),
            "ingredients": spaces.MultiDiscrete([33] * 5),
            "part": spaces.Discrete(MAX_PARTS + 1),
            "build_move": spaces.Box(-1, 1, (3,), np.float32),
            # Click at a normalised screen point (u right, v down). Clicking the
            # map logo in the top-right corner of `rgb` opens or closes the map.
            "pointer": spaces.Box(0, 1, (2,), np.float32),
            "click": spaces.Discrete(2),
            # Authored tasks only (see control_mask): the id of the object to act
            # on, a menu choice, and a small displacement for a held body.
            "target": spaces.Discrete(MAX_TARGETS),
            "option": spaces.Discrete(4),
            "vector": spaces.Box(-1, 1, (3,), np.float32),
            # Robot tasks only: the robot's native action (ROBOT_ACTION_LAYOUT).
            # float64, as the controller takes it, so native traces replay exactly.
            "robot": spaces.Box(-1, 1, (ROBOT_ACTION_DIM,), np.float64),
        })
        width, height = config.image_size
        self.observation_space = spaces.Dict({
            "rgb": spaces.Box(0, 255, (height, width, 3), np.uint8),
            "proprio": spaces.Box(-np.inf, np.inf, (len(PROPRIO_NAMES),), np.float32),
            "instruction": spaces.Text(max_length=4096, charset=string.printable),
            "party": spaces.Box(0, np.inf, (30,), np.float32),
            "inventory": spaces.Box(0, np.inf, (32, len(INVENTORY_COLUMNS)), np.float32),
            "survival": spaces.Box(-np.inf, np.inf, (len(SURVIVAL_NAMES),), np.float32),
            "minimap": spaces.Box(0, 255, (32, 32), np.uint8),
            "goal": spaces.Box(-np.inf, np.inf, (15,), np.float32),
            "construction": spaces.Box(-np.inf, np.inf, (MAX_PARTS, len(PART_COLUMNS)), np.float32),
            "build_state": spaces.Box(-np.inf, np.inf, (len(BUILD_STATE_NAMES),), np.float32),
            "robot_state": spaces.Box(-np.inf, np.inf, (len(ROBOT_STATE_NAMES),), np.float32),
            "modality_mask": spaces.MultiBinary(len(MODALITIES)),
            "command_mask": spaces.MultiBinary(len(COMMANDS)),
            "button_mask": spaces.MultiBinary(len(BUTTONS)),
            "swap_mask": spaces.MultiBinary(5),
            "control_mask": spaces.MultiBinary(len(CONTROLS)),
        })
        self._needs_reset, self._seed = True, config.seed
        self.steps, self.episode_return = 0, 0.0

    def reset(self, *, seed=None, options=None):
        if options:
            raise ValueError("common reset options are not supported")
        self._needs_reset = True
        self._seed = self._seed if seed is None else int(seed)
        super().reset(seed=self._seed)
        self.action_space.seed(self._seed)
        observation, info = self.native.reset(seed=self._seed)
        self.steps, self.episode_return = 0, 0.0
        out = self._observation(observation)
        self._needs_reset = False
        return out, self._info(info, [], False, False)

    def step(self, action):
        if self._needs_reset:
            raise gym.error.ResetNeeded("call reset() before starting or after an episode ends")
        if isinstance(action, dict) and not set(_LATER_FIELDS) <= action.keys():
            # Schema-2 actions predate the map controls; schema 3, the task controls;
            # schema 4, the robot control.
            action = dict(action)
            for key, default in _LATER_FIELDS.items():
                action.setdefault(key, deepcopy(default))
        if not self.action_space.contains(action):
            raise ValueError("action is outside the common action_space")
        action = deepcopy(action)
        unavailable = []
        command = COMMANDS[int(action["command"])]
        if command not in self.adapter.commands:
            unavailable.append(dict(type="action_unavailable", command=command))
            action["command"] = 0
        for i, button in enumerate(BUTTONS):
            if action["buttons"][i] and button not in self.adapter.buttons:
                unavailable.append(dict(type="action_unavailable", button=button))
                action["buttons"][i] = 0
        if not self.adapter.swap_mask()[int(action["swap"])]:
            unavailable.append(dict(type="action_unavailable", swap=int(action["swap"])))
            action["swap"] = 0
        if np.any(action["build_move"]) and "construction" not in self.adapter.modalities:
            unavailable.append(dict(type="action_unavailable", control="build_move"))
            action["build_move"][:] = 0
        for name in CONTROLS:
            if np.any(action[name]) and name not in self.adapter.controls:
                unavailable.append(dict(type="action_unavailable", control=name))
                action[name] = deepcopy(_LATER_FIELDS[name])
        if int(action["target"]) >= max(self.adapter.target_count, 1):
            unavailable.append(dict(type="action_unavailable", target=int(action["target"])))
            action["target"] = 0
        observation, reward, terminated, truncated, info = self.native.step(self.adapter.translate(action))
        self.steps += 1
        self.episode_return += float(reward)
        terminated = bool(terminated)
        truncated = bool((truncated or self.steps >= self.config.max_steps) and not terminated)
        self._needs_reset = terminated or truncated
        events = unavailable + self.adapter.events(info)
        return self._observation(observation), float(reward), terminated, truncated, self._info(
            info, events, terminated, truncated)

    def _observation(self, native_obs):
        out = {key: np.zeros(space.shape, dtype=space.dtype)
               for key, space in self.observation_space.spaces.items() if key != "instruction"}
        out["rgb"] = np.array(native_obs["rgb"], copy=True)
        out.update({key: deepcopy(value) for key, value in self.adapter.project(native_obs).items()})
        velocity, forward, right, hp, hp_max, stamina, stamina_max, *rest = self.adapter.state()
        grounded, airborne, swimming, climbing, gliding, tod = rest
        out["proprio"] = np.array([
            np.dot(velocity, forward), np.dot(velocity, right), velocity[1],
            hp / max(hp_max, 1e-6), stamina / max(stamina_max, 1e-6),
            grounded, airborne, swimming, climbing, gliding,
            np.sin(tod * 2 * np.pi), np.cos(tod * 2 * np.pi),
        ], np.float32)
        out["modality_mask"] = np.array([name in self.adapter.modalities for name in MODALITIES], np.int8)
        out["command_mask"] = np.array([name in self.adapter.commands for name in COMMANDS], np.int8)
        out["button_mask"] = np.array([name in self.adapter.buttons for name in BUTTONS], np.int8)
        out["swap_mask"] = self.adapter.swap_mask()
        out["control_mask"] = np.array([name in self.adapter.controls for name in CONTROLS], np.int8)
        return out

    def _info(self, native_info, events, terminated, truncated):
        success, progress, metrics = self.adapter.metrics(native_info)
        _, _, _, hp, _, stamina, *_ = self.adapter.state()
        reason = ("success" if success else "death") if terminated else ("time_limit" if truncated else None)
        info = dict(schema_version=SCHEMA_VERSION, environment=self.name, task=self.config.task,
                    seed=self._seed, steps=self.steps, simulated_seconds=float(self.adapter.elapsed()),
                    decision_seconds=self.config.decision_seconds, episode_return=self.episode_return,
                    health=float(hp), stamina=float(stamina), success=success, task_progress=progress,
                    success_defined=success is not None, task_progress_defined=progress is not None,
                    terminated=terminated, truncated=truncated, termination_reason=reason,
                    map_open=bool(native_info.get("map_open", False)),
                    explored_fraction=native_info.get("explored_fraction"),
                    events=jsonable(events), metrics=jsonable(metrics), native=jsonable(native_info))
        if terminated or truncated:
            info["episode"] = {key: info[key] for key in (
                "environment", "task", "seed", "steps", "simulated_seconds", "episode_return", "success",
                "task_progress", "success_defined", "task_progress_defined",
                "terminated", "truncated", "termination_reason")}
        return info

    def render(self):
        if self.steps == 0 and self._needs_reset:
            raise gym.error.ResetNeeded("call reset() before render()")
        return np.array(self.native.render(), copy=True)

    def close(self):
        self.native.close()
        self._needs_reset = True
