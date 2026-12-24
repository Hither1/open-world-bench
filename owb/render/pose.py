"""What the traveler is doing, for presentation renders only.

The traveler model has a walk cycle and a glide pose; without more, every
command (operate a lever, drag a weight, strike, eat) is drawn as standing
still. A replay names the command it has just applied with ``note``; ``of``
turns that and the agent's physical state into a pose for
``owb.render.models.traveler``. Nothing here is read by the simulation or by
policy observations, and nothing is stored on the agent (its fields are part
of the state digest).
"""
from __future__ import annotations

REACH = "reach"            # one arm toward what the traveler faces
TWO_HAND = "two_hand"      # both hands on a control, a part or cargo
PULL = "pull"              # braced, both hands low: gripping and dragging
STRIKE = "strike"          # blade raised
EAT = "eat"                # hand to mouth
CROUCH = "crouch"          # kneel and reach down: picking up, cooking
SHOULDER = "shoulder"      # hand to the pack: equip and stow
CALL = "call"              # hand to mouth, head up: whistle

GESTURES = dict(
    interact=REACH, inspect=REACH, feed=REACH, ride=REACH, use=REACH, ascend=REACH, cancel=REACH,
    operate=TWO_HAND, install=TWO_HAND, drop=TWO_HAND, mount=TWO_HAND, turn_part=TWO_HAND,
    load=TWO_HAND, unload=TWO_HAND, reverse=TWO_HAND, release=TWO_HAND, place=TWO_HAND, rotate=TWO_HAND,
    grip=PULL, drag=PULL, haul=PULL, grab=PULL,
    attack=STRIKE, eat=EAT, whistle=CALL,
    pick=CROUCH, take=CROUCH, cook=CROUCH, cache=CROUCH, retrieve=CROUCH,
    equip=SHOULDER, stow=SHOULDER,
)


def note(env, command):
    """Record the command a replay has just applied (index or name)."""
    name = env.commands[command] if not isinstance(command, str) else command
    env.presentation_command = (name, int(env.steps))


def gesture(env):
    """The gesture of the command applied on this very step, if any."""
    name, step = getattr(env, "presentation_command", (None, -1))
    return GESTURES.get(name) if step == int(env.steps) else None


def _climb_pose(env, agent):
    """Wall-hugging climbing pose: faces into the cliff normal, anchors limb
    phase to rock displacement, and holds a braced stance when hanging still."""
    import numpy as np
    vel = getattr(agent, "vel", None)
    pos = getattr(agent, "pos", None)
    speed = float(np.linalg.norm(vel)) if vel is not None else 1.0
    hanging = (vel is not None) and (speed < 0.12)
    if pos is not None:
        t = float(pos[1]) * 4.5 + (float(pos[0]) + float(pos[2])) * 1.4
    else:
        t = float(env.elapsed) * 6.0
    wall_yaw = None
    world = getattr(env, "world", None)
    if world is not None and pos is not None:
        try:
            from ..physics import collide as C
            cfg = getattr(getattr(env, "cfg", None), "sim_cfg", None)
            radius = float(getattr(cfg, "agent_radius", 0.35))
            height = float(getattr(cfg, "agent_height", 1.75))
            center = np.asarray(pos, np.float64) + np.array((0.0, height * 0.5, 0.0))
            half = np.array((radius, height * 0.5, radius), np.float64)
            hit, wall_n, _ = C.wall_contact(world, center, half)
            if hit and np.hypot(wall_n[0], wall_n[2]) > 0.1:
                wall_yaw = float(np.arctan2(-wall_n[2], -wall_n[0]))
        except Exception:
            wall_yaw = None
    return dict(kind="climb", pitch=float(agent.pitch), t=t, hanging=hanging, wall_yaw=wall_yaw)


def of(env):
    """Pose for models.traveler, or None for the plain walk cycle."""
    agent = env.agent
    if agent.gliding:
        return None                                   # the glide pose is the model's own
    kind = gesture(env)
    if kind is None:
        if getattr(agent, "climbing", False): return _climb_pose(env, agent)
        elif getattr(agent, "in_water", False): kind = "swim"
        elif not getattr(agent, "on_ground", True) and abs(float(agent.vel[1])) > 1.0: kind = "air"
        elif getattr(agent, "sprinting", False): kind = "sprint"
    if kind is None:
        return None
    return dict(kind=kind, pitch=float(agent.pitch), t=float(env.elapsed) * 6.0)


# ---------------------------------------------------------------- Sparshoal
#: Action buttons a Sparshoal figure is drawn doing, strongest first
#: (open_world_bench.render.meshes._humanoid).
SPARSHOAL_GESTURES = ("burst", "skill", "attack", "interact")


def note_sparshoal(env, buttons):
    """Record the buttons a replay has just applied (the action's ``buttons``
    vector, in open_world_bench.env.PARTY_BUTTONS order)."""
    from open_world_bench.env import PARTY_BUTTONS
    pressed = {name for name, on in zip(PARTY_BUTTONS, buttons) if on}
    name = next((g for g in SPARSHOAL_GESTURES if g in pressed), None)
    env.presentation_command = (name, int(env.steps))


def sparshoal_gesture(env):
    """The gesture of the action applied on this very step, if any."""
    name, step = getattr(env, "presentation_command", (None, -1))
    return name if step == int(env.steps) else None
