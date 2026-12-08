"""Checkpoints of a guest-dessert episode: everything needed to continue a run from here,
in this process or in a new one built with the same seed (spec, Phase 6).

The lemon tart's `Driver.snapshot` keeps the MuJoCo state (time, qpos, qvel), the tracker,
the arm and part controllers' goals, the oven's clock and the driver's own state. The guest
dessert has more state outside MuJoCo's qpos and qvel, and all of it is saved here:

- **Model flags changed at run time** (`MODEL_ARRAYS`): bodies frozen under the floor (mixed
  grains and pieces, unused lumps, cleared name cards) and sleeping grains lose their contacts
  and get gravity compensation; lumps are coloured by kind; the baker draws crusts, fillings
  and garnishes by geom alpha. The whole arrays are copied: the model is built the same way
  for the same seed, so they line up in a new process.
- **Data beyond qpos/qvel** (`DATA_ARRAYS`): the welds' `eq_active` (a cut piece's weld is
  off), the warm start, controls and applied forces, so a restored step is the same step.
- **Python state** (`OBJECTS`, `ENV_ATTRS`): the Mixer (made lumps, pending lumps, frozen
  bodies' original flags), the GuestBaker (what is drawn), the lemon tart's Baker, the
  GuestPrepKit (cut flags, grain sleep and frozen grains), the knob order and the oven lock;
  the environment's watch state (time of day, break, door re-arming for openings and for
  peeks, the held name card and its pickup, the recipe channel, the logs, consumed units,
  cleared cards, drops); the chef's own state (a held pan or card, caches); the driver's.

`save(path, env, skills)` / `load(path, env, skills)`; `snapshot` / `restore` in memory.

**Bit-identical continuation, and a pure observer.** After a control step MuJoCo's derived data
(body and site poses, contacts, forces) still describe the state *before* the last physics substep:
mj_step computes them, then integrates. A restore that only rebuilds them at the restored state
(mj_forward) shows a skill the state 2 ms later than the uninterrupted run did, and its next
action differs in the last bits. So `snapshot` also keeps the derived data exactly as they are
(`_derived`: every fixed-size MjData array, the contacts, and the flow state the environment sensed
from them), and `restore` puts them back after its own mj_forward instead of sensing again. The
run that took the checkpoint and every restore of it then continue bit for bit (same state digest
after every step; `tests/test_guest_dessert_checkpoint_exact.py`), and `snapshot` only reads:
it changes nothing in the running environment, so a skill run that takes checkpoints
(`guest_dessert_skill_oracle --save-states`) is the same run as one that takes none.
Also saved: the robosuite clock `cur_time`, the robot's recent-value buffers and the
observables' sampling state (observations only), and the driver's last `info` and its log.

Versions: 3 (this). 2 was written by a snapshot that first settled the running environment
(`settle`: one mj_forward, the warm start kept, the flow sensed again), so its restore settles
too; 1 (no robosuite buffers, no derived data) restores as before, also settling. A settle
changes no dynamics (the next step begins with its own mj_forward at the same state and warm
start), only what a scripted skill reads before that step.
"""
from __future__ import annotations

import copy
import pickle

import numpy as np

MODEL_ARRAYS = ("geom_contype", "geom_conaffinity", "body_gravcomp", "geom_rgba")
DATA_ARRAYS = ("eq_active", "qacc_warmstart", "ctrl", "act", "qfrc_applied", "xfrc_applied", "mocap_pos",
               "mocap_quat")
# attribute holders on the environment: name -> attributes that are handles, not state
OBJECTS = {"mixer": ("env", "_ids", "_frozen_key"), "guest_baker": ("env",), "baker": ("env",),
           "_guest_prep": ("env", "_ids"), "knob_order": ("env",), "oven_lock": ("env",)}
ENV_ATTRS = ("time_of_day", "consumed_units", "cleared_cards", "break_step", "_break_now", "_door_armed",
             "_peek_armed", "base_room", "_pickup", "_card_text", "_recipe_seen", "log", "_dropped_seen",
             "decision_count", "homes")
CHEF_SKIP = ("d", "env", "view", "driver")
# robosuite's per-robot buffers of recent values (observations; restored for exactness)
ROBOT_BUFFERS = ("recent_qpos", "recent_actions", "recent_torques", "recent_ee_forcetorques", "recent_ee_pose",
                 "recent_ee_vel", "recent_ee_vel_buffer", "recent_ee_acc")
# MjData arrays that live in the arena (sized per step: contacts, constraints, islands) or only
# serve visualisation and profiling: not saved with the fixed-size derived data
ARENA_PREFIXES = ("efc_", "bvh_", "maxuse_")
ARENA_PARTS = ("island",)
SKIP_DATA = ("plugin_data",)
CONTACT_FIELDS = ("dist", "pos", "frame", "includemargin", "friction", "solref", "solreffriction", "solimp", "mu",
                  "H", "dim", "geom1", "geom2", "geom", "flex", "elem", "vert", "exclude", "efc_address")
VERSION = 3


def _plain(v, depth=0):
    """Data only (builtins, numpy, numpy Generators), nothing that refers to the simulator."""
    if depth > 12:
        return False
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes, np.generic, np.ndarray,
                                   np.random.Generator)):
        return True
    if isinstance(v, (list, tuple, set, frozenset)):
        return all(_plain(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return all(_plain(k, depth + 1) and _plain(x, depth + 1) for k, x in v.items())
    return False


def _attrs(obj, skip=()):
    out = {}
    for k, v in vars(obj).items():
        if k in skip:
            continue
        if not _plain(v):
            continue
        out[k] = copy.deepcopy(v)
    return out


def raw_env(env):
    return getattr(env, "_env", env)  # an EnvView or the environment


def settle(env, warmstart=None):
    """mj_forward at the current state, keeping the warm start (or setting `warmstart`), then
    the flow state sensed afresh: the derived data become a function of the saved state alone.
    Changes no dynamics. Used only to restore version 1 and 2 checkpoints (module docstring)."""
    env = raw_env(env)
    d = env.sim.data._data
    w = np.array(d.qacc_warmstart) if warmstart is None else np.asarray(warmstart)
    env.sim.forward()
    d.qacc_warmstart[...] = w
    env._flow_state_at = None
    env._sense_flow()


def _derived_names(d):
    out = []
    for name in dir(d):
        if name.startswith("_") or name in SKIP_DATA or name.startswith(ARENA_PREFIXES):
            continue
        if any(part in name for part in ARENA_PARTS):
            continue
        try:
            v = getattr(d, name)
        except Exception:
            continue
        if isinstance(v, np.ndarray):
            out.append(name)
    return out


def _derived(env):
    """The MjData as the last step left it (module docstring): fixed-size arrays, contacts and the
    sensed flow state. Read only."""
    d = env.sim.data._data
    contact = d.contact
    out = {"arrays": {k: np.array(getattr(d, k)) for k in _derived_names(d)},
           "ncon": int(d.ncon),
           "contacts": {k: np.array(getattr(contact, k)) for k in CONTACT_FIELDS if hasattr(contact, k)}}
    at = getattr(env, "_flow_state_at", None)
    out["flow_at"] = at
    out["flow"] = copy.deepcopy(getattr(env, "_flow_state", None)) if at is not None else None
    return out


def _put_derived(env, saved):
    """After a restore's mj_forward: the derived data back as the run that took the checkpoint had them."""
    d = env.sim.data._data
    for k, v in saved["arrays"].items():
        target = getattr(d, k, None)
        if isinstance(target, np.ndarray) and target.shape == v.shape:
            target[...] = v
    # contacts sit at the start of the arena; the constraint rows after them are rebuilt by the
    # next step's mj_forward (they are not read between steps)
    d.ncon = saved["ncon"]
    contact = d.contact
    for k, v in saved["contacts"].items():
        getattr(contact, k)[...] = v
    if saved["flow_at"] is not None:
        env._flow_state = copy.deepcopy(saved["flow"])
        env._flow_state_at = saved["flow_at"]
    else:
        env._flow_state_at = None


def _robot_state(env):
    out = []
    for robot in env.robots:
        bufs = {}
        for name in ROBOT_BUFFERS:
            b = getattr(robot, name, None)
            if isinstance(b, dict):
                bufs[name] = {k: _attrs(v) for k, v in b.items()}
            elif b is not None:
                bufs[name] = _attrs(b)
        out.append(bufs)
    return out


def _observable_state(env):
    obs = getattr(env, "_observables", {}) or {}
    return {k: {a: copy.deepcopy(getattr(o, a)) for a in ("_current_observed_value", "_time_since_last_sample",
                                                           "_current_delay", "_sampled") if hasattr(o, a)}
            for k, o in obs.items()}


def snapshot(env, skills):
    """Everything needed to continue from here (module docstring). Reads only: the running
    environment is left exactly as it was."""
    env = raw_env(env)
    snap = skills.driver.snapshot()
    m, d = env.sim.model._model, env.sim.data._data
    snap["version"] = VERSION
    snap["model"] = {k: np.array(getattr(m, k)) for k in MODEL_ARRAYS}
    snap["data"] = {k: np.array(getattr(d, k)) for k in DATA_ARRAYS}
    snap["objects"] = {}
    for name, skip in OBJECTS.items():
        obj = getattr(env, name, None)
        if obj is not None:
            snap["objects"][name] = _attrs(obj, skip)
    snap["env"] = {k: copy.deepcopy(getattr(env, k)) for k in ENV_ATTRS if hasattr(env, k)}
    snap["chef"] = _attrs(skills.chef, CHEF_SKIP)
    snap["driver_extra"] = {"said": list(getattr(skills.driver, "said", []) or []),
                            "info": copy.deepcopy(getattr(skills.driver, "info", None)),
                            "log": copy.deepcopy(getattr(skills.driver, "log", None))}
    snap["robosuite"] = {"cur_time": env.cur_time, "robots": _robot_state(env), "observables": _observable_state(env),
                         "obs_cache": copy.deepcopy(getattr(env, "_obs_cache", None))}
    snap["derived"] = _derived(env)
    snap["seed"] = env.seed
    return snap


def restore(snap, env, skills):
    env = raw_env(env)
    version = snap.get("version")
    if version not in (1, 2, VERSION):  # version 1: no robosuite buffers (restored as they are)
        raise RuntimeError(f"checkpoint version {version}, expected {VERSION}")
    if snap.get("seed") not in (None, env.seed):
        raise RuntimeError(f"checkpoint of seed {snap['seed']} into an environment of seed {env.seed}")
    skills.driver.restore(snap)
    m, d = env.sim.model._model, env.sim.data._data
    for k, v in snap["model"].items():
        getattr(m, k)[...] = v
    for k, v in snap["data"].items():
        getattr(d, k)[...] = v
    for name, attrs in snap["objects"].items():
        obj = getattr(env, name)
        for k, v in attrs.items():
            setattr(obj, k, copy.deepcopy(v))
    if getattr(env, "mixer", None) is not None:
        env.mixer._frozen_key = m  # the frozen flags were set in this model now (restored above)
    for k, v in snap["env"].items():
        setattr(env, k, copy.deepcopy(v))
    for k, v in snap["chef"].items():
        setattr(skills.chef, k, copy.deepcopy(v))
    extra = snap.get("driver_extra", {})
    if hasattr(skills.driver, "said"):
        skills.driver.said = list(extra.get("said", []))
    for k in ("info", "log"):
        if extra.get(k) is not None and hasattr(skills.driver, k):
            setattr(skills.driver, k, copy.deepcopy(extra[k]))
    rs = snap.get("robosuite")
    if rs is not None:
        env.cur_time = rs["cur_time"]
        for robot, bufs in zip(env.robots, rs["robots"]):
            for name, attrs in bufs.items():
                b = getattr(robot, name)
                for target, values in ((b[k], v) for k, v in attrs.items()) if isinstance(b, dict) else ((b, attrs),):
                    for a, v in values.items():
                        setattr(target, a, copy.deepcopy(v))
        for k, attrs in rs["observables"].items():
            o = env._observables.get(k)
            if o is not None:
                for a, v in attrs.items():
                    setattr(o, a, copy.deepcopy(v))
        if rs.get("obs_cache") is not None:
            env._obs_cache = copy.deepcopy(rs["obs_cache"])
    env._sense_cache = env._sense_cache  # ids are per model: kept
    view = getattr(skills, "env", None)
    if view is not None and hasattr(view, "_cache"):
        object.__setattr__(view, "_cache", (None, None))
    if version >= 3:
        env.sim.forward()  # the arena (contacts, constraint rows) for the restored state and model flags
        _put_derived(env, snap["derived"])
    else:  # written by a settling snapshot (version 2) or before the exact restore (version 1)
        settle(env, warmstart=snap["data"]["qacc_warmstart"])
    return snap


def save(path, env, skills, extra=None):
    snap = snapshot(env, skills)
    if extra:
        snap["extra"] = extra
    tmp = f"{path}.partial"
    with open(tmp, "wb") as f:
        pickle.dump(snap, f, protocol=pickle.HIGHEST_PROTOCOL)
    import os

    os.replace(tmp, path)
    return snap


def load(path, env, skills):
    with open(path, "rb") as f:
        snap = pickle.load(f)
    restore(snap, env, skills)
    return snap
