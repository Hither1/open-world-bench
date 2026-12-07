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
VERSION = 1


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


def snapshot(env, skills):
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
    snap["driver_extra"] = {"said": list(getattr(skills.driver, "said", []) or [])}
    snap["seed"] = env.seed
    return snap


def restore(snap, env, skills):
    env = raw_env(env)
    if snap.get("version") != VERSION:
        raise RuntimeError(f"checkpoint version {snap.get('version')}, expected {VERSION}")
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
    if hasattr(skills.driver, "said"):
        skills.driver.said = list(snap.get("driver_extra", {}).get("said", []))
    env._flow_state_at = None
    env._sense_cache = env._sense_cache  # ids are per model: kept
    env.sim.forward()
    view = getattr(skills, "env", None)
    if view is not None and hasattr(view, "_cache"):
        object.__setattr__(view, "_cache", (None, None))
    env._sense_flow()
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
