"""Exact snapshots of a running lemon tart (the guest dessert's version-3 checkpoints,
owb/scripts/guest_dessert_checkpoint.py on yirantao/guest-dessert, made generic).

`snapshot(bench)` keeps everything a LemonTartBenchEnv needs to continue bit for bit in a
fresh process built with the same seed; `restore(snap, bench)` writes it back into a freshly
reset one. `snapshot` only reads.

- **MuJoCo.** Every fixed-size MjData array as the last control step left it (qpos, qvel,
  act, ctrl, the warm start, eq_active, applied forces, mocap, and the derived data: poses,
  forces...), `time`, and the contacts; every MjModel array except geometry and names
  (`MODEL_SKIP`), so model flags the task changes at run time (welds, colours, contact
  bits, gravity compensation) come back. `restore` writes the state, runs mj_forward to
  rebuild the arena (contacts, constraint rows) for it, then puts the derived arrays and
  the contacts back exactly as they were: after mj_step they still describe the state one
  substep earlier, and a restore that only ran mj_forward would show the next decision
  slightly different numbers.
- **Python.** The task-side state outside MuJoCo (the tracker, the oven clock and lock, the
  knob order, the prep kit's cut flags, the baker; the middle interface's held object,
  pins, warm start, controller goals, counters and diagnostics; robosuite's clock, robot
  buffers, controllers' goals and the observables' sampling state) is found by walking the
  object graph from the bench environment: every attribute that is plain data (builtins,
  numpy arrays that own their memory, numpy random generators) is kept by its attribute
  path, and objects are walked into (`_walk`). Handles are left alone: MuJoCo and binding
  objects, renderers, XML, functions, and numpy views into simulator memory.

The bench environment's own episode fields (`BENCH_SKIP`: config, checkpoint, episode clock)
are not restored: a checkpoint start begins a new episode at that state.
"""
from __future__ import annotations

import copy
import types

import numpy as np

VERSION = 1
MODEL_SKIP = ("mesh_", "tex_", "hfield_", "skin_", "flex_", "names", "paths", "text_", "tuple_", "key_",
              "name_", "bvh_", "oct_", "plugin")
DATA_SKIP_PREFIXES = ("efc_", "bvh_", "maxuse_")
DATA_SKIP = ("plugin_data", "plugin_state", "plugin")
CONTACT_FIELDS = ("dist", "pos", "frame", "includemargin", "friction", "solref", "solreffriction", "solimp", "mu",
                  "H", "dim", "geom1", "geom2", "geom", "flex", "elem", "vert", "exclude", "efc_address")
# attribute names that hold handles or models, never walked or kept
SKIP_NAMES = frozenset(("sim", "model", "data", "m", "d", "mm", "dd", "_model", "_data", "viewer", "renderer",
                        "_renderer", "mjpy_model", "_pre_action", "_xml", "xml", "worldbody", "root"))
SKIP_MODULES = ("mujoco", "robosuite.utils.binding_utils", "robosuite.renderers", "robosuite.utils.mjmod", "xml",
                "OpenGL", "glfw", "egl", "threading", "logging", "_io", "io")
BENCH_SKIP = frozenset(("cfg", "checkpoint", "t0", "elapsed", "seed", "info", "_rgb"))
# caches keyed by id(the MjModel) or (name, id) (lemon_tart_env.vessel_geometry,
# guest_dessert_prep.saucepan_geometry): an id is only good in the process that took the snapshot,
# so restore re-keys them to the restoring env's model. (Missed, the cache is rebuilt from the
# model, and for a vessel held at the checkpoint, its contacts off, that finds no collision geoms:
# guest seed 23, checkpoint 9.)
MODEL_KEYED = ("_vessel_cache", "_pan_geo")


def _external(a):
    """A numpy array whose memory belongs to something else (a view into MjData, say)."""
    b = a
    while isinstance(b, np.ndarray) and b.base is not None:
        b = b.base
    return not isinstance(b, np.ndarray)


def _plain(v, depth=0):
    if depth > 16:
        return False
    if isinstance(v, np.ndarray):
        return v.dtype != object and not _external(v)
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes, np.generic, np.random.Generator,
                                   np.random.RandomState, range)):
        return True
    if isinstance(v, (list, tuple, set, frozenset)):
        return all(_plain(x, depth + 1) for x in v)
    if isinstance(v, dict):
        return all(_plain(k, depth + 1) and _plain(x, depth + 1) for k, x in v.items())
    return False


def _walkable(v):
    if isinstance(v, (types.ModuleType, types.FunctionType, types.MethodType, types.BuiltinFunctionType, type,
                      types.GeneratorType)):
        return False
    module = type(v).__module__ or ""
    if module.startswith(SKIP_MODULES):
        return False
    return hasattr(v, "__dict__")


def _items(obj):
    """(key, value) children of an object or a container of objects."""
    if isinstance(obj, dict):
        return list(obj.items())
    if isinstance(obj, (list, tuple)):
        return list(enumerate(obj))
    return list(vars(obj).items())


def _walk(obj, path, visit, seen, skip=frozenset()):
    """Call visit(path, obj, key, value) for every plain child; descend into objects and into
    containers that hold objects. Each object is visited once, at its first path."""
    if id(obj) in seen:
        return
    seen.add(id(obj))
    for key, value in _items(obj):
        if isinstance(key, str) and (key in SKIP_NAMES or key in skip):
            continue
        if _plain(value):
            visit(path, obj, key, value)
        elif isinstance(value, (dict, list, tuple)) and (not isinstance(value, dict)
                                                         or all(_plain(k) for k in value)):
            _walk(value, path + (key,), visit, seen)
        elif _walkable(value):
            _walk(value, path + (key,), visit, seen)


def _data_names(d):
    out = []
    for name in dir(d):
        if name.startswith("_") or name in DATA_SKIP or name.startswith(DATA_SKIP_PREFIXES) or "island" in name:
            continue
        try:
            v = getattr(d, name)
        except Exception:
            continue
        if isinstance(v, np.ndarray):
            out.append(name)
    return out


def _model_names(m):
    out = []
    for name in dir(m):
        if name.startswith("_") or name.startswith(MODEL_SKIP):
            continue
        try:
            v = getattr(m, name)
        except Exception:
            continue
        if isinstance(v, np.ndarray):
            out.append(name)
    return out


def snapshot(bench):
    """Everything needed to continue `bench` (a LemonTartBenchEnv) from here. Reads only."""
    env = bench.env
    m, d = env.sim.model._model, env.sim.data._data
    python = {}

    def visit(path, obj, key, value):
        python.setdefault(path, {})[key] = value

    _walk(bench, (), visit, set(), skip=BENCH_SKIP)
    python = copy.deepcopy(python)  # one copy: values shared between objects stay shared
    contact = d.contact
    return dict(version=VERSION, seed=bench.seed, time=float(d.time),
                model={k: np.array(getattr(m, k)) for k in _model_names(m)},
                data={k: np.array(getattr(d, k)) for k in _data_names(d)}, ncon=int(d.ncon),
                contacts={k: np.array(getattr(contact, k)) for k in CONTACT_FIELDS if hasattr(contact, k)},
                python=python)


def restore(snap, bench):
    """Write a snapshot back into a freshly built and reset LemonTartBenchEnv of the same seed,
    with its middle interface built and nothing else run yet: as `LemonTartBenchEnv.reset` does
    for a checkpoint start (owb/scripts/lemon_tart_middle_checkpoints.py), the path that is
    checked bit for bit. (Restoring into an episode that has already been observed, after its
    first observation was built, is not exact: some state outside this walk differs.) Returns
    the number of attributes restored."""
    if snap.get("version") != VERSION:
        raise RuntimeError(f"snapshot version {snap.get('version')}, expected {VERSION}")
    if snap.get("seed") not in (None, bench.seed):
        raise RuntimeError(f"snapshot of seed {snap['seed']} into an environment of seed {bench.seed}")
    env = bench.env
    python, done = copy.deepcopy(snap["python"]), set()  # one copy, as in snapshot
    model_id = id(env.sim.model._model)

    def rekey(k):
        if isinstance(k, int):
            return model_id
        if isinstance(k, tuple) and len(k) == 2 and isinstance(k[1], int):
            return (k[0], model_id)
        return k

    for attrs in python.values():
        for key in MODEL_KEYED:
            if isinstance(attrs.get(key), dict):
                attrs[key] = {rekey(k): v for k, v in attrs[key].items()}

    def visit(path, obj, key, value):
        saved = python.get(path)
        if saved is None or key not in saved or isinstance(obj, tuple):
            return  # a tuple's plain items are kept with the tuple's owner
        _set(obj, key, saved[key])
        done.add((path, key))

    _walk(bench, (), visit, set(), skip=BENCH_SKIP)
    # what the fresh run holds as an object or not at all where the snapshot had plain data
    # (a record that is None at reset, say): set at its path
    for path, attrs in python.items():
        obj = _at(bench, path)
        if obj is None or isinstance(obj, tuple):
            continue
        for key, value in attrs.items():
            if (path, key) not in done:
                _set(obj, key, value)
                done.add((path, key))
    m, d = env.sim.model._model, env.sim.data._data
    for k, v in snap["model"].items():
        target = getattr(m, k, None)
        if isinstance(target, np.ndarray) and target.shape == v.shape:
            target[...] = v
    _put_data(d, snap)
    d.time = snap["time"]
    env.sim.forward()  # the arena (contacts, constraint rows) for the restored state and model
    _put_data(d, snap)
    d.ncon = snap["ncon"]
    for k, v in snap["contacts"].items():
        getattr(d.contact, k)[...] = v
    return len(done)


def _set(obj, key, value):
    if isinstance(obj, (dict, list)):
        obj[key] = value
    else:
        setattr(obj, key, value)


def _at(root, path):
    obj = root
    for key in path:
        try:
            obj = obj[key] if isinstance(obj, (dict, list, tuple)) else getattr(obj, key)
        except (KeyError, IndexError, AttributeError, TypeError):
            return None
    return obj


def _put_data(d, snap):
    for k, v in snap["data"].items():
        target = getattr(d, k, None)
        if isinstance(target, np.ndarray) and target.shape == v.shape:
            target[...] = v
