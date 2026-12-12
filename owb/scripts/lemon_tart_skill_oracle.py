"""Run the assisted skills in a scripted order (no model) and check what they latch.

Runs the skills in an order that should complete the task and reports, for each
call, the feedback, any error, control steps and the milestones latched. Target
visibility is bypassed here so that only skill execution is tested; the visible
target listing at the start is printed separately.

    MUJOCO_GL=egl python -m owb.scripts.lemon_tart_skill_oracle --seed 1 --no-offscreen

`--trace DIR` records a reference trace from reset: every native 12-D action (a copy
taken before env.step, which edits its argument in place), one row per skill with
the state digest after it, and a manifest with the code commit and the sources'
hashes. `--verify DIR` rebuilds the environment, checks the initial digest, replays
every action and checks the digest after every skill, the final digest and the
milestones; it writes DIR/verification.json.
"""
import argparse
import gzip
import hashlib
import json
import os
import pickle
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRACE_SOURCES = ("owb/tasks/lemon_tart_env.py", "owb/tasks/lemon_tart_flow.py", "owb/tasks/lemon_tart_lock.py",
                 "owb/tasks/lemon_tart_prep.py", "owb/bench/baselines/lemon_tart_skills.py",
                 "owb/bench/baselines/lemon_tart_model.py", "owb/scripts/lemon_tart_full.py",
                 "owb/scripts/lemon_tart_mix.py", "owb/scripts/lemon_tart_oven_lock.py",
                 "owb/scripts/lemon_tart_reference.py", "owb/scripts/lemon_tart_skill_oracle.py")
ACTIONS = "actions.jsonl.gz"


def full_sequence(homes, order, drawers):
    """A correct skill sequence for this episode's homes and knob order (the oracle knows
    both; a model has to find the homes, and the order by trying)."""
    def box(name):
        home = homes[name]
        if home in ("fridge", "dishwasher"):
            return ("fixture", home)
        return ("drawer" if home in drawers else "cabinet", home)

    def S(skill, target, dest=None, direction="none"):
        return (skill, target, dest, direction)

    def fetch(names):
        """Open the home, take each item out, close it."""
        b = box(names[0])
        return [S("open", b)] + [S("take", ("item", n)) for n in names] + [S("close", b)]

    seq = [S("open", box("recipe_card")), S("read", ("item", "recipe_card")), S("close", box("recipe_card"))]
    in_dw = [n for n in ("tart_pan", "bowl", "whisk", "saucepan") if homes[n] == "dishwasher"]
    stored = [n for n in ("knife", "whisk", "flour", "saucepan", "sugar", "bowl") if homes[n] != "dishwasher"]
    for n in stored:
        seq += fetch([n])
    seq += fetch(in_dw) + fetch(["lemon", "butter", "egg"])
    seq += [S("cut", ("item", "butter")), S("cut", ("item", "lemon")),
            S("pour", ("item", "flour"), ("item", "bowl")), S("pour", ("item", "sugar"), ("item", "bowl")),
            S("add", ("half", "butter:1"), ("item", "bowl")), S("stir", ("item", "bowl")),
            S("tip", ("item", "bowl"), ("item", "tart_pan"))]

    def bake():
        return ([S("turn", ("knob", k), None, "up") for k in order]
                + [S("turn", ("knob", k), None, "down") for k in reversed(order)])

    def oven(take):
        return [S("press", ("fixture", "oven_button")), S("open", ("fixture", "oven_door")),
                S("slide", ("fixture", "oven_rack"), None, "out"),
                S("take", ("item", "tart_pan")) if take else S("put", ("item", "tart_pan"), ("fixture", "oven_door")),
                S("close", ("fixture", "oven_door"))]

    seq += oven(take=False) + bake() + oven(take=True)
    seq += [S("pour", ("item", "egg"), ("item", "saucepan")), S("pour", ("item", "sugar"), ("item", "saucepan")),
            S("add", ("half", "lemon:1"), ("item", "saucepan")), S("add", ("half", "butter:0"), ("item", "saucepan")),
            S("stir", ("item", "saucepan")), S("tip", ("item", "saucepan"), ("item", "tart_pan"))]
    seq += oven(take=False) + bake() + oven(take=True)
    for n in ("flour", "sugar"):
        seq += [S("open", box(n)), S("put", ("item", n), box(n)), S("close", box(n))]
    fridge = ("fixture", "fridge")
    seq += [S("open", fridge), S("put", ("item", "egg"), fridge), S("add", ("half", "lemon:0"), fridge), S("close", fridge)]
    dw = ("fixture", "dishwasher")
    seq += [S("open", dw)] + [S("put", ("item", n), dw) for n in ("saucepan", "bowl", "whisk", "knife")]
    seq += [S("close", dw), S("open", dw)]
    for n in ("whisk", "knife", "saucepan", "bowl"):
        if homes[n] != "dishwasher":
            seq += [S("open", box(n)), S("put", ("item", n), box(n)), S("close", box(n))]
    return seq + [S("close", dw)]


def save_state(path, env, skills):
    """Everything a later run needs to continue from here (see load_state)."""
    snap = skills.driver.snapshot()
    snap["prep_cut"] = dict(env.prep.cut)
    snap["homes"] = dict(env.homes)
    with open(path, "wb") as f:
        pickle.dump(snap, f)


def load_state(path, env, skills):
    with open(path, "rb") as f:
        snap = pickle.load(f)
    skills.driver.restore(snap)
    for n, c in snap["prep_cut"].items():
        env.prep._set_cut(n, c)
    env.sim.forward()
    env.baker.sync(env.tracker)
    return snap


def make_env(seed, offscreen=False, horizon=200000):
    from owb.tasks.lemon_tart_env import LemonTart
    env = LemonTart(has_renderer=False, has_offscreen_renderer=offscreen, use_camera_obs=False, seed=seed,
                    flow="full", horizon=horizon, renderer="mujoco")
    env.reset()
    return env


def digest(env):
    """sha256 of the simulator time, qpos and qvel."""
    d = env.sim.data
    return hashlib.sha256(np.concatenate([[d.time], d.qpos, d.qvel]).astype(np.float64).tobytes()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", "owb"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return head, bool(dirty)
    except Exception:
        return None, None


def plain(value):
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path, data):
    Path(path).write_text(json.dumps(plain(data), indent=2, allow_nan=False) + "\n")


def verify_trace(directory, offscreen=False):
    """Replay DIR/actions.jsonl.gz from reset and check it against the recording; writes verification.json."""
    from owb.scripts.lemon_tart_model import milestones
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if sha(directory / ACTIONS) != summary["actions_sha256"]:
        raise RuntimeError("action log hash differs from the summary")
    env = make_env(manifest["seed"], offscreen=offscreen, horizon=manifest["environment_horizon"])
    result = dict(verified=False, seed=manifest["seed"], code_commit=manifest["code_commit"],
                  actions_sha256=summary["actions_sha256"])
    try:
        if digest(env) != manifest["initial_digest"]:
            raise RuntimeError("initial state differs on replay")
        steps = rows = 0
        with gzip.open(directory / ACTIONS, "rt") as f:
            for line in f:
                row = json.loads(line)
                for native in row["native"]:
                    env.step(np.array(native, dtype=np.float64))
                    steps += 1
                rows += 1
                if steps != row["control_step"]:
                    raise RuntimeError(f"row {rows}: control step {steps}, recorded {row['control_step']}")
                if digest(env) != row["digest"]:
                    raise RuntimeError(f"replay diverged by the end of skill {row['i']} (row {rows}, control step {steps})")
                done = sorted(k for k, v in milestones(env).items() if v)
                if done != sorted(row["milestones"]):
                    raise RuntimeError(f"milestones differ after skill {row['i']}: {done} vs {row['milestones']}")
        final = milestones(env)
        if digest(env) != summary["final_digest"]:
            raise RuntimeError("final state differs on replay")
        if final != summary["milestones"]:
            raise RuntimeError("final milestones differ on replay")
        result.update(verified=True, success=all(final.values()), checked_rows=rows, checked_control_steps=steps,
                      checked_state_digests=True, checked_milestones_per_skill=True, final_digest=digest(env),
                      milestones_completed=sum(final.values()), milestones_required=len(final),
                      memory={key: env.evaluator_state().get(key)  # evaluator-only, recomputed on replay
                              for key in ("knob_memory", "working_memory", "spatial_memory")},
                      replayed_utc=datetime.now(timezone.utc).isoformat(),
                      scope="Feasibility and deterministic replay of the scripted skill oracle; "
                            "not evidence of learned planning or memory")
    except RuntimeError as e:
        result["error"] = str(e)
    finally:
        env.close()
    write_json(directory / "verification.json", result)
    return result


def main():
    from owb.bench.baselines import lemon_tart_skills as lts
    from owb.scripts.lemon_tart_model import milestones
    from owb.bench.baselines import lemon_tart_model as ltm

    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=None, help="Stop after this many skills")
    p.add_argument("--retries", type=int, default=2, help="Retries of a skill that failed (not refused)")
    p.add_argument("--save-states", default=None, help="Directory: pickle the state before each skill as sNNN.pkl")
    p.add_argument("--resume", default=None, help="A state pickled by --save-states: start from it")
    p.add_argument("--start", type=int, default=0, help="With --resume: index of the first skill to run")
    p.add_argument("--no-offscreen", action="store_true", help="Build without the offscreen renderer (no GPU)")
    p.add_argument("--trace", default=None, help="Directory: record a reference trace from reset (see the module doc)")
    p.add_argument("--verify", default=None, help="Directory of a trace: replay it and write verification.json")
    args = p.parse_args()
    if args.verify:
        print(json.dumps(verify_trace(args.verify, offscreen=not args.no_offscreen), indent=2), flush=True)
        return
    if args.trace and (args.resume or args.start):
        p.error("--trace records a run from reset: no --resume or --start")
    horizon = 200000
    env = make_env(args.seed, offscreen=not args.no_offscreen, horizon=horizon)
    skills = lts.Skills(env)
    senses = ltm.Senses(env, ltm.Control(env))
    print("visible at start:", skills.targets.listing(), flush=True)
    skills.targets.visible = lambda key: True  # test execution only
    ids = skills.targets.ids
    print("homes:", json.dumps(env.homes), "order:", env.knob_state()["order"], flush=True)
    seq = full_sequence(env.homes, env.knob_state()["order"], {x.name for x in env.drawers})
    steps = 0
    raw = env.step
    natives = []
    initial = digest(env)

    def counted(a):
        nonlocal steps
        steps += 1
        if args.trace:
            natives.append(np.asarray(a, dtype=np.float64).tolist())  # before the step edits it
        return raw(a)

    env.step = counted
    stream = None
    if args.trace:
        out = Path(args.trace)
        out.mkdir(parents=True, exist_ok=True)
        commit, dirty = git_commit()
        manifest = dict(task="lemon_tart", flow="full", milestones_required=len(milestones(env)), seed=args.seed,
                        policy="scripted skill oracle (owb.scripts.lemon_tart_skill_oracle.full_sequence)",
                        retries_per_skill=args.retries, target_visibility="bypassed (execution only)",
                        environment=dict(cls="owb.tasks.lemon_tart_env.LemonTart", flow="full", seed=args.seed,
                                         horizon=horizon, renderer="mujoco", has_offscreen_renderer=not args.no_offscreen),
                        environment_horizon=horizon, world_seed=getattr(__import__("owb.tasks.lemon_tart_env", fromlist=["WORLD_SEED"]), "WORLD_SEED", None),
                        homes=dict(env.homes), knob_order=list(env.knob_state()["order"]),
                        action_dim=int(np.asarray(env.action_spec[0]).shape[0]), control_hz=float(env.control_freq),
                        initial_digest=initial, code_commit=commit, code_dirty=dirty,
                        sources={q: sha(ROOT / q) for q in TRACE_SOURCES},
                        actions_file=ACTIONS, recorded_utc=datetime.now(timezone.utc).isoformat())
        write_json(out / "manifest.json", manifest)
        stream = gzip.open(out / ACTIONS, "wt")

    def record(i, retry, skill, target, dest, direction, said):
        if stream is None:
            return
        done = [k for k, v in milestones(env).items() if v]
        stream.write(json.dumps(dict(i=i, retry=retry, skill=skill, target=list(target), destination=list(dest) if dest else None,
                                     direction=direction, feedback=said, error=skills.last_error, control_step=steps,
                                     native=natives, milestones=done, digest=digest(env)), allow_nan=False) + "\n")
        natives.clear()
    if args.resume:
        load_state(args.resume, env, skills)
        senses.resync()  # built at reset: the restored state's events have already been reported
    if args.save_states:
        os.makedirs(args.save_states, exist_ok=True)
    for i, (skill, target, dest, direction) in enumerate(seq[:args.steps or len(seq)]):
        if i < args.start:
            continue
        if args.save_states:
            save_state(os.path.join(args.save_states, f"s{i:03d}.pkl"), env, skills)
        action = dict(skill=skill, target=ids[target], destination=ids[dest] if dest else 0, direction=direction)
        t0, s0 = time.time(), steps
        said = skills.run(action) + senses.update()
        record(i, 0, skill, target, dest, direction, said)
        for retry in range(args.retries):  # a model would try again too
            if not skills.last_error or skills.last_error.startswith("refused"):
                break
            print(json.dumps(dict(i=i, retry=retry + 1, error=skills.last_error)), flush=True)
            said = skills.run(action) + senses.update()
            record(i, retry + 1, skill, target, dest, direction, said)
        done = [k for k, v in milestones(env).items() if v]
        print(json.dumps(dict(i=i, skill=skill, target=target[1], dest=dest[1] if dest else None,
                              direction=direction, feedback=said, error=skills.last_error,
                              control_steps=steps - s0, wall=round(time.time() - t0, 1),
                              milestones=len(done), latest=done[-1] if done else None)), flush=True)
    print("final milestones:", {k: v for k, v in milestones(env).items()}, flush=True)
    print("knob_memory:", json.dumps(env.evaluator_state()["knob_memory"]), flush=True)
    if stream is not None:
        stream.close()
        final = milestones(env)
        ev = env.evaluator_state()
        summary = dict(seed=args.seed, success=all(final.values()), milestones=final,
                       milestones_completed=sum(final.values()), milestones_required=len(final),
                       control_steps=steps, simulated_seconds=float(env.sim.data.time), skills_run=len(seq),
                       final_digest=digest(env), actions_sha256=sha(out / ACTIONS),
                       knob_memory=ev.get("knob_memory"), working_memory=ev.get("working_memory"),
                       spatial_memory=ev.get("spatial_memory"), knobs=env.knob_state())
        write_json(out / "summary.json", summary)
        print("trace written to", out, flush=True)


if __name__ == "__main__":
    main()
