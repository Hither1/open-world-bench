"""Check the assisted skills with a scripted sequence (no model) on seed 1.

Runs the skills in an order that should complete the task and reports, for each
call, the feedback, any error, control steps and the milestones latched. Target
visibility is bypassed here so that only skill execution is tested; the visible
target listing at a few poses is printed separately.

    MUJOCO_GL=egl python -m owb.scripts.lemon_tart_skill_oracle --until tools_restored
"""
import argparse
import os
import pickle
import json
import time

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


def main():
    from owb.bench.baselines import lemon_tart_skills as lts
    from owb.scripts.lemon_tart_model import build_env, milestones
    from owb.bench.baselines import lemon_tart_model as ltm

    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=None, help="Stop after this many skills")
    p.add_argument("--retries", type=int, default=2, help="Retries of a skill that failed (not refused)")
    p.add_argument("--save-states", default=None, help="Directory: pickle the state before each skill as sNNN.pkl")
    p.add_argument("--resume", default=None, help="A state pickled by --save-states: start from it")
    p.add_argument("--start", type=int, default=0, help="With --resume: index of the first skill to run")
    p.add_argument("--no-offscreen", action="store_true", help="Build without the offscreen renderer (no GPU)")
    args = p.parse_args()
    if args.no_offscreen:
        from owb.tasks.lemon_tart_env import LemonTart
        env = LemonTart(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=args.seed,
                        flow="full", horizon=200000, renderer="mujoco")
        env.reset()
    else:
        env = build_env(args.seed, 200000)
    skills = lts.Skills(env)
    senses = ltm.Senses(env, ltm.Control(env))
    print("visible at start:", skills.targets.listing(), flush=True)
    skills.targets.visible = lambda key: True  # test execution only
    ids = skills.targets.ids
    print("homes:", json.dumps(env.homes), "order:", env.knob_state()["order"], flush=True)
    seq = full_sequence(env.homes, env.knob_state()["order"], {x.name for x in env.drawers})
    steps = 0
    raw = env.step

    def counted(a):
        nonlocal steps
        steps += 1
        return raw(a)

    env.step = counted
    if args.resume:
        load_state(args.resume, env, skills)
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
        for retry in range(args.retries):  # a model would try again too
            if not skills.last_error or skills.last_error.startswith("refused"):
                break
            print(json.dumps(dict(i=i, retry=retry + 1, error=skills.last_error)), flush=True)
            said = skills.run(action) + senses.update()
        done = [k for k, v in milestones(env).items() if v]
        print(json.dumps(dict(i=i, skill=skill, target=target[1], dest=dest[1] if dest else None,
                              direction=direction, feedback=said, error=skills.last_error,
                              control_steps=steps - s0, wall=round(time.time() - t0, 1),
                              milestones=len(done), latest=done[-1] if done else None)), flush=True)
    print("final milestones:", {k: v for k, v in milestones(env).items()}, flush=True)
    print("knob_memory:", json.dumps(env.evaluator_state()["knob_memory"]), flush=True)


if __name__ == "__main__":
    main()
