"""Check the assisted skills with a scripted sequence (no model) on seed 1.

Runs the skills in an order that should complete the task and reports, for each
call, the feedback, any error, control steps and the milestones latched. Target
visibility is bypassed here so that only skill execution is tested; the visible
target listing at a few poses is printed separately.

    MUJOCO_GL=egl python -m owb.scripts.lemon_tart_skill_oracle --until tools_restored
"""
import argparse
import json
import time

SEQUENCE = (
    # (skill, target, destination, direction); targets are (class, name) keys
    ("open", ("drawer", "stack_4_main_group_2"), None, "none"),
    ("read", ("item", "recipe_card"), None, "none"),
    ("close", ("drawer", "stack_4_main_group_2"), None, "none"),
    ("open", ("drawer", "stack_1_main_group_2"), None, "none"),
    ("take", ("item", "knife"), None, "none"),
    ("close", ("drawer", "stack_1_main_group_2"), None, "none"),
    ("open", ("drawer", "stack_1_main_group_3"), None, "none"),
    ("take", ("item", "whisk"), None, "none"),
    ("close", ("drawer", "stack_1_main_group_3"), None, "none"),
    ("open", ("cabinet", "cab_main_main_group"), None, "none"),
    ("take", ("item", "flour"), None, "none"),
    ("close", ("cabinet", "cab_main_main_group"), None, "none"),
    ("open", ("drawer", "stack_1_main_group_4"), None, "none"),
    ("take", ("item", "saucepan"), None, "none"),
    ("close", ("drawer", "stack_1_main_group_4"), None, "none"),
    ("open", ("fixture", "dishwasher"), None, "none"),
    ("take", ("item", "tart_pan"), None, "none"),
    ("take", ("item", "bowl"), None, "none"),
    ("close", ("fixture", "dishwasher"), None, "none"),
    ("open", ("cabinet", "cab_1_main_group"), None, "none"),
    ("take", ("item", "sugar"), None, "none"),
    ("close", ("cabinet", "cab_1_main_group"), None, "none"),
    ("open", ("fixture", "fridge"), None, "none"),
    ("take", ("item", "lemon"), None, "none"),
    ("take", ("item", "butter"), None, "none"),
    ("take", ("item", "egg"), None, "none"),
    ("close", ("fixture", "fridge"), None, "none"),
    ("cut", ("item", "butter"), None, "none"),
    ("cut", ("item", "lemon"), None, "none"),
    ("pour", ("item", "flour"), ("item", "bowl"), "none"),
    ("pour", ("item", "sugar"), ("item", "bowl"), "none"),
    ("add", ("half", "butter:1"), ("item", "bowl"), "none"),
    ("stir", ("item", "bowl"), None, "none"),
    ("tip", ("item", "bowl"), ("item", "tart_pan"), "none"),
    ("press", ("fixture", "oven_button"), None, "none"),
    ("open", ("fixture", "oven_door"), None, "none"),
    ("slide", ("fixture", "oven_rack"), None, "out"),
    ("put", ("item", "tart_pan"), ("fixture", "oven_door"), "none"),
    ("close", ("fixture", "oven_door"), None, "none"),
)


def full_sequence(order):
    """SEQUENCE through the first bake, then the rest of the task, knobs in this episode's
    order (the oracle knows it; a model has to read it on the card)."""
    def bake():
        return ([("turn", ("knob", k), None, "up") for k in order]
                + [("turn", ("knob", k), None, "down") for k in reversed(order)])

    def oven(take):
        steps = [("press", ("fixture", "oven_button"), None, "none"), ("open", ("fixture", "oven_door"), None, "none"),
                 ("slide", ("fixture", "oven_rack"), None, "out")]
        steps.append(("take", ("item", "tart_pan"), None, "none") if take
                     else ("put", ("item", "tart_pan"), ("fixture", "oven_door"), "none"))
        return steps + [("close", ("fixture", "oven_door"), None, "none")]

    seq = list(SEQUENCE) + bake() + oven(take=True)
    seq += [("pour", ("item", "egg"), ("item", "saucepan"), "none"),
            ("pour", ("item", "sugar"), ("item", "saucepan"), "none"),
            ("add", ("half", "lemon:1"), ("item", "saucepan"), "none"),
            ("add", ("half", "butter:0"), ("item", "saucepan"), "none"),
            ("stir", ("item", "saucepan"), None, "none"),
            ("tip", ("item", "saucepan"), ("item", "tart_pan"), "none")]
    seq += oven(take=False) + bake() + oven(take=True)
    for item, home in (("flour", ("cabinet", "cab_main_main_group")), ("sugar", ("cabinet", "cab_1_main_group"))):
        seq += [("open", home, None, "none"), ("put", ("item", item), home, "none"), ("close", home, None, "none")]
    seq += [("open", ("fixture", "fridge"), None, "none"), ("put", ("item", "egg"), ("fixture", "fridge"), "none"),
            ("add", ("half", "lemon:0"), ("fixture", "fridge"), "none"), ("close", ("fixture", "fridge"), None, "none")]
    seq += [("open", ("fixture", "dishwasher"), None, "none")]
    seq += [("put", ("item", n), ("fixture", "dishwasher"), "none") for n in ("saucepan", "bowl", "whisk", "knife")]
    seq += [("close", ("fixture", "dishwasher"), None, "none"), ("open", ("fixture", "dishwasher"), None, "none")]
    for item, drawer in (("whisk", "stack_1_main_group_3"), ("knife", "stack_1_main_group_2"),
                         ("saucepan", "stack_1_main_group_4")):
        d = ("drawer", drawer)
        seq += [("open", d, None, "none"), ("put", ("item", item), d, "none"), ("close", d, None, "none")]
    return seq + [("close", ("fixture", "dishwasher"), None, "none")]


def main():
    from owb.bench.baselines import lemon_tart_skills as lts
    from owb.scripts.lemon_tart_model import build_env, milestones
    from owb.bench.baselines import lemon_tart_model as ltm

    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=None, help="Stop after this many skills")
    p.add_argument("--retries", type=int, default=2, help="Retries of a skill that failed (not refused)")
    args = p.parse_args()
    env = build_env(args.seed, 200000)
    skills = lts.Skills(env)
    senses = ltm.Senses(env, ltm.Control(env))
    print("visible at start:", skills.targets.listing(), flush=True)
    skills.targets.visible = lambda key: True  # test execution only
    ids = skills.targets.ids
    seq = full_sequence(env.knob_state()["order"])
    steps = 0
    raw = env.step

    def counted(a):
        nonlocal steps
        steps += 1
        return raw(a)

    env.step = counted
    for i, (skill, target, dest, direction) in enumerate(seq[:args.steps or len(seq)]):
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


if __name__ == "__main__":
    main()
