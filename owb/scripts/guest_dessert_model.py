"""Run a bounded model episode on the 30-milestone guest dessert.

The lemon tart's model runner (owb/scripts/lemon_tart_model.py) for the guest dessert, with
the same protocol, transports and options:
- `middle` (default, `assisted_interactions`): the model drives the base and names one
  interaction at a time on a listed target id, resolved by rule
  (owb/bench/baselines/guest_dessert_interact.py, docs/guest-middle-interface.md), on its
  budgets (`guest_dessert_interact.BUDGET`: twice the largest verified 30/30 middle oracle,
  calls, decisions and control steps, and a wall cap that does not bind first);
- `low_level` (observation-only): arm/torso/base/gripper primitives;
- `skills` (labelled assisted condition): the guest dessert's object-level skills
  (`GuestSkillsFull`: the lemon tart's 17 and `pass(door)`), which run the scripted
  controllers and read simulator state. Report separately. Its budgets
  (`guest_dessert_skills_full.BUDGET`) are twice the verified seed-1 skill oracle: 590 calls,
  105,578 primitives, 422,312 control steps, a 14 h wall cap that does not bind first.

Allowlisted observations (`owb.bench.baselines.guest_dessert_model.describe`: the lemon
tart's, plus the held name card, the room and the time of day), model-authored memory, six
recent records, decision/action/wall budgets, every native action logged, and an independent
replay from reset. `--session-break` ends the run at the break (the first session of a
two-session evaluation). `--transport scripted` runs a built-in scripted policy that calls no
model (for dry runs and tests).
See docs/guest-dessert-task.md ("Model runner") and docs/lemon-tart-model-pilots.md.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from owb.bench.baselines import guest_dessert_model as gdm
from owb.bench.baselines import lemon_tart_model as ltm
from owb.bench.tasks import GUEST_DESSERT_NATIVE_BUDGET
from owb.bench.milestones import latch_events, latched_milestones
from owb.scripts.lemon_tart_model import (STOP, BudgetReached, install_stop_handler, MilestoneMeter, check_milestone_trace, digest, plain,
                                          save, sha, summary_metrics)

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("owb/tasks/guest_dessert_env.py", "owb/tasks/guest_dessert_flow.py", "owb/tasks/guest_dessert_mix.py",
           "owb/tasks/guest_dessert_prep.py", "owb/tasks/guest_dessert_world.py",
           "owb/tasks/lemon_tart_env.py", "owb/tasks/lemon_tart_flow.py", "owb/tasks/lemon_tart_prep.py",
           "owb/tasks/lemon_tart_lock.py", "owb/tasks/lemon_tart.py",
           "owb/bench/baselines/guest_dessert_model.py", "owb/bench/baselines/lemon_tart_model.py",
           "owb/bench/baselines/wildlands_model.py", "owb/bench/baselines/codex_policy.py",
           "owb/bench/baselines/claude_policy.py", "owb/scripts/guest_dessert_model.py",
           "owb/scripts/lemon_tart_model.py", "owb/bench/milestones.py")
SKILL_SOURCES = ("owb/bench/baselines/guest_dessert_skills.py", "owb/bench/baselines/guest_dessert_skills_full.py",
                 "owb/scripts/guest_dessert_full.py", "owb/scripts/guest_dessert_nav.py",
                 "owb/bench/baselines/lemon_tart_skills.py", "owb/scripts/lemon_tart_full.py",
                 "owb/scripts/lemon_tart_mix.py", "owb/scripts/lemon_tart_oven_lock.py",
                 "owb/scripts/lemon_tart_reference.py")
TRANSIENT = ("timed out", "inference failed")
MIDDLE_SOURCES = ("owb/bench/baselines/guest_dessert_interact.py", "owb/bench/baselines/lemon_tart_interact.py",
                  "owb/bench/baselines/guest_dessert_skills_full.py", "owb/scripts/guest_dessert_full.py",
                  "owb/scripts/guest_dessert_nav.py", "owb/scripts/lemon_tart_sensing_check.py")
INTERFACES = ("middle", "low_level", "skills")
CONDITIONS = {"middle": "assisted_interactions", "low_level": "observation_only", "skills": "assisted_skills"}
TRANSPORTS = ("claude", "codex", "openai", "scripted")
REQUIRED = 30
DEFAULT_MODEL = "claude-fable-5-2"
SCRIPTED_MODEL = "scripted"  # what a --transport scripted run is recorded as: never a real model's name


def build_env(seed, horizon, session_break=False, wm_window=None, door_control=False):
    """GuestDessert as the skill oracle builds it (guest_dessert_skill_oracle.make_env: no offscreen
    renderer, so the reset state is the reference trace's), with the camera's renderer attached after
    reset by the bench's attach_renderer, which leaves the simulation unchanged."""
    from owb.tasks.guest_dessert_bench import attach_renderer
    from owb.tasks.guest_dessert_env import GuestDessert
    env = GuestDessert(has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False, seed=seed,
                       horizon=horizon, renderer="mujoco", session_break=session_break, wm_window=wm_window,
                       door_control=door_control)
    env.reset()
    attach_renderer(env)
    return env


def budgets(interface, transport="claude"):
    """Default (max_calls, max_actions, max_control, wall_seconds, source). The middle and skills
    interfaces' are twice their verified oracle (guest_dessert_interact.BUDGET,
    guest_dessert_skills_full.BUDGET: calls, decisions or primitives, control steps, and a wall cap
    that does not bind first), enforced for every transport, as the lemon tart's; the low-level
    interface keeps the native budget (GUEST_DESSERT_NATIVE_BUDGET, = the skills' primitives) with a
    200-call, one-hour pilot (as the lemon tart's low level)."""
    if interface == "middle":
        from owb.bench.baselines.guest_dessert_interact import BUDGET
        keys = ("calls", "decisions", "control_steps", "wall_seconds")
        if not all(BUDGET.get(k) is not None for k in keys):
            raise ValueError("the guest middle interface has no budgets (guest_dessert_interact.BUDGET)")
        return (*(BUDGET[k] for k in keys), BUDGET.get("source", "guest_dessert_interact.BUDGET"))
    if interface == "skills":
        from owb.bench.baselines.guest_dessert_skills_full import BUDGET
        return (*(BUDGET[k] for k in ("calls", "primitives", "control_steps", "wall_seconds")), BUDGET["source"])
    return 200, GUEST_DESSERT_NATIVE_BUDGET, None, 3600, None


def milestones(env):
    return dict(env.evaluator_state()["milestones"])


def render(env):
    w, h = ltm.CAMERA_SIZE
    # MuJoCo's offscreen buffer is bottom-up
    return ltm.tile([env.sim.render(camera_name=c, width=w, height=h)[::-1].copy() for c in ltm.CAMERAS])


def observe(env, control, feedback, targets=None):
    """The lemon tart's observation plus the three guest text channels (gdm.TEXT_CHANNELS). With
    the door_control matched control, a door plaque within 1 m is read out in the feedback."""
    plaque = env.read_plaque()
    if plaque:
        feedback = list(feedback) + [plaque]
    obs = {"rgb": render(env), "proprio": control.proprio(),
           "feedback": "; ".join(feedback) if feedback else "nothing felt or heard",
           "recipe": env.read_recipe(), "simulated_seconds": float(env.sim.data.time),
           "name_card": env.read_name_card(), "room": env.base_room, "time_of_day": env.time_of_day}
    if targets is not None:
        obs["targets"] = targets.listing()
    return obs


def observe_middle(env, ui, feedback):
    """The middle interface's observation (guest text channels included), the door plaque as for
    low level."""
    plaque = env.read_plaque()
    if plaque:
        feedback = list(feedback) + [plaque]
    obs = ui.observation(feedback)
    obs["rgb"] = render(env)
    return obs


def verify_run(directory):
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if sha(directory / "actions.jsonl") != summary["actions_sha256"]:
        raise RuntimeError("Action log hash differs")
    env = build_env(config["seed"], config["environment_horizon"], config.get("session_break", False),
                    config.get("wm_window"), config.get("door_control", False))
    middle = config.get("action_interface") == "middle"
    try:
        if digest(env) != config["initial_digest"]:
            raise RuntimeError("Initial state differs on replay")
        count = 0
        ui = None
        if middle:  # the logged decisions through a fresh interface (its rule-applied changes are not native)
            from owb.bench.baselines.guest_dessert_interact import GuestMiddleInterface
            ui = GuestMiddleInterface(env)
        latched, replayed = set(latched_milestones(milestones(env))), []
        for line in (directory / "actions.jsonl").read_text().splitlines():
            row = json.loads(line)
            env.decision_count = row.get("decision")
            if middle:
                before = ui.control_steps
                ui.step(row["action"])
                count += ui.control_steps - before
            else:
                for native in row["native"]:
                    env.step(np.array(native, dtype=np.float64))
                    count += 1
            if "digest" in row and digest(env) != row["digest"]:
                raise RuntimeError(f"Replay diverged at control step {row['control_step']}")
            for event in latch_events(milestones(env), latched):
                latched.add(event["milestone"])
                replayed.append((event["milestone"], count))
        if digest(env) != summary["final_digest"]:
            raise RuntimeError("Final state differs on replay")
        if milestones(env) != summary["milestones"]:
            raise RuntimeError("Milestones differ on replay")
        msha = check_milestone_trace(directory, summary, replayed)
        result = dict(replay_verified=True, checked_control_steps=count, final_digest=digest(env),
                      milestones_completed=sum(milestones(env).values()), actions_sha256=summary["actions_sha256"])
        if msha is not None:
            result["milestones_sha256"] = msha
        save(directory / "verification.json", result)
        return result
    finally:
        env.close()


def evaluator_summary(env):
    """Evaluator-only scores (never shown to the model)."""
    state = env.evaluator_state()
    scores = state.get("guest_dessert", {})
    from owb.tasks.guest_dessert_bench import memory_report
    return dict(opens_during_restore=state.get("opens_during_restore"), wrong_opens=state.get("wrong_opens"),
                oven_lock=env.lock_state(), knobs=env.knob_state(), knob_memory=state.get("knob_memory"),
                fruit_counts=scores.get("fruit_counts"), door_return=scores.get("door_return"),
                seat_binding=scores.get("seat_binding"), memory=memory_report(state),
                time_of_day=env.time_of_day, break_step=env.break_step)


def run(directory, client, *, seed=1, model="claude-fable-5-2", effort="medium", max_calls=None,
        max_actions=None, wall_seconds=None, memory_chars=6000, transport="claude", stop_after=None,
        interface="middle", session_break=False, wm_window=None, door_control=False, max_control=None):
    from PIL import Image
    from owb.bench.baselines.claude_policy import ClaudePolicyError
    from owb.bench.baselines.codex_policy import CodexPolicyError

    if interface not in INTERFACES:
        raise ValueError(f"Unknown interface {interface}")
    middle = interface == "middle"
    default_calls, default_actions, default_control, default_wall, budget_source = budgets(interface, transport)
    max_calls = default_calls if max_calls is None else max_calls
    max_actions = default_actions if max_actions is None else max_actions
    wall_seconds = default_wall if wall_seconds is None else wall_seconds
    if max_control is None:
        max_control = default_control if default_control is not None else max_actions * ltm.CONTROL_STEPS
    directory.mkdir(parents=True, exist_ok=False)
    for name in ("observations", "requests", "responses"):
        (directory / name).mkdir()
    # the runner's budgets end the episode, not robosuite (a middle decision is never cut)
    horizon = max_control + (1000 if middle else 10)
    from owb.tasks.guest_dessert_flow import window_limits
    wm_window = window_limits(wm_window)
    env = build_env(seed, horizon, session_break, wm_window, door_control)
    ui = None
    if middle:
        from owb.bench.baselines.guest_dessert_interact import GuestMiddleInterface
        ui = GuestMiddleInterface(env)
        control = ui.ctl
    else:
        control = ltm.Control(env)
    senses = ltm.Senses(env, control)
    mission = env.instruction()
    skills = targets = None
    if middle:
        policy = gdm.GuestMiddlePolicy(client, model=model, effort=effort, memory_chars=memory_chars,
                                       max_calls=max_calls)
        condition = CONDITIONS["middle"]
    elif interface == "skills":
        from owb.bench.baselines.guest_dessert_skills_full import GuestSkillsFull
        skills = GuestSkillsFull(env, verbose=False)
        targets = skills.targets
        policy = gdm.GuestSkillPolicy(client, model=model, effort=effort, memory_chars=memory_chars,
                                      max_calls=max_calls)
        condition = "assisted_skills"
    else:
        policy = gdm.GuestModelPolicy(client, model=model, effort=effort, memory_chars=memory_chars,
                                      max_calls=max_calls)
        condition = "observation_only"
    sources = SOURCES + (SKILL_SOURCES if skills else ()) + (MIDDLE_SOURCES if middle else ())
    meter = MilestoneMeter(env, policy, world="guest_dessert", interface=interface, seed=seed,
                           required=len(milestones(env)))
    config = dict(world="guest_dessert", task="guest_dessert_30", seed=seed, model=model, transport=transport,
                  reasoning_effort=effort, max_model_decisions=max_calls, max_primitive_actions=max_actions,
                  max_control_steps=max_control, max_wall_seconds=wall_seconds, memory_chars=memory_chars,
                  history_steps=6, control_steps_per_action=ltm.CONTROL_STEPS,
                  max_action_repeat=ltm.MAX_REPEAT if not skills else 1,
                  seconds_per_action=ltm.CONTROL_STEPS / ltm.CONTROL_HZ, environment_horizon=horizon,
                  seconds_per_base_decision=ltm.CONTROL_STEPS / ltm.CONTROL_HZ,
                  repeat_stops_on="milestone, episode end or budget" if middle else
                  ("feedback change, milestone, episode end or budget" if not skills else None),
                  budget_source=budget_source, interactions_resolved_by_rule=middle,
                  max_consecutive_transport_errors=3, request_timeout_seconds=getattr(client, "timeout", None),
                  output_token_limit_enforced=transport == "openai",
                  observation_cameras=list(ltm.CAMERAS), observation_tile_size=list(ltm.CAMERA_SIZE),
                  observation_renderer="MuJoCo native offscreen renderer (no Cycles exporter for RoboCasa)",
                  observation_text_channels=["feedback", "recipe", *gdm.TEXT_CHANNELS],
                  action_interface=interface, recipe_channel="text_when_legible",
                  skills_read_simulator_state=bool(skills),
                  observation_only=condition == "observation_only", information_condition=condition,
                  oracle_supplied=False, session_break=session_break, wm_window=wm_window,
                  door_control=door_control, matched_control="door_control" if door_control else None,
                  initial_digest=digest(env), sources={p: sha(ROOT / p) for p in sources},
                  started_utc=datetime.now(timezone.utc).isoformat(), mission=mission,
                  stop_after_milestones=stop_after,
                  milestone_metrics="milestones.json (evaluator-only; never shown to the model; steps are "
                                    "native control steps)",
                  milestone_reference_trace=meter.reference_trace,
                  scope="Single-seed pilot; not a full long-horizon memory benchmark or an ablation."
                        + (f" Scored on the first {stop_after} milestones only." if stop_after else "")
                        + (" First session only: the run ends at the break." if session_break else "")
                        + (" Matched control door_control (plaques name the rooms); diagnostic only."
                           if door_control else "")
                        + (" Assisted skills: scripted controllers with simulator state execute each skill;"
                           " report separately from observation-only runs." if skills else "")
                        + (" Assisted interactions: the model drives the base; each interaction is resolved by"
                           " rule from simulator state (docs/guest-middle-interface.md); report separately."
                           if middle else ""))
    save(directory / "config.json", config)
    (directory / "control-guide.txt").write_text(policy.guide)
    started = time.monotonic()
    reason, failure, transport_errors = "running", None, 0
    counts = dict(primitives=0, control=0)
    feedback = []
    natives = []

    # Every native action goes through here, from either interface. Log a copy taken
    # before stepping: robosuite edits the array in place.
    raw_step = env.step

    def logged_step(action):
        # (the middle interface checks its budget between decisions: a decision is never cut)
        if counts["control"] >= max_control and not middle:
            raise BudgetReached()
        action = np.asarray(action, dtype=np.float64)
        natives.append(action.tolist())
        counts["control"] += 1
        return raw_step(action.copy())

    env.step = logged_step

    def done_count():
        return sum(milestones(env).values())

    def at_break():
        return session_break and env.time_of_day != "morning"

    def status(state):
        ms, usage = milestones(env), meter.usage()  # tokens None while unmetered, never 0
        return dict(status=state, model=model, transport=transport, interface=interface, model_decisions=policy.calls,
                    primitive_actions=counts["primitives"], control_steps=counts["control"],
                    milestones_completed=sum(ms.values()), required=len(ms),
                    completed=[k for k, v in ms.items() if v], elapsed_wall_seconds=time.monotonic() - started,
                    simulated_seconds=float(env.sim.data.time), time_of_day=env.time_of_day,
                    input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"])

    def write_row(stream, call, action, heard, latched, extra=None):
        row = dict(primitive=counts["primitives"], control_step=counts["control"], decision=call,
                   action=action, native=list(natives), feedback=heard, seconds=float(env.sim.data.time))
        if extra:
            row.update(extra)
        if latched:
            row["milestones"] = [k for k, v in milestones(env).items() if v]
            row["digest"] = digest(env)
        natives.clear()
        meter.record(steps=counts["control"], interface_actions=counts["primitives"],
                     wall_seconds=time.monotonic() - started)
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()

    save(directory / "status.json", status("running"))
    try:
        with (directory / "actions.jsonl").open("w") as stream:
            try:
                while not env.done:
                    if STOP["signal"]:
                        reason = "stopped_by_signal"; break
                    if at_break():
                        reason = "session_break"; break
                    if policy.calls >= max_calls:
                        reason = "model_decision_limit"; break
                    if counts["primitives"] >= max_actions or counts["control"] >= max_control:
                        reason = "primitive_action_limit"; break
                    if time.monotonic() - started >= wall_seconds:
                        reason = "wall_time_limit"; break
                    if stop_after and done_count() >= stop_after:
                        reason = "milestone_target_reached"; break
                    if skills:
                        control.grip = skills.driver.grip
                    obs = observe_middle(env, ui, feedback) if middle else observe(env, control, feedback, targets)
                    call = policy.calls + 1
                    env.decision_count = call  # the tracker also reports delays in decisions
                    Image.fromarray(obs["rgb"]).save(directory / "observations" / f"{call:04}.png")
                    try:
                        action, repeat = policy.decide(obs, mission)
                        transport_errors = 0
                    except (CodexPolicyError, ClaudePolicyError) as error:
                        transport_errors += 1
                        save(directory / "responses" / f"{call:04}-error.json",
                             dict(type=type(error).__name__, reason=str(error)))
                        if transport_errors >= 3 or not any(s in str(error).lower() for s in TRANSIENT):
                            raise
                        continue
                    finally:
                        meter.note_call()
                        if policy.last_request is not None:
                            save(directory / "requests" / f"{call:04}.json", policy.last_request)
                        if policy.last_response is not None:
                            save(directory / "responses" / f"{call:04}.json", policy.last_response)
                    feedback = []
                    if middle:
                        # repeat (for "none" only) stops on a milestone, the episode's end, the break or
                        # the budget, not on feedback (as for the lemon tart)
                        for _ in range(min(repeat, max_actions - counts["primitives"])):
                            before = done_count()
                            heard = ui.step(action)
                            counts["primitives"] += 1
                            feedback.extend(heard)
                            latched = done_count() > before
                            write_row(stream, call, action, heard, latched)
                            if env.done or latched or counts["control"] >= max_control or at_break():
                                break
                    elif skills:
                        before, said = done_count(), []
                        try:
                            said = skills.run(action)
                        finally:  # also when the budget runs out mid-skill
                            control.grip = skills.driver.grip
                            counts["primitives"] = -(-counts["control"] // ltm.CONTROL_STEPS)
                            heard = said + senses.update()
                            feedback.extend(heard)
                            write_row(stream, call, action, heard, done_count() > before,
                                      dict(skill_error=skills.last_error))
                    else:
                        for _ in range(min(repeat, max_actions - counts["primitives"])):
                            before = done_count()
                            control.begin(action)
                            for _ in range(ltm.CONTROL_STEPS):
                                _, _, terminated, _ = env.step(control.native())
                                if terminated:
                                    break
                            counts["primitives"] += 1
                            heard = senses.update()
                            feedback.extend(heard)
                            latched = done_count() > before
                            write_row(stream, call, action, heard, latched)
                            if env.done or latched or heard or at_break():
                                break
                    save(directory / "status.json", status("running"))
                    print(f"decision {call}/{max_calls}: {done_count()}/{REQUIRED} milestones, "
                          f"{counts['control']} control steps", flush=True)
                if env.done:
                    reason = "success" if env.evaluator_state()["success"] else "environment_time_limit"
            except BudgetReached:
                reason = "primitive_action_limit"
                if natives:
                    write_row(stream, policy.calls, None, [], False, dict(interrupted_by_budget=True))
    except Exception as error:
        reason = "inference_or_interface_error"
        failure = dict(type=type(error).__name__, code=getattr(error, "code", None))
        if isinstance(error, (CodexPolicyError, ClaudePolicyError)):
            failure["reason"] = str(error)
        save(directory / "error.json", failure)
    finally:
        env.step = raw_step
        state = env.evaluator_state()
        milestones_data = meter.finish(steps=counts["control"], wall_seconds=time.monotonic() - started)
        save(directory / "milestones.json", milestones_data)
        summary = dict(status("finished"), stop_reason=reason, success=bool(state["success"]),
                       milestones=milestones(env), failure=failure, final_digest=digest(env),
                       actions_sha256=sha(directory / "actions.jsonl"), final_memory=policy.memory,
                       # evaluator-only: never shown to the model
                       evaluator=dict(evaluator_summary(env), interface=ui.evaluator() if middle else None),
                       score_available=counts["control"] > 0)
        summary.update(summary_metrics(milestones_data, meter.usage()))
        save(directory / "summary.json", summary)
        save(directory / "status.json", summary)
        env.close()
    verify_run(directory)
    print(json.dumps(dict(world="guest_dessert", interface=interface, stop_reason=reason,
                          milestones=summary["milestones_completed"],
                          score_available=summary["score_available"])), flush=True)
    return summary


class ScriptedClient:
    """A Responses-shaped stand-in that calls no model: a fixed, cyclic script (middle: turn, drive,
    a take on an unknown id (refused); low level: close and open the gripper, nudge the base;
    skills: rotate, wait). For dry runs of the runner and its logging, replay and budgets."""
    timeout = None

    def __init__(self, interface="middle"):
        self.responses = self
        self.interface = interface
        self.n = 0

    def create(self, **request):
        self.n += 1
        n = self.n
        if self.interface == "middle":
            payload = [dict(move=[0, 0], turn=0.5, command="none", target=0, option=0, repeat=2),
                       dict(move=[0.5, 0], turn=0, command="none", target=0, option=0, repeat=1),
                       dict(move=[0, 0], turn=0, command="take", target=500, option=0, repeat=1)][(n - 1) % 3]
        elif self.interface == "skills":
            payload = [dict(skill="rotate", target=0, destination=0, direction="left"),
                       dict(skill="wait", target=0, destination=0, direction="none")][(n - 1) % 2]
        else:
            payload = dict(arm_move=[0, 0, 0], arm_rotate=[0, 0, 0], torso=0.0,
                           base=[0.3, 0, 0] if n % 3 == 1 else [0, 0, 0],
                           gripper="close" if n % 2 == 0 else "open", repeat=2)
        payload["memory"] = f"scripted decision {n}"
        usage = SimpleNamespace(input_tokens=0, output_tokens=0, model_dump=lambda: {})
        return SimpleNamespace(id=f"scripted-{n}", model=request["model"], status="completed",
                               output_text=json.dumps(payload), usage=usage)


def make_client(args):
    if args.transport == "scripted":
        return ScriptedClient(args.interface)
    if args.transport == "claude":
        from owb.bench.baselines.claude_policy import ClaudeClient
        return ClaudeClient(args.account_home or Path("~/.claude"), executable=args.executable or "claude",
                            timeout=args.timeout)
    if args.transport == "codex":
        from owb.bench.baselines.codex_policy import CodexClient
        return CodexClient(args.account_home, executable=args.executable or "codex", timeout=args.timeout)
    from openai import OpenAI
    return OpenAI(timeout=args.timeout, max_retries=0)


def wm_window_arg(text):
    """--wm-window: "4096" (decisions) or "unit=limit[,unit=limit...]"."""
    from owb.tasks.guest_dessert_flow import window_limits

    try:
        if "=" not in text:
            return window_limits(int(text))
        limits = {}
        for part in text.split(","):
            unit, _, value = part.partition("=")
            limits[unit.strip()] = float(value) if unit.strip() == "seconds" else int(value)
        return window_limits(limits)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--interface", choices=INTERFACES, default="middle",
                   help="middle (default): model-driven base, rule-resolved interactions (assisted_interactions; "
                        "scripted transport only until its budgets are set); low_level: observation-only "
                        "primitives; skills: labelled assisted condition")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--transport", choices=TRANSPORTS, default="claude",
                   help="scripted: a built-in scripted policy, no model calls (dry runs)")
    p.add_argument("--account-home", type=Path, help="Saved CLI login (~/.claude for claude, a CODEX_HOME for codex)")
    p.add_argument("--executable", help="CLI executable for the claude or codex transport")
    p.add_argument("--model", help=f"Model name (default {DEFAULT_MODEL}; with --transport scripted it is "
                                    f"{SCRIPTED_MODEL}: no model is called)")
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="medium")
    p.add_argument("--max-calls", type=int, default=None,
                   help=f"Model decisions (default: middle and skills 2x their oracle, low level 200, a short pilot). "
                        f"A low-level call runs at most {ltm.MAX_REPEAT} primitives, so reaching the break "
                        "(--session-break) or the end takes thousands")
    p.add_argument("--max-actions", type=int, default=None,
                   help=f"Decisions (middle: base decisions and interactions, default 2x its oracle) or 0.2 s "
                        f"primitives (x4 control steps; skills: control steps / 4); low level and skills default "
                        f"{GUEST_DESSERT_NATIVE_BUDGET:,} = the native budget (GUEST_DESSERT_NATIVE_BUDGET), twice "
                        "the verified skill oracle's 52,789; the break comes after milestone 20 of 30")
    p.add_argument("--wall-seconds", type=float, default=None,
                   help="Default: middle and skills their BUDGET's safety cap (42 h, 14 h), low level 1 h")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--memory-chars", type=int, default=6000)
    p.add_argument("--stop-after-milestones", type=int)
    p.add_argument("--session-break", action="store_true", help="End the run at the break (first session)")
    p.add_argument("--wm-window", type=wm_window_arg,
                   help="The agent's declared recent-context window, for fruit_counts.wm_valid: N decisions, "
                        "or limits by unit such as decisions=4096,seconds=600 (units: steps, seconds, decisions)")
    p.add_argument("--door-control", action="store_true",
                   help="Matched control: plaques beside the doors name the rooms (diagnostic only)")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if min(args.max_calls or 1, args.max_actions or 1, args.wall_seconds or 1, args.timeout, args.memory_chars,
           args.stop_after_milestones or 1) <= 0:
        p.error("Limits must be positive")
    if args.transport == "codex" and args.account_home is None:
        p.error("--account-home is required for Codex")
    if args.transport == "scripted":
        if args.model not in (None, SCRIPTED_MODEL):
            p.error("--model names a model; --transport scripted calls none")
        args.model = SCRIPTED_MODEL
    args.model = args.model or DEFAULT_MODEL
    try:
        budgets(args.interface, args.transport)
    except ValueError as error:
        p.error(str(error))
    folder = args.output / f"guest-dessert-{args.interface.replace('_', '-')}-seed-{args.seed}"
    if folder.exists():
        p.error("Output folder already exists")
    install_stop_handler()
    summary = run(folder, make_client(args), seed=args.seed, model=args.model, effort=args.effort,
                  max_calls=args.max_calls, max_actions=args.max_actions, wall_seconds=args.wall_seconds,
                  memory_chars=args.memory_chars, transport=args.transport, stop_after=args.stop_after_milestones,
                  interface=args.interface, session_break=args.session_break, wm_window=args.wm_window,
                  door_control=args.door_control)
    save(args.output / "results.json", [summary])


if __name__ == "__main__":
    main()
