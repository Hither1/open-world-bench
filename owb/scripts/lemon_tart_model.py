"""Run a bounded model episode on the 21-milestone lemon tart.

Three action interfaces, each its own information condition (report them apart):
- `middle` (default, `assisted_interactions`): the model drives the base and names
  one interaction (open, take, put, pour, ...) per decision; interactions are
  resolved by rule (owb/bench/baselines/lemon_tart_interact.py, docs/middle-interface.md).
- `low_level` (`observation_only`): arm/torso/base/gripper primitives.
- `skills` (`assisted_skills`): object-level skills that run the scripted
  controllers, which read simulator state.

Same protocol as the Wildlands/Skylands/Teyvat model pilots: allowlisted
observations, model-authored memory, six recent records, decision/action/wall
budgets, every native action logged, and an independent replay from reset.
See docs/lemon-tart-model-pilots.md.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import signal
import time

import numpy as np

from owb.bench.baselines import lemon_tart_model as ltm
from owb.bench.milestones import MilestoneTracker, extract_usage, latch_events, latched_milestones

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("owb/tasks/lemon_tart_env.py", "owb/tasks/lemon_tart_flow.py", "owb/tasks/lemon_tart_prep.py",
           "owb/tasks/lemon_tart_lock.py", "owb/tasks/lemon_tart.py",
           "owb/bench/baselines/lemon_tart_model.py", "owb/bench/baselines/wildlands_model.py",
           "owb/bench/baselines/codex_policy.py", "owb/bench/baselines/claude_policy.py",
           "owb/scripts/lemon_tart_model.py", "owb/bench/milestones.py")
SKILL_SOURCES = ("owb/bench/baselines/lemon_tart_skills.py", "owb/scripts/lemon_tart_full.py",
                 "owb/scripts/lemon_tart_mix.py", "owb/scripts/lemon_tart_oven_lock.py",
                 "owb/scripts/lemon_tart_reference.py")
MIDDLE_SOURCES = ("owb/bench/baselines/lemon_tart_interact.py", "owb/bench/baselines/lemon_tart_skills.py",
                  "owb/scripts/lemon_tart_sensing_check.py", "owb/scripts/lemon_tart_full.py",
                  "owb/scripts/lemon_tart_reference.py")
TRANSIENT = ("timed out", "inference failed")
INTERFACES = ("middle", "low_level", "skills")
CONDITIONS = {"middle": "assisted_interactions", "low_level": "observation_only", "skills": "assisted_skills"}


# SIGTERM (a monitor stopping a pilot) is honoured at the next decision boundary, so the run
# still writes summary.json and milestones.json and is replay-verified like any other stop.
STOP = {"signal": None}


def request_stop(signum, frame):
    STOP["signal"] = signum


def install_stop_handler():
    signal.signal(signal.SIGTERM, request_stop)


class BudgetReached(BaseException):
    """Raised from inside a running skill when the control-step budget is used up.
    A BaseException, so the skills' own failure handling does not swallow it."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def save(path, data):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(plain(data), indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    temp.replace(path)


def build_env(seed, horizon):
    from owb.tasks.lemon_tart_env import LemonTart
    env = LemonTart(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, seed=seed,
                    flow="full", horizon=horizon, renderer="mujoco")
    env.reset()
    return env


def digest(env):
    d = env.sim.data
    return hashlib.sha256(np.concatenate([[d.time], d.qpos, d.qvel]).astype(np.float64).tobytes()).hexdigest()


def milestones(env):
    return dict(env.evaluator_state()["milestones"])


def render(env):
    w, h = ltm.CAMERA_SIZE
    # MuJoCo's offscreen buffer is bottom-up
    return ltm.tile([env.sim.render(camera_name=c, width=w, height=h)[::-1].copy() for c in ltm.CAMERAS])


def observe(env, control, feedback, targets=None):
    obs = {"rgb": render(env), "proprio": control.proprio(),
           "feedback": "; ".join(feedback) if feedback else "nothing felt or heard",
           "recipe": env.read_recipe(), "simulated_seconds": float(env.sim.data.time)}
    if targets is not None:
        obs["targets"] = targets.listing()
    return obs


def observe_middle(env, ui, feedback):
    obs = ui.observation(feedback)
    obs["rgb"] = render(env)
    return obs


# Verified oracle traces whose checkpoint index gives the reference control steps per milestone
# segment (MilestoneTracker's step_ratio_to_reference), by (world, interface); {seed} is the run's.
REFERENCE_TRACES = {
    ("lemon_tart", "middle"): "assets/evaluation/lemon-tart-middle-v1/middle-oracle-seed-{seed}",
    ("lemon_tart", "skills"): "assets/evaluation/lemon-tart-v1/skill-oracle-seed-{seed}",
    ("guest_dessert", "middle"): "assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-{seed}",
    ("guest_dessert", "skills"): "assets/evaluation/guest-dessert-v1/skill-oracle-seed-{seed}",
}


def reference_segments(world, interface, seed):
    """(segments, trace): the control steps and simulated seconds between consecutive milestones
    of the verified oracle trace of this world, interface and seed (its checkpoints.json), and the
    trace's path; ([], None) when there is none (the low-level interface, a seed without a trace).
    Segment i is milestone i to i+1 of the oracle, compared with the run's i-th gained milestone
    (by rank, as for the worlds' banks)."""
    template = REFERENCE_TRACES.get((world, interface))
    if template is None:
        return [], None
    rel = template.format(seed=seed)
    path = ROOT / rel / "checkpoints.json"
    if not path.is_file():
        return [], None
    entries = json.loads(path.read_text()).get("checkpoints") or []
    key = "control_steps" if entries and "control_steps" in entries[0] else "actions"
    out = []
    for a, b in zip(entries, entries[1:]):
        seconds = None
        if a.get("simulated_seconds") is not None and b.get("simulated_seconds") is not None:
            seconds = round(float(b["simulated_seconds"]) - float(a["simulated_seconds"]), 3)
        out.append(dict(actions=int(b[key]) - int(a[key]), seconds=seconds))
    return out, rel


class MilestoneMeter:
    """owb.bench.milestones for the kitchen runners, wired as campaign_runner wires it for the
    worlds: an entry per newly latched milestone with cumulative and per-milestone (delta)
    steps, model decisions, wall and simulated seconds and tokens, written to milestones.json
    (evaluator-only) and summarised in summary.json.

    `steps` are native control steps (env.step calls, the unit every interface shares and the
    replay re-counts); each entry also has `interface_actions`, the runner's primitive_actions
    at the latch (middle: base decisions and interactions; low level: 0.2 s primitives; skills:
    control steps / 4). `decisions` are model calls. Tokens are None, never 0, until the transport
    has reported usage for at least one call (`note_call`): the scripted transport and clients
    without usage stay unmetered."""

    def __init__(self, env, policy, *, world, interface, seed, required):
        self.env, self.policy = env, policy
        self.reference, self.reference_trace = reference_segments(world, interface, seed)
        self.tracker = MilestoneTracker(required=required, base_steps=0,
                                        base_simulated_seconds=float(env.sim.data.time),
                                        reference_segments=self.reference)
        self.metered = False
        self.latched = set(latched_milestones(milestones(env)))

    def note_call(self):
        """After each model call: does the transport report usage?"""
        last = self.policy.last_response
        if isinstance(last, dict) and last.get("usage"):
            self.metered = True

    def usage(self):
        p = self.policy
        return extract_usage(decisions=p.calls,
                             input_tokens=p.input_tokens if self.metered else None,
                             output_tokens=p.output_tokens if self.metered else None)

    def record(self, *, steps, interface_actions, wall_seconds):
        flags = milestones(self.env)
        events = latch_events(flags, self.latched)
        if not events:
            return []
        self.latched.update(e["milestone"] for e in events)
        added = self.tracker.record_step(events=events, steps=steps, wall_seconds=wall_seconds,
                                         simulated_seconds=float(self.env.sim.data.time), usage=self.usage())
        for entry in added:
            entry["interface_actions"] = int(interface_actions)
        return added

    def finish(self, *, steps, wall_seconds):
        return self.tracker.finish(steps=steps, wall_seconds=wall_seconds,
                                   simulated_seconds=float(self.env.sim.data.time), usage=self.usage(),
                                   completed_ids=latched_milestones(milestones(self.env)))


def summary_metrics(data, usage):
    """The milestone-efficiency fields of summary.json, as the worlds' runners write them."""
    return dict(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                total_tokens=data["totals"]["total_tokens"], milestone_efficiency=data["summary"],
                milestone_trace=data["entries"])


def check_milestone_trace(directory, summary, replayed):
    """Compare milestones.json (if the run wrote one) with the replay's [(milestone, control
    step)]; returns its sha256 or None."""
    path = directory / "milestones.json"
    if not path.is_file():
        return None
    data = json.loads(path.read_text())
    recorded = [(e["milestone"], e["cumulative"]["steps"]) for e in data.get("entries", ())]
    if recorded != replayed:
        raise RuntimeError("Milestone trace differs from replayed episode")
    if "milestone_trace" in summary and summary["milestone_trace"] != data.get("entries"):
        raise RuntimeError("Summary milestone trace differs from milestones.json")
    return sha(path)


def verify_run(directory):
    """Replay from reset: native actions for low_level and skills; the logged decisions
    through a fresh MiddleInterface for middle (its rule-applied changes are not native
    actions). Every digest, the final state, the milestones and the milestone trace
    (milestones.json: each milestone at the same control step) have to match."""
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if sha(directory / "actions.jsonl") != summary["actions_sha256"]:
        raise RuntimeError("Action log hash differs")
    env = build_env(config["seed"], config["environment_horizon"])
    middle = config.get("action_interface") == "middle"
    try:
        if digest(env) != config["initial_digest"]:
            raise RuntimeError("Initial state differs on replay")
        count = 0
        ui = None
        if middle:
            from owb.bench.baselines.lemon_tart_interact import MiddleInterface
            ui = MiddleInterface(env)
        latched, replayed = set(latched_milestones(milestones(env))), []
        for line in (directory / "actions.jsonl").read_text().splitlines():
            row = json.loads(line)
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


def budgets(interface):
    """Default (max_calls, max_actions, max_control) per interface. The middle interface's are
    twice its verified oracle (lemon_tart_interact.BUDGET); a middle decision is one base
    decision or one interaction, of varying length, so it has its own control-step budget."""
    if interface == "middle":
        from owb.bench.baselines.lemon_tart_interact import BUDGET
        return BUDGET["calls"], BUDGET["decisions"], BUDGET["control_steps"]
    if interface == "skills":  # twice the skill oracle (lemon_tart_skills.BUDGET)
        from owb.bench.baselines.lemon_tart_skills import BUDGET
        return BUDGET["calls"], BUDGET["primitives"], BUDGET["control_steps"]
    return 200, 5000, None


def wall_budget(interface):
    """Default wall-clock cap: the middle and skills interfaces' own (their BUDGET), else 1 h."""
    if interface == "middle":
        from owb.bench.baselines.lemon_tart_interact import BUDGET
        return BUDGET["wall_seconds"]
    if interface == "skills":
        from owb.bench.baselines.lemon_tart_skills import BUDGET
        return BUDGET["wall_seconds"]
    return 3600


def run(directory, client, *, seed=1, model="claude-fable-5-2", effort="medium", max_calls=None,
        max_actions=None, wall_seconds=None, memory_chars=6000, transport="claude", stop_after=None,
        interface="middle", max_control=None):
    from PIL import Image
    from owb.bench.baselines.claude_policy import ClaudePolicyError
    from owb.bench.baselines.codex_policy import CodexPolicyError

    if interface not in INTERFACES:
        raise ValueError(f"Unknown interface {interface}")
    default_calls, default_actions, default_control = budgets(interface)
    max_calls = default_calls if max_calls is None else max_calls
    max_actions = default_actions if max_actions is None else max_actions
    middle = interface == "middle"
    if wall_seconds is None:  # the middle oracle alone needs 522-607 s of wall time: one hour would end a run early
        wall_seconds = wall_budget(interface)
    directory.mkdir(parents=True, exist_ok=False)
    for name in ("observations", "requests", "responses"):
        (directory / name).mkdir()
    if max_control is None:
        max_control = default_control if default_control is not None else max_actions * ltm.CONTROL_STEPS
    horizon = max_control + 1000  # the runner's budgets end the episode, not robosuite
    env = build_env(seed, horizon)
    ui = None
    if middle:
        from owb.bench.baselines import lemon_tart_interact as lti
        ui = lti.MiddleInterface(env)
        control = ui.ctl
    else:
        control = ltm.Control(env)
    senses = ltm.Senses(env, control)
    mission = env.instruction()
    skills = targets = None
    if middle:
        policy = lti.LemonTartMiddlePolicy(client, model=model, effort=effort, memory_chars=memory_chars,
                                           max_calls=max_calls)
        condition = CONDITIONS["middle"]
    elif interface == "skills":
        from owb.bench.baselines import lemon_tart_skills as lts
        skills = lts.Skills(env)
        targets = skills.targets
        policy = lts.LemonTartSkillPolicy(client, model=model, effort=effort, memory_chars=memory_chars,
                                          max_calls=max_calls)
        condition = "assisted_skills"
    else:
        policy = ltm.LemonTartModelPolicy(client, model=model, effort=effort, memory_chars=memory_chars,
                                          max_calls=max_calls)
        condition = "observation_only"
    sources = SOURCES + (SKILL_SOURCES if skills else ()) + (MIDDLE_SOURCES if middle else ())
    meter = MilestoneMeter(env, policy, world="lemon_tart", interface=interface, seed=seed,
                           required=len(milestones(env)))
    config = dict(world="lemon_tart", task="lemon_tart_21", seed=seed, model=model, transport=transport,
                  reasoning_effort=effort, max_model_decisions=max_calls, max_primitive_actions=max_actions,
                  max_control_steps=max_control, max_wall_seconds=wall_seconds, memory_chars=memory_chars,
                  history_steps=6, control_steps_per_action=ltm.CONTROL_STEPS,
                  max_action_repeat=ltm.MAX_REPEAT if not skills else 1,
                  seconds_per_action=ltm.CONTROL_STEPS / ltm.CONTROL_HZ, environment_horizon=horizon,
                  seconds_per_base_decision=ltm.CONTROL_STEPS / ltm.CONTROL_HZ,
                  repeat_stops_on="milestone, episode end or budget" if middle else
                  ("feedback change, milestone, episode end or budget" if not skills else None),
                  budget_source=(lti.BUDGET["source"] if middle else lts.BUDGET["source"] if skills else None),
                  max_consecutive_transport_errors=3, request_timeout_seconds=getattr(client, "timeout", None),
                  output_token_limit_enforced=transport == "openai",
                  observation_cameras=list(ltm.CAMERAS), observation_tile_size=list(ltm.CAMERA_SIZE),
                  observation_renderer="MuJoCo native offscreen renderer (no Cycles exporter for RoboCasa)",
                  action_interface=interface, recipe_channel="text_when_legible",
                  skills_read_simulator_state=bool(skills),
                  interactions_resolved_by_rule=middle,
                  observation_only=condition == "observation_only", information_condition=condition,
                  oracle_supplied=False,
                  initial_digest=digest(env), sources={p: sha(ROOT / p) for p in sources},
                  started_utc=datetime.now(timezone.utc).isoformat(), mission=mission,
                  stop_after_milestones=stop_after,
                  milestone_metrics="milestones.json (evaluator-only; never shown to the model; steps are "
                                    "native control steps)",
                  milestone_reference_trace=meter.reference_trace,
                  scope="Single-seed pilot; not a full long-horizon memory benchmark or an ablation."
                        + (f" Scored on the first {stop_after} milestones only." if stop_after else "")
                        + (" Assisted skills: scripted controllers with simulator state execute each skill;"
                           " report separately from observation-only runs." if skills else "")
                        + (" Assisted interactions: the model drives the base; each interaction is resolved by"
                           " rule from simulator state (docs/middle-interface.md); report separately." if middle
                           else ""))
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

    def status(state):
        ms, usage = milestones(env), meter.usage()  # tokens None while unmetered, never 0
        return dict(status=state, model=model, interface=interface, model_decisions=policy.calls,
                    primitive_actions=counts["primitives"], control_steps=counts["control"],
                    milestones_completed=sum(ms.values()), required=len(ms),
                    completed=[k for k, v in ms.items() if v], elapsed_wall_seconds=time.monotonic() - started,
                    simulated_seconds=float(env.sim.data.time), input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"])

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
                        # repeat (for "none" only) stops on a milestone, the episode's end or the
                        # budget, not on feedback (Wildlands parity)
                        for _ in range(min(repeat, max_actions - counts["primitives"])):
                            before = done_count()
                            heard = ui.step(action)
                            counts["primitives"] += 1
                            feedback.extend(heard)
                            latched = done_count() > before
                            write_row(stream, call, action, heard, latched)
                            if env.done or latched or counts["control"] >= max_control:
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
                            if env.done or latched or heard:
                                break
                    save(directory / "status.json", status("running"))
                    print(f"decision {call}/{max_calls}: {done_count()}/21 milestones, "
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
                       # evaluator-only counts: never shown to the model
                       evaluator=dict(opens_during_restore=state.get("opens_during_restore"),
                                      wrong_opens=state.get("wrong_opens"), oven_lock=env.lock_state(),
                                      knobs=env.knob_state(), knob_memory=state.get("knob_memory"),
                                      interface=ui.evaluator() if middle else None),
                       score_available=counts["control"] > 0)
        summary.update(summary_metrics(milestones_data, meter.usage()))
        save(directory / "summary.json", summary)
        save(directory / "status.json", summary)
        env.close()
    verify_run(directory)
    print(json.dumps(dict(world="lemon_tart", interface=interface, stop_reason=reason,
                          milestones=summary["milestones_completed"],
                          score_available=summary["score_available"])), flush=True)
    return summary


def make_client(args):
    if args.transport == "claude":
        from owb.bench.baselines.claude_policy import ClaudeClient
        return ClaudeClient(args.account_home or Path("~/.claude"), executable=args.executable or "claude",
                            timeout=args.timeout)
    if args.transport == "codex":
        from owb.bench.baselines.codex_policy import CodexClient
        return CodexClient(args.account_home, executable=args.executable or "codex", timeout=args.timeout)
    from openai import OpenAI
    return OpenAI(timeout=args.timeout, max_retries=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--interface", choices=INTERFACES, default="middle",
                   help="middle (default): model-driven base, rule-resolved interactions (assisted_interactions); "
                        "low_level: observation-only primitives; skills: assisted skills")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--transport", choices=("claude", "codex", "openai"), default="claude")
    p.add_argument("--account-home", type=Path, help="Saved CLI login (~/.claude for claude, a CODEX_HOME for codex)")
    p.add_argument("--executable", help="CLI executable for the claude or codex transport")
    p.add_argument("--model", default="claude-fable-5-2")
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="medium")
    p.add_argument("--max-calls", type=int, default=None,
                   help="Model calls; default: middle and skills 2x their oracle (lemon_tart_interact.BUDGET, "
                        "lemon_tart_skills.BUDGET), low_level 200")
    p.add_argument("--max-actions", type=int, default=None,
                   help="Decisions (middle: base decisions and interactions; others: 0.2 s primitives); "
                        "default: middle and skills 2x their oracle, low_level 5000")
    p.add_argument("--wall-seconds", type=float, default=None,
                   help="Wall-clock cap; default: middle 12 h, skills 4 h (their BUDGET), low_level 1 h")
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--memory-chars", type=int, default=6000)
    p.add_argument("--stop-after-milestones", type=int)
    args = p.parse_args()
    wall = 1 if args.wall_seconds is None else args.wall_seconds
    if min(args.max_calls or 1, args.max_actions or 1, wall, args.timeout, args.memory_chars,
           args.stop_after_milestones or 1) <= 0:
        p.error("Limits must be positive")
    if args.transport == "codex" and args.account_home is None:
        p.error("--account-home is required for Codex")
    folder = args.output / f"lemon-tart-{args.interface.replace('_', '-')}-seed-{args.seed}"
    if folder.exists():
        p.error("Output folder already exists")
    install_stop_handler()
    summary = run(folder, make_client(args), seed=args.seed, model=args.model, effort=args.effort,
                  max_calls=args.max_calls, max_actions=args.max_actions, wall_seconds=args.wall_seconds,
                  memory_chars=args.memory_chars, transport=args.transport, stop_after=args.stop_after_milestones,
                  interface=args.interface)
    save(args.output / "results.json", [summary])


if __name__ == "__main__":
    main()
