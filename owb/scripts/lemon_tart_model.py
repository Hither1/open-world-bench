"""Run a bounded observation-only model episode on the 21-milestone lemon tart.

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
import time

import numpy as np

from owb.bench.baselines import lemon_tart_model as ltm

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("owb/tasks/lemon_tart_env.py", "owb/tasks/lemon_tart_flow.py", "owb/tasks/lemon_tart_prep.py",
           "owb/tasks/lemon_tart_lock.py", "owb/tasks/lemon_tart.py",
           "owb/bench/baselines/lemon_tart_model.py", "owb/bench/baselines/wildlands_model.py",
           "owb/bench/baselines/codex_policy.py", "owb/bench/baselines/claude_policy.py",
           "owb/scripts/lemon_tart_model.py")
TRANSIENT = ("timed out", "inference failed")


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


def observe(env, control, feedback):
    return {"rgb": render(env), "proprio": control.proprio(),
            "feedback": "; ".join(feedback) if feedback else "nothing felt or heard",
            "recipe": env.read_recipe(), "simulated_seconds": float(env.sim.data.time)}


def verify_run(directory):
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if sha(directory / "actions.jsonl") != summary["actions_sha256"]:
        raise RuntimeError("Action log hash differs")
    env = build_env(config["seed"], config["environment_horizon"])
    try:
        if digest(env) != config["initial_digest"]:
            raise RuntimeError("Initial state differs on replay")
        count = 0
        for line in (directory / "actions.jsonl").read_text().splitlines():
            row = json.loads(line)
            for native in row["native"]:
                env.step(np.array(native, dtype=np.float64))
                count += 1
            if "digest" in row and digest(env) != row["digest"]:
                raise RuntimeError(f"Replay diverged at control step {row['control_step']}")
        if digest(env) != summary["final_digest"]:
            raise RuntimeError("Final state differs on replay")
        if milestones(env) != summary["milestones"]:
            raise RuntimeError("Milestones differ on replay")
        result = dict(replay_verified=True, checked_control_steps=count, final_digest=digest(env),
                      milestones_completed=sum(milestones(env).values()), actions_sha256=summary["actions_sha256"])
        save(directory / "verification.json", result)
        return result
    finally:
        env.close()


def run(directory, client, *, seed=1, model="claude-fable-5-2", effort="medium", max_calls=200,
        max_actions=5000, wall_seconds=3600, memory_chars=6000, transport="claude", stop_after=None):
    from PIL import Image
    from owb.bench.baselines.claude_policy import ClaudePolicyError
    from owb.bench.baselines.codex_policy import CodexPolicyError

    directory.mkdir(parents=True, exist_ok=False)
    for name in ("observations", "requests", "responses"):
        (directory / name).mkdir()
    horizon = max_actions * ltm.CONTROL_STEPS + 10  # the runner's budgets end the episode, not robosuite
    env = build_env(seed, horizon)
    control = ltm.Control(env)
    senses = ltm.Senses(env, control)
    mission = env.instruction()
    policy = ltm.LemonTartModelPolicy(client, model=model, effort=effort, memory_chars=memory_chars,
                                      max_calls=max_calls)
    config = dict(world="lemon_tart", task="lemon_tart_21", seed=seed, model=model, transport=transport,
                  reasoning_effort=effort, max_model_decisions=max_calls, max_primitive_actions=max_actions,
                  max_wall_seconds=wall_seconds, memory_chars=memory_chars, history_steps=6,
                  max_action_repeat=ltm.MAX_REPEAT, control_steps_per_action=ltm.CONTROL_STEPS,
                  seconds_per_action=ltm.CONTROL_STEPS / ltm.CONTROL_HZ, environment_horizon=horizon,
                  max_consecutive_transport_errors=3, request_timeout_seconds=getattr(client, "timeout", None),
                  output_token_limit_enforced=transport == "openai",
                  observation_cameras=list(ltm.CAMERAS), observation_tile_size=list(ltm.CAMERA_SIZE),
                  observation_renderer="MuJoCo native offscreen renderer (no Cycles exporter for RoboCasa)",
                  action_interface="low_level_primitives", skills=None,
                  recipe_channel="text_when_legible",
                  observation_only=True, information_condition="observation_only", oracle_supplied=False,
                  initial_digest=digest(env), sources={p: sha(ROOT / p) for p in SOURCES},
                  started_utc=datetime.now(timezone.utc).isoformat(), mission=mission,
                  stop_after_milestones=stop_after,
                  scope="Single-seed pilot; not a full long-horizon memory benchmark or an ablation."
                        + (f" Scored on the first {stop_after} milestones only." if stop_after else ""))
    save(directory / "config.json", config)
    (directory / "control-guide.txt").write_text(policy.guide)
    started = time.monotonic()
    reason, failure, transport_errors = "running", None, 0
    primitives, control_steps, feedback = 0, 0, []

    def done_count():
        return sum(milestones(env).values())

    def status(state):
        ms = milestones(env)
        return dict(status=state, model=model, model_decisions=policy.calls, primitive_actions=primitives,
                    control_steps=control_steps, milestones_completed=sum(ms.values()), required=len(ms),
                    completed=[k for k, v in ms.items() if v], elapsed_wall_seconds=time.monotonic() - started,
                    simulated_seconds=float(env.sim.data.time), input_tokens=policy.input_tokens,
                    output_tokens=policy.output_tokens)

    save(directory / "status.json", status("running"))
    try:
        with (directory / "actions.jsonl").open("w") as stream:
            while not env.done:
                if policy.calls >= max_calls:
                    reason = "model_decision_limit"; break
                if primitives >= max_actions:
                    reason = "primitive_action_limit"; break
                if time.monotonic() - started >= wall_seconds:
                    reason = "wall_time_limit"; break
                if stop_after and done_count() >= stop_after:
                    reason = "milestone_target_reached"; break
                obs = observe(env, control, feedback)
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
                    if policy.last_request is not None:
                        save(directory / "requests" / f"{call:04}.json", policy.last_request)
                    if policy.last_response is not None:
                        save(directory / "responses" / f"{call:04}.json", policy.last_response)
                feedback = []
                for _ in range(min(repeat, max_actions - primitives)):
                    before = done_count()
                    control.begin(action)
                    natives, reward = [], 0.0
                    for _ in range(ltm.CONTROL_STEPS):
                        native = control.native()
                        natives.append(native.tolist())  # log before stepping: robosuite edits the array in place
                        _, r, terminated, _ = env.step(native.copy())
                        reward += float(r)
                        control_steps += 1
                        if terminated:
                            break
                    primitives += 1
                    heard = senses.update()
                    feedback.extend(heard)
                    latched = done_count() > before
                    row = dict(primitive=primitives, control_step=control_steps, decision=call,
                               action=action, native=natives, reward=reward, feedback=heard,
                               seconds=float(env.sim.data.time))
                    if latched:
                        row["milestones"] = [k for k, v in milestones(env).items() if v]
                        row["digest"] = digest(env)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    if env.done or latched or heard:
                        break
                save(directory / "status.json", status("running"))
                print(f"decision {call}/{max_calls}: {done_count()}/21 milestones, {primitives} actions", flush=True)
            if env.done:
                reason = "success" if env.evaluator_state()["success"] else "environment_time_limit"
    except Exception as error:
        reason = "inference_or_interface_error"
        failure = dict(type=type(error).__name__, code=getattr(error, "code", None))
        if isinstance(error, (CodexPolicyError, ClaudePolicyError)):
            failure["reason"] = str(error)
        save(directory / "error.json", failure)
    finally:
        state = env.evaluator_state()
        summary = dict(**status("finished"), stop_reason=reason, success=bool(state["success"]),
                       milestones=milestones(env), failure=failure, final_digest=digest(env),
                       actions_sha256=sha(directory / "actions.jsonl"), final_memory=policy.memory,
                       # evaluator-only counts: never shown to the model
                       evaluator=dict(opens_during_restore=state.get("opens_during_restore"),
                                      wrong_opens=state.get("wrong_opens"), oven_lock=env.lock_state(),
                                      knobs=env.knob_state()),
                       score_available=primitives > 0)
        save(directory / "summary.json", summary)
        save(directory / "status.json", summary)
        env.close()
    verify_run(directory)
    print(json.dumps(dict(world="lemon_tart", stop_reason=reason, milestones=summary["milestones_completed"],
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--transport", choices=("claude", "codex", "openai"), default="claude")
    p.add_argument("--account-home", type=Path, help="Saved CLI login (~/.claude for claude, a CODEX_HOME for codex)")
    p.add_argument("--executable", help="CLI executable for the claude or codex transport")
    p.add_argument("--model", default="claude-fable-5-2")
    p.add_argument("--effort", choices=("low", "medium", "high", "xhigh", "max"), default="medium")
    p.add_argument("--max-calls", type=int, default=200)
    p.add_argument("--max-actions", type=int, default=5000, help="Primitive actions (0.2 s each); 5000 = the 20000-step pilot horizon")
    p.add_argument("--wall-seconds", type=float, default=3600)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--memory-chars", type=int, default=6000)
    p.add_argument("--stop-after-milestones", type=int)
    args = p.parse_args()
    if min(args.max_calls, args.max_actions, args.wall_seconds, args.timeout, args.memory_chars,
           args.stop_after_milestones or 1) <= 0:
        p.error("Limits must be positive")
    if args.transport == "codex" and args.account_home is None:
        p.error("--account-home is required for Codex")
    folder = args.output / f"lemon-tart-seed-{args.seed}"
    if folder.exists():
        p.error("Output folder already exists")
    summary = run(folder, make_client(args), seed=args.seed, model=args.model, effort=args.effort,
                  max_calls=args.max_calls, max_actions=args.max_actions, wall_seconds=args.wall_seconds,
                  memory_chars=args.memory_chars, transport=args.transport, stop_after=args.stop_after_milestones)
    save(args.output / "results.json", [summary])


if __name__ == "__main__":
    main()
