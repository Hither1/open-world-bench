"""Task runs, versioned suite manifests, deterministic replay and grouped reports.

Agents receive detached observations and their own action space, never evaluator
info or an environment handle. Native action schemas are preserved.
"""
from collections import defaultdict
from copy import deepcopy
import hashlib
import importlib
from importlib import metadata, resources
import json
from pathlib import Path
import platform
import time

import numpy as np
from gymnasium import spaces

from .local_eval import LocalActionEvaluator, aggregate_local_eval, env_health
from .milestones import (MilestoneTracker, aggregate_milestone_efficiency, env_milestone_info,
                         extract_completed_milestones, extract_usage)
from .tasks import get_task

FORMAT_VERSION = 1


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    if isinstance(value, set):
        return sorted(plain(v) for v in value)
    return value


def digest(value):
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(plain(value), indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def provenance():
    """Hash both installed simulators; no Git checkout is needed."""
    source = hashlib.sha256()
    for name in ("owb", "open_world_bench"):
        root = Path(importlib.import_module(name).__file__).parent
        for path in sorted(root.rglob("*.py")):
            source.update(f"{name}/{path.relative_to(root)}\0".encode())
            source.update(path.read_bytes())
    versions = {}
    for name in ("open-world-bench", "numpy", "gymnasium", "scipy"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "source checkout"
    return dict(source_sha256=source.hexdigest(), packages=versions, python=platform.python_version())


def load_suite(name):
    if name not in ("smoke-v1", "core-v1", "memory-v1"):
        raise ValueError("Unknown suite; choose smoke-v1, core-v1 or memory-v1")
    return json.loads(resources.files("owb").joinpath(f"bench/suites/{name}.json").read_text())


class SampleAgent:
    def __init__(self, action_space):
        self.action_space = action_space

    def reset(self, seed):
        self.action_space.seed(seed)

    def __call__(self, observation):
        return self.action_space.sample()


def agent_factory(name):
    if name == "random":
        return SampleAgent
    if name == "demo":
        from .rollout import DemoPolicy
        return lambda action_space: DemoPolicy()
    module, separator, attribute = name.partition(":")
    if not separator or not module or not attribute:
        raise ValueError("Agent must be random, demo, or an importable module:Class")
    factory = getattr(importlib.import_module(module), attribute)
    if not callable(factory):
        raise ValueError("Agent factory must be callable")
    return factory


def restore_action(space, value):
    if isinstance(space, spaces.Dict):
        if isinstance(value, dict) and "robot" in space.spaces and set(space.spaces) - set(value) == {"robot"}:
            # schema-4 recordings predate the robot control
            value = dict(value, robot=[0.0] * space.spaces["robot"].shape[0])
        if not isinstance(value, dict) or set(value) != set(space.spaces):
            raise ValueError("Action fields do not match the task's action space")
        return {key: restore_action(subspace, value[key]) for key, subspace in space.spaces.items()}
    if isinstance(space, spaces.Discrete):
        return value
    return np.asarray(value, dtype=space.dtype)


def outcome(spec, env, info):
    return (bool(info.get("success", False)) if spec.success_defined else None,
            info.get("task_progress"))


def state_digest(env, observation, info):
    native = getattr(env, "native", env)
    method = getattr(native, "state_digest", None)
    return digest(dict(state=method() if method else None, observation=observation, info=info))


def native_config_record(native_config):
    """A native config passed to run_task, as config.json keeps it (verify_task rebuilds it)."""
    from dataclasses import asdict
    if native_config is None:
        return None
    cls = type(native_config)
    return dict(type=f"{cls.__module__}:{cls.__qualname__}", fields=plain(asdict(native_config)))


def make_task_env(spec, seed, native_config=None):
    """spec.make, with the native config only when there is one (TaskSpec.make stand-ins
    that take only the seed keep working)."""
    return spec.make(seed) if native_config is None else spec.make(seed, native_config=native_config)


def native_config_from(record):
    if not record:
        return None
    module, name = record["type"].split(":")
    return getattr(importlib.import_module(module), name)(**record["fields"])


def run_task(task_id, output, *, agent="random", seed=7, max_steps=None, suite=None, native_config=None):
    """`native_config` reaches a task's non-default native setup (the lemon tart's 12-D control:
    LemonTartConfig(interface="native")); its own budget (task_max_steps) is then the ceiling."""
    spec = get_task(task_id)
    ceiling = getattr(native_config, "task_max_steps", None) or spec.max_steps
    limit = ceiling if max_steps is None else max_steps
    if type(limit) is not int or not 0 < limit <= ceiling:
        raise ValueError(f"max_steps must be between 1 and {ceiling}")
    if agent == "demo" and not spec.demo_supported:
        raise ValueError("demo supports shared-interface tasks only; use random or a custom agent")
    factory = agent_factory(agent)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config = dict(format_version=FORMAT_VERSION, task=spec.metadata(), seed=seed,
                  agent=agent, max_steps=limit,
                  information_condition=getattr(native_config, "information_condition", "native_observation"),
                  native_config_override=native_config_record(native_config),
                  start="reset", memory="reset_each_episode", suite=suite,
                  observation_renderer="native sensor renderer", presentation_renderer=None,
                  provenance=provenance())
    module = importlib.import_module(factory.__module__)
    source_file = getattr(module, "__file__", None)
    config["agent_source"] = dict(module=module.__name__,
                                 sha256=file_hash(source_file) if source_file else None)
    write_json(output / "config.json", config)
    steps = 0
    try:
        with make_task_env(spec, seed, native_config) as env:
            # The agent owns this copy; seeding or editing it cannot mutate the simulator.
            policy = factory(deepcopy(env.action_space))
            if not callable(policy) or not callable(getattr(policy, "reset", None)):
                raise ValueError("Agent must implement reset(seed) and __call__(observation)")
            obs, info = env.reset(seed=seed)
            policy.reset(seed)
            config["initial_digest"] = state_digest(env, obs, info)
            from dataclasses import asdict
            native = getattr(env, "native", env)
            config["native_config"] = asdict(native.cfg)
            # the default lemon tart is the middle interface: assisted_interactions, as its runner says
            config["information_condition"] = getattr(native.cfg, "information_condition", "native_observation")
            config["action_interface"] = getattr(native.cfg, "interface", "common")
            write_json(output / "config.json", config)
            required, _, sim0 = env_milestone_info(env)
            tracker = MilestoneTracker(required=required, base_steps=0,
                                       base_simulated_seconds=sim0 or 0.0)
            local_eval = LocalActionEvaluator(base_steps=0, base_simulated_seconds=sim0 or 0.0,
                                              initial_health=info.get("health", env_health(env)))
            started = time.monotonic()
            episode_return = 0.0
            terminated = truncated = False
            with (output / "actions.jsonl").open("w") as stream:
                for steps in range(1, limit + 1):
                    action = policy(deepcopy(obs))
                    if not env.action_space.contains(action):
                        raise ValueError("Agent returned an action outside the task's action space")
                    current_ms = getattr(getattr(native, "current", None), "id", None)
                    obs, reward, terminated, truncated, info = env.step(action)
                    episode_return += float(reward)
                    usage = extract_usage(policy, decisions=steps)
                    tracker.record_step(events=info.get("events", ()), steps=steps,
                                        wall_seconds=time.monotonic() - started,
                                        simulated_seconds=info.get("simulated_seconds"),
                                        usage=usage)
                    local_eval.record_step(events=info.get("events", ()), steps=steps,
                                           simulated_seconds=info.get("simulated_seconds"),
                                           decision=steps, milestone=current_ms,
                                           health=info.get("health", env_health(env)))
                    row = dict(step=steps, action=plain(action), reward=float(reward),
                               terminated=bool(terminated), truncated=bool(truncated))
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    if terminated or truncated:
                        break
            wall_seconds = time.monotonic() - started
            _, completed_ids, sim_end = env_milestone_info(env)
            sim_seconds = info.get("simulated_seconds", sim_end)
            final_usage = extract_usage(policy, decisions=steps)
            milestones_data = tracker.finish(steps=steps, wall_seconds=wall_seconds,
                                             simulated_seconds=sim_seconds, usage=final_usage,
                                             completed_ids=completed_ids or None)
            local_data = local_eval.finish(steps=steps)
            write_json(output / "milestones.json", milestones_data)
            write_json(output / "local_eval.json", local_data)
            success, progress = outcome(spec, env, info)
            summary = dict(task_id=task_id, seed=seed, steps=steps, success=success,
                           success_defined=spec.success_defined, task_progress=progress,
                           episode_return=episode_return,
                           elapsed_wall_seconds=milestones_data["totals"]["wall_seconds"],
                           simulated_seconds=milestones_data["totals"]["simulated_seconds"],
                           decisions=milestones_data["totals"]["decisions"],
                           usage=final_usage,
                           milestones_completed=milestones_data["completed_count"],
                           milestones_required=milestones_data["required"],
                           milestone_efficiency=milestones_data["summary"],
                           milestone_trace=milestones_data["entries"],
                           local_eval=local_data["summary"],
                           stop_reason="terminated" if terminated else "time_limit" if truncated else "action_limit",
                           final_digest=state_digest(env, obs, info),
                           actions_sha256=file_hash(output / "actions.jsonl"), status="finished")
            write_json(output / "summary.json", summary)
        verify_task(output)
        return summary
    except Exception as exc:
        write_json(output / "error.json", dict(status="error", error_type=type(exc).__name__, steps=steps))
        raise


def verify_task(directory):
    directory = Path(directory)
    # A previous success must not survive a failed re-verification.
    verification = directory / "verification.json"
    verification.unlink(missing_ok=True)
    config = json.loads((directory / "config.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if config.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported recording format")
    if config["provenance"] != provenance():
        raise ValueError("Replay requires the recorded simulator sources and dependency versions")
    if file_hash(directory / "actions.jsonl") != summary["actions_sha256"]:
        raise ValueError("Action log checksum differs")
    spec = get_task(config["task"]["id"])
    if spec.metadata() != config["task"]:
        raise ValueError("Task specification changed")
    with make_task_env(spec, config["seed"], native_config_from(config.get("native_config_override"))) as env:
        obs, info = env.reset(seed=config["seed"])
        if state_digest(env, obs, info) != config["initial_digest"]:
            raise ValueError("Initial state differs")
        count = 0
        episode_return = 0.0
        terminated = truncated = False
        replayed_milestones = []
        seen_milestones = set()
        native = getattr(env, "native", env)
        _, _, sim0 = env_milestone_info(env)
        replayed_local = LocalActionEvaluator(base_steps=0, base_simulated_seconds=sim0 or 0.0,
                                              initial_health=info.get("health", env_health(env)))
        with (directory / "actions.jsonl").open() as stream:
            for count, line in enumerate(stream, 1):
                if terminated or truncated or count > config["max_steps"]:
                    raise ValueError("Action log exceeds episode limits")
                row = json.loads(line)
                action = restore_action(env.action_space, row["action"])
                current_ms = getattr(getattr(native, "current", None), "id", None)
                obs, reward, terminated, truncated, info = env.step(action)
                if (row["step"], row["reward"], row["terminated"], row["truncated"]) != (
                        count, float(reward), bool(terminated), bool(truncated)):
                    raise ValueError(f"Replay diverged at step {count}")
                for mid in extract_completed_milestones(info.get("events", ())):
                    if mid not in seen_milestones:
                        seen_milestones.add(mid)
                        replayed_milestones.append((mid, count))
                replayed_local.record_step(events=info.get("events", ()), steps=count,
                                           simulated_seconds=info.get("simulated_seconds"),
                                           decision=count, milestone=current_ms,
                                           health=info.get("health", env_health(env)))
                episode_return += float(reward)
        success, progress = outcome(spec, env, info)
        if (count != summary["steps"] or count == 0 or
                state_digest(env, obs, info) != summary["final_digest"] or
                (success, progress, episode_return) !=
                (summary["success"], summary["task_progress"], summary["episode_return"])):
            raise ValueError("Final state or score differs")
    milestones_path = directory / "milestones.json"
    milestones_sha = None
    if milestones_path.is_file():
        milestones_data = json.loads(milestones_path.read_text())
        recorded_milestones = [(e["milestone"], e["cumulative"]["steps"])
                               for e in milestones_data.get("entries", ())]
        if recorded_milestones != replayed_milestones:
            raise ValueError("Milestone trace differs from replayed episode")
        if "milestone_trace" in summary and summary["milestone_trace"] != milestones_data.get("entries"):
            raise ValueError("Summary milestone trace differs from milestones.json")
        milestones_sha = file_hash(milestones_path)
    local_path = directory / "local_eval.json"
    local_sha = None
    if local_path.is_file():
        local_data = json.loads(local_path.read_text())
        expected_local = replayed_local.finish(steps=count)["summary"]
        if local_data.get("summary") != expected_local:
            raise ValueError("Local evaluation differs from replayed episode")
        if "local_eval" in summary and summary["local_eval"] != local_data.get("summary"):
            raise ValueError("Summary local evaluation differs from local_eval.json")
        local_sha = file_hash(local_path)
    result = dict(replay_verified=True, checked_actions=count,
                  config_sha256=file_hash(directory / "config.json"),
                  summary_sha256=file_hash(directory / "summary.json"),
                  actions_sha256=summary["actions_sha256"])
    if milestones_sha is not None:
        result["milestones_sha256"] = milestones_sha
    if local_sha is not None:
        result["local_eval_sha256"] = local_sha
    write_json(verification, result)
    return result


def report_runs(roots):
    """Keep different tasks, budgets, agents, conditions and code versions apart."""
    groups, excluded, seen = defaultdict(list), [], set()
    for root in roots:
        for path in sorted(Path(root).rglob("config.json")):
            folder = path.parent.resolve()
            if folder in seen:
                continue
            seen.add(folder)
            config = json.loads(path.read_text())
            if config.get("format_version") != FORMAT_VERSION:
                excluded.append(dict(directory=str(folder), reason="legacy format; use checkpoint_report"))
                continue
            try:
                summary = json.loads((folder / "summary.json").read_text())
                verified = json.loads((folder / "verification.json").read_text())
                if (folder / "error.json").exists() or not verified.get("replay_verified"):
                    raise ValueError("failed run")
                for file, field in (("config.json", "config_sha256"), ("summary.json", "summary_sha256"),
                                    ("actions.jsonl", "actions_sha256")):
                    if file_hash(folder / file) != verified[field]:
                        raise ValueError("changed recording")
                if "milestones_sha256" in verified:
                    if file_hash(folder / "milestones.json") != verified["milestones_sha256"]:
                        raise ValueError("changed milestones")
                if "local_eval_sha256" in verified:
                    if file_hash(folder / "local_eval.json") != verified["local_eval_sha256"]:
                        raise ValueError("changed local_eval")
            except (OSError, ValueError, KeyError):
                excluded.append(dict(directory=str(folder), reason="incomplete, failed or unverified recording"))
                continue
            milestones_path = folder / "milestones.json"
            if milestones_path.is_file():
                m_record = json.loads(milestones_path.read_text())
            else:
                m_record = dict(
                    entries=summary.get("milestone_trace") or [],
                    totals=dict(
                        steps=summary.get("steps"),
                        decisions=summary.get("decisions"),
                        wall_seconds=summary.get("elapsed_wall_seconds"),
                        simulated_seconds=summary.get("simulated_seconds"),
                        **(summary.get("usage") or {}),
                    ),
                )
            local_path = folder / "local_eval.json"
            local_summary = (json.loads(local_path.read_text()).get("summary")
                             if local_path.is_file() else summary.get("local_eval"))
            group = {key: config[key] for key in ("task", "agent", "max_steps", "information_condition",
                                                 "start", "memory", "suite", "provenance", "agent_source")}
            groups[json.dumps(group, sort_keys=True)].append((summary, m_record, local_summary))
    result = []
    for key, items in sorted(groups.items()):
        episodes = [s for s, _, _ in items]
        m_records = [m for _, m, _ in items]
        local_summaries = [ls for _, _, ls in items]
        group = json.loads(key)
        scored = [e for e in episodes if e["success_defined"]]
        group.update(episodes=len(episodes), seeds=[e["seed"] for e in episodes],
                     success_rate=sum(e["success"] for e in scored) / len(scored) if scored else None,
                     mean_task_progress=float(np.mean([e["task_progress"] for e in episodes
                                                       if e["task_progress"] is not None]))
                     if any(e["task_progress"] is not None for e in episodes) else None,
                     efficiency=aggregate_milestone_efficiency(m_records),
                     local_eval=aggregate_local_eval(local_summaries))
        result.append(group)
    return dict(groups=result, excluded=excluded)
