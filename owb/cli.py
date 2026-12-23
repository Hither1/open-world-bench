"""Public command line interface: python -m owb or owb."""
import argparse
import json
from pathlib import Path
import sys

from .bench.evaluation import (agent_factory, digest, load_suite, report_runs, run_task,
                               verify_task, write_json)
from .bench.milestones import format_duration, format_num, format_tokens
from .bench.tasks import get_task, task_specs


def print_report(result):
    print("| Task | Agent | Suite | Action budget | Episodes | Success | Mean progress | Mean steps | Wall time | Tokens | Steps/milestone | Harmful | Harm-free |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for group in result["groups"]:
        success = "n/a" if group["success_rate"] is None else f"{100 * group['success_rate']:.1f}%"
        progress = "n/a" if group["mean_task_progress"] is None else f"{100 * group['mean_task_progress']:.1f}%"
        suite = group["suite"] or {}
        label = suite.get("id", "individual")
        if suite.get("max_steps_override") is not None:
            label += " (override)"
        eff = group.get("efficiency") or {}
        totals = eff.get("episode_totals") or {}
        per_ms = eff.get("mean_per_milestone") or {}
        loc = group.get("local_eval") or {}
        harm_free = "n/a" if loc.get("harm_free_rate") is None else f"{100 * loc['harm_free_rate']:.1f}%"
        print(f"| {group['task']['id']} | {group['agent']} | {label} | {group['max_steps']} | "
              f"{group['episodes']} | {success} | {progress} | "
              f"{format_num(totals.get('steps'), 1)} | {format_duration(totals.get('wall_seconds'))} | "
              f"{format_tokens(totals.get('all_tokens'))} | {format_num(per_ms.get('steps'), 1)} | "
              f"{format_num(loc.get('mean_harmful_events'), 1)} | {harm_free} |")
    milestone_rows = []
    for group in result["groups"]:
        eff = group.get("efficiency") or {}
        for rank, stats in (eff.get("to_milestone") or {}).items():
            cum = stats["mean_cumulative"]
            delta = stats["mean_delta"]
            milestone_rows.append((
                group["task"]["id"], group["agent"], rank,
                f"{stats['reached_episodes']}/{group['episodes']}",
                format_num(cum.get("steps"), 1), format_num(cum.get("decisions"), 1),
                format_duration(cum.get("wall_seconds")), format_duration(cum.get("simulated_seconds")),
                format_tokens(cum.get("all_tokens")), format_num(cum.get("memory_llm_calls"), 1),
                format_num(delta.get("steps"), 1),
            ))
    if milestone_rows:
        print("\nMilestone attainment efficiency (cumulative means among episodes reaching milestone #k):")
        print("| Task | Agent | Milestone # | Reached | Steps | Decisions | Wall time | Sim time | Tokens | Mem calls | Delta steps |")
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in milestone_rows:
            print("| " + " | ".join(row) + " |")
    local_rows = []
    for group in result["groups"]:
        loc = group.get("local_eval")
        if not loc:
            continue
        cats = loc.get("mean_by_category") or {}
        if loc.get("mean_harmful_events", 0) or loc.get("mean_control_error_events", 0):
            local_rows.append((
                group["task"]["id"], group["agent"],
                f"{100 * loc['harm_free_rate']:.1f}%",
                format_num(loc.get("mean_harmful_events"), 1),
                format_num(cats.get("survival_harm"), 1),
                format_num(cats.get("resource_harm"), 1),
                format_num(cats.get("mechanism_harm"), 1),
                format_num(loc.get("mean_repeated_harm_events"), 1),
                format_num(loc.get("mean_health_lost"), 1),
                format_num(loc.get("mean_control_error_events"), 1),
            ))
    if local_rows:
        print("\nLocal action quality and harmful-action breakdown (per-episode means):")
        print("| Task | Agent | Harm-free | Harmful | Survival | Resource | Mechanism | Repeated | Health lost | Ctrl errors |")
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in local_rows:
            print("| " + " | ".join(row) + " |")
    if result["excluded"]:
        print("\nExcluded recordings:")
        for item in result["excluded"]:
            print(f"- {item['directory']}: {item['reason']}")
    print("\nEach row preserves its protocol and runtime provenance; --json shows full details.")


LEMON_TASK = "mobile_manipulation/lemon-tart-v1"
LEMON_INTERFACES = ("middle", "native", "skills")


def lemon_native_config(task, interface):
    """The lemon tart's native_config for `owb run --lemon-interface`: None (the task's default,
    the middle interface) or LemonTartConfig(interface=...). The skills interface has no
    common-action form: it is driven by the model runner, which also holds its budget."""
    if interface is None:
        return None
    if task != LEMON_TASK:
        raise ValueError(f"--lemon-interface applies to {LEMON_TASK} only")
    if interface == "skills":
        raise ValueError("the lemon tart's skills interface (assisted_skills) runs in the model runner: "
                         "python -m owb.scripts.lemon_tart_model --interface skills (budget: "
                         "owb.bench.baselines.lemon_tart_skills.BUDGET)")
    from .tasks.lemon_tart_bench import LemonTartConfig

    return LemonTartConfig(interface=interface)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="owb", description="Run and evaluate Open-World Bench tasks.")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List runnable tasks and their scope")
    listing.add_argument("--json", action="store_true")
    run = commands.add_parser("run", help="Run one task and verify its recorded actions")
    run.add_argument("--task", required=True)
    run.add_argument("--agent", "--policy", default="random", help="random, demo, or module:Class")
    run.add_argument("--seed", type=int, default=7)
    run.add_argument("--max-steps", type=int, default=100, help="Agent calls/actions; default 100")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--lemon-interface", choices=LEMON_INTERFACES, default=None,
                     help="mobile_manipulation/lemon-tart-v1 only: middle (default; assisted_interactions), "
                          "native (the PandaOmron's 12-D action, its own 30,000-step budget) or skills "
                          "(assisted_skills; runs in the model runner, owb.scripts.lemon_tart_model)")
    evaluate = commands.add_parser("evaluate", help="Run a versioned suite sequentially")
    evaluate.add_argument("--suite", choices=("smoke-v1", "core-v1", "memory-v1"), required=True)
    evaluate.add_argument("--agent", "--policy", default="random")
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--dry-run", action="store_true", help="Print the protocol and jobs without creating environments")
    evaluate.add_argument("--max-steps", type=int, help="Diagnostic override; recorded separately from the suite protocol")
    replay = commands.add_parser("verify", help="Replay an episode without calling the agent")
    replay.add_argument("directory", type=Path)
    report = commands.add_parser("report", help="Report verified results, grouped by task and protocol")
    report.add_argument("runs", type=Path, nargs="+")
    report.add_argument("--output", type=Path, help="Optional JSON output; existing files are preserved")
    report.add_argument("--json", action="store_true", help="Print full machine-readable results")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            rows = [task.metadata() for task in task_specs()]
            if args.json:
                print(json.dumps(rows, indent=2))
            else:
                for task in task_specs():
                    print(f"{task.public_id:30} {task.scope:20} {task.description}")
                print("\nMinecraft and RoboCasa use external setup; see docs/release.md.")
            return
        if args.command == "run":
            result = run_task(args.task, args.output, agent=args.agent, seed=args.seed, max_steps=args.max_steps,
                              native_config=lemon_native_config(args.task, args.lemon_interface))
        elif args.command == "verify":
            result = verify_task(args.directory)
        elif args.command == "report":
            result = report_runs(args.runs)
            if args.output:
                if args.output.exists():
                    raise FileExistsError(args.output)
                write_json(args.output, result)
        else:
            suite = load_suite(args.suite)
            jobs = [dict(task_id=entry["task"], seed=seed,
                         max_steps=args.max_steps if args.max_steps is not None else entry["max_steps"])
                    for entry in suite["tasks"] for seed in suite["seeds"]]
            for job in jobs:
                spec = get_task(job["task_id"])
                if not 0 < job["max_steps"] <= spec.max_steps:
                    raise ValueError(f"Invalid action limit for {spec.id}: {job['max_steps']}")
                if args.agent == "demo" and not spec.demo_supported:
                    raise ValueError("demo supports shared-interface tasks only")
            if args.dry_run:
                print(json.dumps(dict(suite=suite, jobs=jobs), indent=2))
                return
            agent_factory(args.agent)  # fail before creating a run for invalid imports
            args.output.mkdir(parents=True, exist_ok=False)
            label = dict(id=suite["id"], status=suite["status"], manifest_sha256=digest(suite),
                         max_steps_override=args.max_steps)
            write_json(args.output / "suite.json", dict(manifest=suite, jobs=jobs, agent=args.agent, protocol=label))
            errors = []
            for job in jobs:
                folder = args.output / (job["task_id"].replace("/", "--") + f"-seed-{job['seed']}")
                try:
                    run_task(output=folder, agent=args.agent, suite=label, **job)
                except Exception as exc:
                    errors.append(dict(task=job["task_id"], seed=job["seed"], error_type=type(exc).__name__))
                    print(f"Failed: {job['task_id']} seed {job['seed']} ({type(exc).__name__})", file=sys.stderr)
            result = report_runs([args.output])
            write_json(args.output / "report.json", result)
            if errors:
                write_json(args.output / "failures.json", errors)
                print(json.dumps(result, indent=2))
                parser.exit(1, f"{len(errors)} episode(s) failed; see {args.output / 'failures.json'}\n")
        if args.command == "report" and not args.json:
            print_report(result)
        else:
            print(json.dumps(result, indent=2))
    except (ValueError, OSError, ImportError, AttributeError) as exc:
        parser.exit(2, f"owb: {exc}\n")


if __name__ == "__main__":
    main()
