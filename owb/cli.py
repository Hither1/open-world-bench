"""Public command line interface: python -m owb or owb."""
import argparse
import json
from pathlib import Path
import sys

from .bench.evaluation import (agent_factory, digest, load_suite, report_runs, run_task,
                               verify_task, write_json)
from .bench.tasks import get_task, task_specs


def print_report(result):
    print("| Task | Agent | Suite | Action budget | Episodes | Success | Mean progress |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for group in result["groups"]:
        success = "n/a" if group["success_rate"] is None else f"{100 * group['success_rate']:.1f}%"
        progress = "n/a" if group["mean_task_progress"] is None else f"{100 * group['mean_task_progress']:.1f}%"
        suite = group["suite"] or {}
        label = suite.get("id", "individual")
        if suite.get("max_steps_override") is not None:
            label += " (override)"
        print(f"| {group['task']['id']} | {group['agent']} | {label} | {group['max_steps']} | "
              f"{group['episodes']} | {success} | {progress} |")
    if result["excluded"]:
        print("\nExcluded recordings:")
        for item in result["excluded"]:
            print(f"- {item['directory']}: {item['reason']}")
    print("\nEach row preserves its protocol and runtime provenance; --json shows full details.")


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
                    print(f"{task.id:30} {task.scope:20} {task.description}")
                print("\nMinecraft and RoboCasa use external setup; see docs/release.md.")
            return
        if args.command == "run":
            result = run_task(args.task, args.output, agent=args.agent, seed=args.seed, max_steps=args.max_steps)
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
