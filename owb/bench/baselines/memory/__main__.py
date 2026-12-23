"""Unified CLI for running any published memory baseline on any OWB environment.

    python -m owb.bench.baselines.memory --method rbank --world redpine --task a --seed 7 \\
        --account-home ~/.codex-profile --output runs/rbank-redpine-a

Supports all published methods (``none``, ``dc``, ``ace``, ``rbank``, ``amem``, ``mem0``,
``sash``, ``mirix``, ``prolong``, ``vista``) across Redpine Patrol (``redpine``),
Rivetcliff Freight (``rivetcliff``), Sparshoal Survey (``sparshoal``), RoboCasa Lemon Tart
(``middle``/``skills``/``low_level``), and RoboCasa Guest Dessert
(``middle``/``skills``/``low_level``) with one uniform core method per baseline. Legacy
backend world keys (``wildlands``, ``skylands``, ``teyvat``) remain accepted aliases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from owb.bench.tasks import SURVEY_TASKS, WORLD_KEYS, backend_key
from . import HARNESSES, METHODS, get
from .policy import native_policy
from .shim import CodexChat, MultiImageClient, RetryingClient, Shim

SCORED_MILESTONES = {("skylands", "a"): 5}

WORLD_TASKS = {
    "wildlands": ("a", "b"),
    "skylands": ("a", "b"),
    "teyvat": ("cleansing", "desert"),
    "lemon_tart": ("lemon_tart",),
    "guest_dessert": ("guest_dessert",),
}
WORLD_CHOICES = tuple(WORLD_KEYS) + tuple(WORLD_TASKS)


def _commit(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _kitchen_base_policy(world: str, interface: str) -> type:
    if world == "lemon_tart":
        if interface == "middle":
            from ..lemon_tart_interact import LemonTartMiddlePolicy
            return LemonTartMiddlePolicy
        if interface == "skills":
            from ..lemon_tart_skills import LemonTartSkillPolicy
            return LemonTartSkillPolicy
        from ..lemon_tart_model import LemonTartModelPolicy
        return LemonTartModelPolicy
    from .. import guest_dessert_model as gdm
    if interface == "middle":
        return gdm.GuestMiddlePolicy
    if interface == "skills":
        return gdm.GuestSkillPolicy
    return gdm.GuestModelPolicy


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=tuple(METHODS), required=True)
    p.add_argument("--world", choices=WORLD_CHOICES, default="redpine")
    p.add_argument("--task", default=None,
                   help="a | b (Redpine Patrol, Rivetcliff Freight); gale | meridian (Sparshoal Survey; "
                        "aliases cleansing | desert); lemon_tart | guest_dessert (RoboCasa; defaults to world name)")
    p.add_argument("--interface", choices=("middle", "skills", "low_level"), default="middle",
                   help="RoboCasa action interface (lemon_tart, guest_dessert only; default middle)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--account-home", type=Path, required=True, help="CODEX_HOME of a saved login")
    p.add_argument("--codex-executable", default="codex")
    p.add_argument("--model", default="gpt-6.1-sol")
    p.add_argument("--effort", default="high", help="the actor's reasoning effort")
    p.add_argument("--memory-effort", default=None,
                   help="reasoning effort of the method's own LLM calls (default: --effort)")
    p.add_argument("--max-calls", type=int, default=400, help="actor decisions")
    p.add_argument("--max-actions", type=int, default=6000)
    p.add_argument("--wall-seconds", type=float, default=36000)
    p.add_argument("--timeout", type=float, default=1800, help="seconds per model call")
    p.add_argument("--stop-after-milestones", type=int,
                   help="score only the next N milestones (default: SCORED_MILESTONES; 0 = whole course)")
    p.add_argument("--start-milestone", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task-steps", type=int,
                   help="override the method's per-task step limit (smoke tests only)")
    p.add_argument("--vista-source", type=Path,
                   help="vista: the VISTA checkout (default: OWB's .cache/vista)")
    p.add_argument("--vista-binary", type=Path,
                   help="vista: the native Codex binary (default: beside --codex-executable)")
    p.add_argument("--action-cap", type=int, default=20,
                   help="prolong: entries per PRO-LONG plan (default 20)")
    a = p.parse_args(argv)

    public_world = a.world
    a.world = backend_key(a.world)
    if a.world == "teyvat" and a.task in SURVEY_TASKS:
        a.task = SURVEY_TASKS[a.task]
    if a.task is None:
        a.task = WORLD_TASKS[a.world][0]
    if a.task not in WORLD_TASKS[a.world]:
        p.error(f"invalid --task {a.task!r} for --world {public_world!r}; expected {WORLD_TASKS[a.world]}")

    from owb.bench import campaign_runner as cr
    from owb.bench.baselines.codex_policy import CodexClient

    is_teyvat = a.world == "teyvat"
    is_kitchen = a.world in ("lemon_tart", "guest_dessert")
    if (is_teyvat or is_kitchen) and a.start_milestone:
        p.error("checkpoint starts are not available on Sparshoal Survey or RoboCasa runners yet")
    if is_teyvat and a.stop_after_milestones:
        p.error("--stop-after-milestones is not available on Sparshoal Survey")
    if a.stop_after_milestones is None and not a.start_milestone:
        a.stop_after_milestones = SCORED_MILESTONES.get((a.world, a.task))
    a.stop_after_milestones = a.stop_after_milestones or None

    course = None
    if a.world == "wildlands":
        course = cr.WILDLANDS
    elif a.world == "skylands":
        from owb.scripts.skylands_model import SKYLANDS as course

    episode = cr.episode_name(a.task, a.seed, a.start_milestone)
    if (a.output / episode).exists():
        p.error(f"{a.output / episode} already exists")
    ndir = a.output / f"baseline-{episode}"
    ndir.mkdir(parents=True)
    here = Path(__file__).parent
    owb_root = Path(cr.__file__).resolve().parents[2]
    config = dict(
        method=a.method, world=a.world, task=a.task, seed=a.seed, model=a.model,
        effort=a.effort, memory_effort=a.memory_effort or a.effort,
        interface=a.interface if is_kitchen else None,
        max_calls=a.max_calls, max_actions=a.max_actions, wall_seconds=a.wall_seconds,
        stop_after_milestones=a.stop_after_milestones, start_milestone=a.start_milestone,
        owb_commit=_commit(owb_root),
        sources={f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16]
                 for f in sorted(here.glob("*.py"))},
    )

    nv = vista_info = npl = env_ref = None
    is_prolong = a.method == "prolong"
    is_vista = a.method == "vista"

    chat = CodexChat(a.account_home, model=a.model, effort=a.memory_effort or a.effort,
                     executable=a.codex_executable, timeout=a.timeout,
                     retries=ndir / "retries.jsonl")

    def build_policy(base_policy: type, method) -> type:
        if is_vista:
            return nv.vista_policy(
                base_policy, ndir, world=a.world, task=a.task, seed=a.seed, model=a.model,
                effort=a.effort, auth_file=a.account_home / "auth.json",
                binary=a.vista_binary or nv.native_codex(a.codex_executable),
                timeout=a.timeout, vista_info=vista_info)
        if is_prolong:
            from ..prolong import CodexBackend
            return npl.prolong_policy(
                base_policy, ndir,
                backend_factory=lambda: CodexBackend(
                    a.account_home, model=a.model, effort=a.effort,
                    executable=a.codex_executable, timeout=a.timeout),
                env_ref=env_ref, retries=ndir / "retries.jsonl", action_cap=a.action_cap)
        return native_policy(base_policy, method, ndir)

    with Shim(chat, ndir / "llm") as shim:
        if is_vista:
            from . import vista as nv
            vista_info = nv.import_vista(owb_root, a.vista_source)
            method = SimpleNamespace(name="vista", source=nv.SOURCE, state=lambda: {}, max_steps=None)
        elif is_prolong:
            from . import prolong as npl
            env_ref = npl.EnvRef()
            method = SimpleNamespace(name="prolong", source=npl.SOURCE_PROLONG, state=lambda: {},
                                     max_steps=None)
        else:
            method = get(a.method, a.model)
            if a.task_steps is not None:
                method.max_steps = a.task_steps
        if hasattr(method, "bind"):
            method.bind(ndir, shim)
        config.update(source=method.source, max_steps=getattr(method, "max_steps", None))
        if is_vista:
            config.update(vista=vista_info)
        if is_prolong:
            config.update(action_cap=a.action_cap)
        (ndir / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        client = RetryingClient(MultiImageClient(CodexClient(
            a.account_home, executable=a.codex_executable, timeout=a.timeout)),
            ndir / "retries.jsonl")

        if is_teyvat:
            from .. import teyvat_model as ty
            policy = build_policy(ty.TeyvatPolicy, method)
            summary = ty.run(a.task, a.output / episode, client, policy_cls=policy, seed=a.seed,
                             model=a.model, effort=a.effort, max_calls=a.max_calls,
                             max_actions=a.max_actions, wall_seconds=a.wall_seconds,
                             make=env_ref.wrap(ty.make_env) if is_prolong else None)
        elif is_kitchen:
            base_policy = _kitchen_base_policy(a.world, a.interface)
            policy = build_policy(base_policy, method)
            if a.world == "lemon_tart":
                from owb.scripts import lemon_tart_model as kr
            else:
                from owb.scripts import guest_dessert_model as kr
            summary = kr.run(a.output / episode, client, seed=a.seed, model=a.model,
                             effort=a.effort, max_calls=a.max_calls, max_actions=a.max_actions,
                             wall_seconds=a.wall_seconds, transport="codex",
                             stop_after=a.stop_after_milestones, interface=a.interface,
                             policy_cls=policy, on_env=env_ref.attach if is_prolong else None)
        else:
            policy = build_policy(course.policy, method)
            run_course = replace(course, policy=policy,
                                 make_env=env_ref.wrap(course.make_env) if is_prolong else course.make_env)
            summary = cr.run(a.task, a.output / episode, client, seed=a.seed, model=a.model,
                             effort=a.effort, max_calls=a.max_calls, max_actions=a.max_actions,
                             wall_seconds=a.wall_seconds, transport="codex",
                             course=run_course, stop_after=a.stop_after_milestones,
                             start_milestone=a.start_milestone)

        vista_audit = prolong_audit = None
        if is_vista:
            vista_audit = policy.live[-1].finish() if policy.live else None
            (ndir / "vista.json").write_text(json.dumps(vista_audit, indent=1, default=str) + "\n")
        elif is_prolong:
            try:
                prolong_audit = policy.live[-1].finish() if policy.live else {}
            except Exception as e:  # noqa: BLE001
                prolong_audit = {"error": f"{type(e).__name__}: {e}"}
            (ndir / "prolong.json").write_text(json.dumps(prolong_audit, indent=1, default=str) + "\n")

        try:
            if hasattr(method, "finish"):
                method.finish()
            state = method.state()
        except Exception as e:  # noqa: BLE001
            state = {"error": f"{type(e).__name__}: {e}"}

        retries = ([json.loads(line)["what"] for line in (ndir / "retries.jsonl").read_text().splitlines()]
                   if (ndir / "retries.jsonl").exists() else [])
        out = dict(
            method=method.name, source=method.source, llm=shim.audit(),
            retries={w: retries.count(w) for w in ("actor", "memory")},
            milestones=summary.get("milestones_completed"),
            required=summary.get("required"), stop_reason=summary.get("stop_reason"),
            decisions=summary.get("model_decisions"),
        )
        upd = ndir / "updates.jsonl"
        if upd.exists():
            out["refused"] = sum(1 for line in upd.read_text().splitlines()
                                 if '"kind": "refused"' in line)
        if vista_audit is not None:
            out.update(vista_tokens=vista_audit.get("tokens"),
                       vista_rejected=vista_audit.get("rejected"),
                       vista_failure=vista_audit.get("failure"))
        if prolong_audit is not None:
            out.update(agent_calls=prolong_audit.get("agent_calls"),
                       empty_plans=prolong_audit.get("empty_plans"),
                       agent_tokens={k: prolong_audit.get(k) for k in ("input_tokens", "output_tokens")})
        (ndir / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
        (ndir / "state.json").write_text(json.dumps(state, indent=1, default=str) + "\n")
    print(json.dumps(out), flush=True)
    return out


if __name__ == "__main__":
    main()
