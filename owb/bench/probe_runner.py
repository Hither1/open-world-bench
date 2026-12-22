"""Run a model, published memory baseline, or pluggable memory method on tier-2 probes (docs/memory-dimensions.md).

The default decision protocol is the memory-free Wildlands acting model (one image,
allowlisted sensors, and six steps of recent history per decision). During a guided
segment each decision receives one keyframe and its action is ignored, so repeats are
forced to 1; during the agent's turn repeats apply as in the task runner. Probe state
and scores are evaluator-only.

Examples::

    # No-memory baseline (default)
    python -B -m owb.bench.probe_runner --family spatial --knob route=5 --instances 0 1 2 \\
        --memory-method none --transport codex --account-home ~/.codex-eval --output runs/probes-none

    # Published memory baseline from owb.bench.baselines.memory (dc, ace, rbank, amem, mem0, sash, mirix)
    python -B -m owb.bench.probe_runner --family episodic --knob delay=8 --instances 0 1 2 \\
        --memory-method rbank --carry-memory \\
        --transport codex --account-home ~/.codex-eval --output runs/probes-rbank-carry

    # Pluggable external memory adapter (custom ProbeMemory)
    python -B -m owb.bench.probe_runner --family spatial --knob route=5 --instances 0 1 2 \\
        --memory-method examples.probe_memory:SpatialPlaceMemory --memory-config '{"max_entries": 64}' \\
        --transport codex --account-home ~/.codex-eval --output runs/probes-spatial-mem

    # Compare replay-verified probe runs across memory methods
    python -B -m owb.bench.probe_runner --report runs/probes-none runs/probes-rbank-carry
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from ..env.wildlands_probes import WildlandsProbeEnv
from ..env.wildlands_reference import COMMANDS, plain
from .baselines.memory.probe import (
    MethodProbePolicy,
    MethodSession,
    PROBE_BASELINE_METHODS,
    is_baseline_method,
)
from .baselines.wildlands_model import describe
from .probe_memory import (
    ExternalMemoryProbePolicy,
    NoMemoryProbePolicy,
    build_custom_policy,
    build_memory_adapter,
    call_hook,
    format_probe_report,
    load_config,
    summarize_probe_runs,
)
from .probes import FAMILIES, RECENT_WINDOW, knobs_for

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ('owb/bench/probes.py', 'owb/bench/probe_memory.py', 'owb/bench/probe_runner.py',
           'owb/env/wildlands_probes.py', 'owb/env/wildlands_reference.py', 'owb/env/wildlands.py',
           'owb/core/working_memory.py', 'owb/bench/baselines/model_policy.py',
           'owb/bench/baselines/wildlands_model.py',
           'owb/bench/baselines/wildlands_reference.py', 'owb/render/landscape.py',
           'owb/render/models.py', 'owb/render/raycast.py')

MISSION = ('A guide will lead you around the Wildlands. While the guide leads, your actions are ignored; '
           'watch and keep whatever you think may matter. Later it will be your turn to act: follow the '
           'instruction in the text observation, using what you observed.')

PROBE_NOTE = """
MEMORY PROBE: this episode starts with a guided tour. While the text begins "Guided tour", the guide
moves you and your action is ignored; return command none with repeat 1. Each such decision shows one
moment of the tour: an arrival, something read, something demonstrated, or a stretch of road. Older
moments are only available through your memory note and the six-step history. When the text says
"Your turn:", act on the instruction. Scores are not shown to you."""


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(plain(data), indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def make_env(family, instance, knobs, control):
    return WildlandsProbeEnv(family, instance, knobs=knobs, control=control, render_enabled=False)


def restore_action(a):
    import numpy as np
    out = dict(a)
    for key, dtype in (('move', np.float32), ('look', np.float32), ('vector', np.float32),
                       ('pointer', np.float32), ('buttons', np.int8), ('ingredients', np.int64)):
        if key in out:
            out[key] = np.asarray(out[key], dtype)
    return out


def validate_decision(env, action, repeat):
    import numpy as np
    if not isinstance(action, dict):
        raise ValueError('Policy returned a non-dict Wildlands action')
    checked = dict(action)
    if getattr(env.cfg, 'world_map', False) and getattr(env.cfg, 'action_space', None) == 'multi':
        checked.setdefault('pointer', np.zeros(2, np.float32))
        checked.setdefault('click', 0)
    if not env.action_space.contains(checked):
        raise ValueError('Policy returned an action outside the Wildlands action space')
    if type(repeat) is not int or not 1 <= repeat <= 30:
        raise ValueError(f'Invalid action repeat {repeat!r}; expected int in 1..30')
    cmd = COMMANDS[int(action['command'])]
    if repeat > 1 and cmd not in ('none', 'drag'):
        raise ValueError(f'Only none/drag may repeat; got {cmd!r} with repeat={repeat}')


def verify(directory):
    directory = Path(directory)
    config = json.loads((directory / 'config.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    if sha(directory / 'actions.jsonl') != summary['actions_sha256']:
        raise RuntimeError('Action log hash differs')
    env = make_env(config['family'], config['instance'], config['knobs'], config['control'])
    env.reset(seed=config['instance'])
    if env.state_digest() != config['initial_digest']:
        raise RuntimeError('Initial state differs: replay needs the recorded sources')
    count = 0
    for line in (directory / 'actions.jsonl').read_text().splitlines():
        row = json.loads(line)
        env.step(restore_action(row['action']))
        count += 1
        if row.get('digest') and env.state_digest() != row['digest']:
            raise RuntimeError(f'State differs at env step {count}')
    if env.state_digest() != summary['final_digest']:
        raise RuntimeError('Final state differs')
    result = dict(replay_verified=True, env_steps=count, final_digest=summary['final_digest'])
    save(directory / 'verification.json', result)
    env.close()
    return result


def _build_policy(env, client, *, model, effort, max_calls, history_steps,
                  memory_method, memory_config, policy, directory=None,
                  transport='codex', account_home=None, codex_executable='codex',
                  memory_effort=None, timeout=1800.0, task_steps=None, chat=None):
    if policy is not None and memory_method is not None:
        raise ValueError('Specify either memory_method or policy, not both')
    parsed_cfg = load_config(memory_config)
    if policy is not None:
        agent_policy, source = build_custom_policy(
            policy, action_space=env.action_space, config=parsed_cfg, client=client,
            model=model, effort=effort, max_calls=max_calls, history_steps=history_steps,
        )
        policy_label = policy if isinstance(policy, str) else getattr(agent_policy, 'policy_name', type(agent_policy).__qualname__)
        return agent_policy, None, policy_label, parsed_cfg, source, None
    method = 'none' if memory_method is None else memory_method
    if method == 'none':
        agent_policy = NoMemoryProbePolicy(
            client, model=model, effort=effort, history_steps=history_steps, max_calls=max_calls,
        )
        return agent_policy, 'none', 'wildlands_no_memory', parsed_cfg, None, None
    if isinstance(method, MethodProbePolicy):
        return method, method.method.name, 'wildlands_baseline_memory', parsed_cfg, method.session.provenance, None
    if isinstance(method, MethodSession):
        agent_policy = MethodProbePolicy(
            client, method, model=model, effort=effort, history_steps=history_steps, max_calls=max_calls,
        )
        return agent_policy, method.name, 'wildlands_baseline_memory', parsed_cfg, method.provenance, None
    if is_baseline_method(method):
        out_dir = Path(directory) / 'baseline' if directory is not None else Path('baseline')
        steps_override = task_steps if task_steps is not None else parsed_cfg.get('task_steps')
        session = MethodSession(
            method,
            model=model,
            out_dir=out_dir,
            chat=chat,
            task_steps=steps_override,
            transport=transport,
            client=client,
            account_home=account_home,
            codex_executable=codex_executable,
            memory_effort=memory_effort or effort,
            timeout=timeout,
        ).open()
        agent_policy = MethodProbePolicy(
            client, session, model=model, effort=effort, history_steps=history_steps, max_calls=max_calls,
        )
        return agent_policy, session.name, 'wildlands_baseline_memory', parsed_cfg, session.provenance, session
    adapter, source = build_memory_adapter(
        method, config=parsed_cfg, client=client, model=model, effort=effort,
    )
    agent_policy = ExternalMemoryProbePolicy(
        client, adapter, model=model, effort=effort, history_steps=history_steps, max_calls=max_calls,
    )
    method_label = method if isinstance(method, str) else getattr(adapter, 'name', type(adapter).__qualname__)
    return agent_policy, method_label, 'wildlands_external_memory', parsed_cfg, source, None


def run(family, instance, directory, client, *, knobs=None, control=False, model='gpt-6.1-sol', effort='medium',
        transport='codex', max_calls=300, history_steps=RECENT_WINDOW, wall_seconds=3600,
        memory_method=None, memory_config=None, policy=None, carry_memory=False, episode_index=0,
        account_home=None, codex_executable='codex', memory_effort=None, timeout=1800.0,
        task_steps=None, chat=None):
    from PIL import Image
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name in ('observations', 'requests', 'responses'):
        (directory / name).mkdir()
    knobs = knobs_for(family, knobs)
    env = make_env(family, instance, knobs, control)
    obs, _ = env.reset(seed=instance)
    owned_session = None
    try:
        agent_policy, method_label, policy_label, parsed_cfg, memory_source, owned_session = _build_policy(
            env, client, model=model, effort=effort, max_calls=max_calls,
            history_steps=history_steps, memory_method=memory_method,
            memory_config=memory_config, policy=policy, directory=directory,
            transport=transport, account_home=account_home, codex_executable=codex_executable,
            memory_effort=memory_effort, timeout=timeout, task_steps=task_steps, chat=chat,
        )
    except Exception:
        env.close()
        raise
    episode_meta = dict(
        family=family,
        dimension=FAMILIES[family].dimension,
        knobs=knobs,
        control=bool(control),
        instance=int(instance),
        world_seed=env.world_seed,
        mission=MISSION,
        carry_memory=bool(carry_memory),
        episode_index=int(episode_index),
    )
    if callable(getattr(agent_policy, 'on_episode_start', None)):
        call_hook(agent_policy.on_episode_start, episode_meta, carry_memory=bool(carry_memory and episode_index > 0))
    config = dict(
        tier=2, world='wildlands', family=family, dimension=FAMILIES[family].dimension, knobs=knobs,
        control=control, instance=instance, episode_index=int(episode_index),
        world_seed=env.world_seed, model=model, transport=transport,
        reasoning_effort=effort, max_model_decisions=max_calls,
        memory_method=method_label, memory_config=parsed_cfg or None, memory_source=memory_source,
        policy=policy_label, history_steps=int(history_steps),
        max_action_repeat=30, guided_repeat=1, keyframe_steps=env.keyframe_steps,
        information_condition='observation_only', carry_memory=bool(carry_memory),
        carried_from_previous=bool(carry_memory and episode_index > 0),
        mission=MISSION, initial_digest=env.state_digest(),
        sources={p: sha(ROOT / p) for p in
                 SOURCES + (('owb/bench/baselines/gemini_policy.py',) if transport == 'gemini' else ())},
        started_utc=datetime.now(timezone.utc).isoformat(),
        scope='Single probe episode; evaluator-only probe state; not a pooled benchmark score.',
    )
    save(directory / 'config.json', config)
    guide_text = getattr(agent_policy, 'guide', '') or ''
    (directory / 'control-guide.txt').write_text(guide_text)
    started, reason, failure = time.monotonic(), 'running', None
    has_outcome_hook = callable(getattr(agent_policy, 'observe_outcome', None))
    trace_stream = (directory / 'memory_trace.jsonl').open('w') if has_outcome_hook else None
    current_rgb = None
    episode_decisions = 0
    start_input_tokens = int(getattr(agent_policy, 'input_tokens', 0))
    start_output_tokens = int(getattr(agent_policy, 'output_tokens', 0))
    try:
        with (directory / 'actions.jsonl').open('w') as stream:
            while not env._ended:
                if episode_decisions >= max_calls:
                    reason = 'model_decision_limit'
                    break
                if time.monotonic() - started >= wall_seconds:
                    reason = 'wall_time_limit'
                    break
                rgb = current_rgb if current_rgb is not None else env.render().copy()
                current_rgb = None
                obs_with_rgb = dict(obs, rgb=rgb)
                call = episode_decisions + 1
                Image.fromarray(rgb).save(directory / 'observations' / f'{call:04}.png')
                phase = env.phase
                try:
                    action, repeat = call_hook(agent_policy.decide, obs_with_rgb, MISSION, phase=phase)
                    validate_decision(env, action, repeat)
                finally:
                    if getattr(agent_policy, 'last_request', None) is not None:
                        save(directory / 'requests' / f'{call:04}.json', agent_policy.last_request)
                    if getattr(agent_policy, 'last_response', None) is not None:
                        save(directory / 'responses' / f'{call:04}.json', agent_policy.last_response)
                episode_decisions += 1
                actual_steps = 0
                for _ in range(1 if phase == 'guided' else repeat):
                    obs, reward, terminated, truncated, info = env.step(action)
                    actual_steps += 1
                    row = dict(decision=call, phase=phase, env_step=env.calls, primitive_steps=env.steps,
                               action=plain(action), events=plain(info['events']), reward=reward,
                               digest=env.state_digest())
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    if terminated or truncated or env.phase != phase:
                        break
                if has_outcome_hook:
                    next_rgb = env.render().copy()
                    if not env._ended:
                        current_rgb = next_rgb
                    entry = agent_policy.observe_outcome(
                        obs_with_rgb, action, actual_steps, phase, dict(obs, rgb=next_rgb), MISSION,
                    )
                    if entry is not None and trace_stream is not None:
                        trace_stream.write(json.dumps(plain(entry), allow_nan=False) + '\n')
                        trace_stream.flush()
                print(f'{family} #{instance} decision {call}: phase {env.phase}', flush=True)
            if env._ended:
                reason = 'probe_complete' if env.result['done'] else 'environment_time_limit'
    except Exception as error:   # transport and decoding failures end the episode, recorded
        reason = 'inference_or_interface_error'
        failure = dict(type=type(error).__name__, reason=str(error)[:500])
    finally:
        if trace_stream is not None:
            trace_stream.close()
        if callable(getattr(agent_policy, 'on_episode_end', None)):
            outcome = dict(
                stop_reason=reason,
                model_decisions=episode_decisions,
                primitive_steps=env.steps,
                simulated_seconds=env.elapsed,
                final_observation=describe(obs),
                carry_memory=bool(carry_memory),
            )
            try:
                call_hook(agent_policy.on_episode_end, outcome)
            except Exception as hook_error:
                if failure is None:
                    reason = 'inference_or_interface_error'
                    failure = dict(type=type(hook_error).__name__, reason=str(hook_error)[:500])
        probe = env.probe_summary()
        mem_stats = (agent_policy.memory_stats()
                     if callable(getattr(agent_policy, 'memory_stats', None)) else {})
        final_mem = (agent_policy.memory_snapshot()
                     if callable(getattr(agent_policy, 'memory_snapshot', None))
                     else getattr(agent_policy, 'memory', ''))
        summary = dict(
            family=family, instance=instance, episode_index=int(episode_index),
            memory_method=method_label, policy=policy_label,
            stop_reason=reason, failure=failure, probe=probe, score=probe.get('score'),
            model_decisions=episode_decisions,
            input_tokens=int(getattr(agent_policy, 'input_tokens', 0)) - start_input_tokens,
            output_tokens=int(getattr(agent_policy, 'output_tokens', 0)) - start_output_tokens,
            memory_stats=mem_stats,
            primitive_steps=env.steps, simulated_seconds=env.elapsed,
            final_digest=env.state_digest(), actions_sha256=sha(directory / 'actions.jsonl'),
            final_memory=final_mem, elapsed_wall_seconds=time.monotonic() - started,
        )
        save(directory / 'summary.json', summary)
        if owned_session is not None:
            owned_session.close()
        env.close()
    verify(directory)
    return summary


def client_for(args):
    if args.transport == 'none':
        return None
    if args.transport == 'codex':
        from .baselines.codex_policy import CodexClient
        client = CodexClient(args.account_home, executable=args.codex_executable, timeout=args.timeout)
        if args.memory_method == 'sash':
            from .baselines.memory.shim import MultiImageClient
            return MultiImageClient(client)
        return client
    if args.transport == 'claude':
        from .baselines.claude_policy import ClaudeClient
        return ClaudeClient(args.account_home, executable=args.claude_executable, timeout=args.timeout)
    if args.transport == 'gemini':
        from .campaign_runner import gemini_client
        return gemini_client(args)
    from openai import OpenAI
    return OpenAI(timeout=args.timeout, max_retries=0)


def parse_knobs(items, family):
    out = {}
    for item in items or ():
        key, _, value = item.partition('=')
        levels = FAMILIES[family].levels.get(key, ())
        out[key] = next((v for v in levels if str(v) == value), value)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--report', nargs='+', type=Path,
                   help='Summarize and compare replay-verified Tier-2 probe runs under these directories')
    p.add_argument('--json', action='store_true', help='Print --report output as JSON instead of a Markdown table')
    p.add_argument('--family', choices=sorted(FAMILIES))
    p.add_argument('--knob', nargs='*', default=[], help='knob=level overrides, e.g. delay=24 query=order')
    p.add_argument('--instances', type=int, nargs='+', default=[0])
    p.add_argument('--control', action='store_true', help='Matched control: the needed information is posted at the test site')
    p.add_argument('--output', type=Path)
    p.add_argument('--transport', choices=('codex', 'openai', 'claude', 'gemini', 'none'), default='codex')
    p.add_argument('--account-home', type=Path)
    p.add_argument('--codex-executable', default='codex')
    p.add_argument('--claude-executable', default='claude')
    p.add_argument('--gemini-executable', default='gemini')
    p.add_argument('--gemini-account-email', help='Google account the Gemini CLI must be signed in as (--transport gemini)')
    p.add_argument('--model', default='gpt-6.1-sol')
    p.add_argument('--effort', choices=('low', 'medium', 'high', 'xhigh', 'max'), default='medium')
    p.add_argument('--max-calls', type=int, default=300)
    p.add_argument('--history-steps', type=int, default=RECENT_WINDOW,
                   help='Recent observations kept verbatim in the prompt (default 6, matching RECENT_WINDOW)')
    p.add_argument('--memory-method', default=None,
                   help="Memory method: 'none' (default, no persistent memory), "
                        f"a published baseline ({', '.join(PROBE_BASELINE_METHODS)}), "
                        "or 'module:Factory' returning a ProbeMemory adapter")
    p.add_argument('--memory-config',
                   help='Optional JSON object or path to JSON file passed to an external --memory-method or --policy')
    p.add_argument('--memory-effort', choices=('low', 'medium', 'high', 'xhigh', 'max'), default=None,
                   help='Reasoning effort for a published memory baseline\'s own LLM calls (default: --effort)')
    p.add_argument('--task-steps', type=int, default=None,
                   help='Override per-task step limit for published memory baselines (dc, rbank, mirix)')
    p.add_argument('--policy',
                   help="Optional 'module:Factory' replacing the full decision policy (mutually exclusive with --memory-method)")
    p.add_argument('--timeout', type=float, default=90)
    p.add_argument('--carry-memory', action='store_true',
                   help='Persistent-memory protocol: carry memory state across --instances')
    args = p.parse_args()
    if args.report:
        report = summarize_probe_runs(args.report)
        print(json.dumps(report, indent=2) if args.json else format_probe_report(report))
        return
    if not args.family or args.output is None:
        p.error('--family and --output are required unless --report is used')
    if args.policy and args.memory_method is not None:
        p.error('--policy cannot be combined with --memory-method')
    if args.transport == 'none' and not args.policy:
        p.error('--transport none requires a self-contained --policy')
    if args.transport in ('codex', 'claude', 'gemini') and args.account_home is None:
        p.error(f'--account-home is required for --transport {args.transport}')
    if args.transport == 'gemini':
        from .campaign_runner import check_gemini_args
        check_gemini_args(p, args)
    knobs = knobs_for(args.family, parse_knobs(args.knob, args.family))
    tag = '-'.join(f'{k}{v}' for k, v in sorted(knobs.items()))
    try:
        client = client_for(args)
    except (ValueError, RuntimeError) as error:
        if args.transport != 'gemini':
            raise
        p.error(f'Gemini preflight failed: {error}')

    # Instantiate once when carrying memory across instances for baselines, external memory, or custom policies.
    memory_method_arg = args.memory_method
    policy_arg = args.policy
    carried_session = None
    parsed_cfg = load_config(args.memory_config)
    if args.carry_memory and policy_arg is None and memory_method_arg not in (None, 'none'):
        if is_baseline_method(memory_method_arg):
            steps_override = args.task_steps if args.task_steps is not None else parsed_cfg.get('task_steps')
            carried_session = MethodSession(
                memory_method_arg,
                model=args.model,
                out_dir=args.output / f'baseline-{memory_method_arg}-{args.family}-{tag}',
                task_steps=steps_override,
                transport=args.transport,
                client=client,
                account_home=args.account_home,
                codex_executable=args.codex_executable,
                memory_effort=args.memory_effort or args.effort,
                timeout=args.timeout,
            ).open()
            memory_method_arg = MethodProbePolicy(
                client,
                carried_session,
                model=args.model,
                effort=args.effort,
                history_steps=args.history_steps,
                max_calls=args.max_calls,
            )
        else:
            memory_method_arg, _ = build_memory_adapter(
                memory_method_arg, config=args.memory_config, client=client, model=args.model, effort=args.effort,
            )
    elif args.carry_memory and policy_arg is not None:
        sample_env = make_env(args.family, args.instances[0], knobs, args.control)
        try:
            policy_arg, _ = build_custom_policy(
                policy_arg, action_space=sample_env.action_space, config=args.memory_config, client=client,
                model=args.model, effort=args.effort, max_calls=args.max_calls,
                history_steps=args.history_steps,
            )
        finally:
            sample_env.close()

    results = []
    try:
        for idx, instance in enumerate(args.instances):
            name = f"{args.family}-{tag}{'-control' if args.control else ''}-i{instance}"
            summary = run(
                args.family, instance, args.output / name, client,
                knobs=knobs, control=args.control, model=args.model, effort=args.effort,
                transport=args.transport, max_calls=args.max_calls,
                history_steps=args.history_steps,
                memory_method=memory_method_arg, memory_config=args.memory_config, policy=policy_arg,
                carry_memory=args.carry_memory, episode_index=idx,
                account_home=args.account_home, codex_executable=args.codex_executable,
                memory_effort=args.memory_effort, timeout=args.timeout, task_steps=args.task_steps,
            )
            results.append(dict(
                episode=name, episode_index=idx, memory_method=summary['memory_method'], control=args.control,
                score=summary['score'], validity=summary['probe'].get('validity'),
                stop_reason=summary['stop_reason'], delay=summary['probe']['delay'],
                decisions=summary['model_decisions'], memory_stats=summary['memory_stats'],
            ))
            print(json.dumps(results[-1]), flush=True)
    finally:
        if carried_session is not None:
            carried_session.close()
    save(args.output / f'results-{args.family}-{tag}.json', results)


if __name__ == '__main__':
    main()
