"""Run a model on tier-2 memory probes (docs/memory-dimensions.md).

The decision protocol is the shared Wildlands one (``WildlandsModelPolicy``: one
image, sensors, a bounded memory note and six steps of recent history per
decision). During a guided segment each decision receives one keyframe and its
action is ignored, so repeats are forced to 1; during the agent's turn repeats
apply as in the task runner. Probe state and scores are evaluator-only.

    python -B -m owb.bench.probe_runner --family episodic --knob delay=24 --instances 0 1 2 \\
        --transport claude --account-home ~/.claude-eval --model claude-fable-5-2 --output DIR

``--carry-memory`` starts each episode with the previous episode's final memory note
(the persistent-memory protocol for the semantic family, whose rule is fixed per world).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from ..env.wildlands_probes import WildlandsProbeEnv
from ..env.wildlands_reference import plain
from .baselines.wildlands_model import WildlandsModelPolicy
from .probes import FAMILIES, knobs_for

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ('owb/bench/probes.py', 'owb/bench/probe_runner.py', 'owb/env/wildlands_probes.py',
           'owb/env/wildlands_reference.py', 'owb/env/wildlands.py', 'owb/core/working_memory.py',
           'owb/bench/baselines/wildlands_model.py', 'owb/bench/baselines/wildlands_reference.py',
           'owb/render/landscape.py', 'owb/render/models.py', 'owb/render/raycast.py')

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


def run(family, instance, directory, client, *, knobs=None, control=False, model='gpt-6.1-sol', effort='medium',
        transport='codex', max_calls=300, memory_chars=6000, wall_seconds=3600, memory=''):
    from PIL import Image
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    for name in ('observations', 'requests', 'responses'):
        (directory / name).mkdir()
    knobs = knobs_for(family, knobs)
    env = make_env(family, instance, knobs, control)
    obs, _ = env.reset(seed=instance)
    policy = WildlandsModelPolicy(client, model=model, effort=effort, memory_chars=memory_chars, max_calls=max_calls)
    policy.guide = policy.guide + PROBE_NOTE
    policy.memory = memory
    config = dict(tier=2, world='wildlands', family=family, dimension=FAMILIES[family].dimension, knobs=knobs,
                  control=control, instance=instance, world_seed=env.world_seed, model=model, transport=transport,
                  reasoning_effort=effort, max_model_decisions=max_calls, memory_chars=memory_chars, history_steps=6,
                  max_action_repeat=30, guided_repeat=1, keyframe_steps=env.keyframe_steps,
                  information_condition='observation_only', carried_memory_chars=len(memory),
                  mission=MISSION, initial_digest=env.state_digest(),
                  sources={p: sha(ROOT / p) for p in SOURCES},
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  scope='Single probe episode; evaluator-only probe state; not a pooled benchmark score.')
    save(directory / 'config.json', config)
    (directory / 'control-guide.txt').write_text(policy.guide)
    started, reason, failure = time.monotonic(), 'running', None
    try:
        with (directory / 'actions.jsonl').open('w') as stream:
            while not env._ended:
                if policy.calls >= max_calls:
                    reason = 'model_decision_limit'
                    break
                if time.monotonic() - started >= wall_seconds:
                    reason = 'wall_time_limit'
                    break
                obs = dict(obs, rgb=env.render().copy())
                call = policy.calls + 1
                Image.fromarray(obs['rgb']).save(directory / 'observations' / f'{call:04}.png')
                try:
                    action, repeat = policy.decide(obs, MISSION)
                finally:
                    if policy.last_request is not None:
                        save(directory / 'requests' / f'{call:04}.json', policy.last_request)
                    if policy.last_response is not None:
                        save(directory / 'responses' / f'{call:04}.json', policy.last_response)
                phase = env.phase
                for _ in range(1 if phase == 'guided' else repeat):
                    obs, reward, terminated, truncated, info = env.step(action)
                    row = dict(decision=call, phase=phase, env_step=env.calls, primitive_steps=env.steps,
                               action=plain(action), events=plain(info['events']), reward=reward,
                               digest=env.state_digest())
                    stream.write(json.dumps(row, allow_nan=False) + '\n')
                    stream.flush()
                    if terminated or truncated or env.phase != phase:
                        break
                print(f'{family} #{instance} decision {call}: phase {env.phase}', flush=True)
            if env._ended:
                reason = 'probe_complete' if env.result['done'] else 'environment_time_limit'
    except Exception as error:   # transport and decoding failures end the episode, recorded
        reason = 'inference_or_interface_error'
        failure = dict(type=type(error).__name__, reason=str(error)[:500])
    finally:
        probe = env.probe_summary()
        summary = dict(family=family, instance=instance, stop_reason=reason, failure=failure, probe=probe,
                       score=probe.get('score'), model_decisions=policy.calls, input_tokens=policy.input_tokens,
                       output_tokens=policy.output_tokens, primitive_steps=env.steps, simulated_seconds=env.elapsed,
                       final_digest=env.state_digest(), actions_sha256=sha(directory / 'actions.jsonl'),
                       final_memory=policy.memory, elapsed_wall_seconds=time.monotonic() - started)
        save(directory / 'summary.json', summary)
        env.close()
    verify(directory)
    return summary


def client_for(args):
    if args.transport == 'codex':
        from .baselines.codex_policy import CodexClient
        return CodexClient(args.account_home, executable=args.codex_executable, timeout=args.timeout)
    if args.transport == 'claude':
        from .baselines.claude_policy import ClaudeClient
        return ClaudeClient(args.account_home, executable=args.claude_executable, timeout=args.timeout)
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
    p.add_argument('--family', choices=sorted(FAMILIES), required=True)
    p.add_argument('--knob', nargs='*', default=[], help='knob=level overrides, e.g. delay=24 query=order')
    p.add_argument('--instances', type=int, nargs='+', default=[0])
    p.add_argument('--control', action='store_true', help='Matched control: the needed information is posted at the test site')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--transport', choices=('codex', 'openai', 'claude'), default='codex')
    p.add_argument('--account-home', type=Path)
    p.add_argument('--codex-executable', default='codex')
    p.add_argument('--claude-executable', default='claude')
    p.add_argument('--model', default='gpt-6.1-sol')
    p.add_argument('--effort', choices=('low', 'medium', 'high', 'xhigh', 'max'), default='medium')
    p.add_argument('--max-calls', type=int, default=300)
    p.add_argument('--memory-chars', type=int, default=6000)
    p.add_argument('--timeout', type=float, default=90)
    p.add_argument('--carry-memory', action='store_true',
                   help="Persistent-memory protocol: each episode starts with the previous episode's final memory")
    args = p.parse_args()
    if args.transport in ('codex', 'claude') and args.account_home is None:
        p.error(f'--account-home is required for --transport {args.transport}')
    knobs = knobs_for(args.family, parse_knobs(args.knob, args.family))
    tag = '-'.join(f'{k}{v}' for k, v in sorted(knobs.items()))
    client, memory, results = client_for(args), '', []
    for instance in args.instances:
        name = f"{args.family}-{tag}{'-control' if args.control else ''}-i{instance}"
        summary = run(args.family, instance, args.output / name, client, knobs=knobs, control=args.control,
                      model=args.model, effort=args.effort, transport=args.transport, max_calls=args.max_calls,
                      memory_chars=args.memory_chars, memory=memory if args.carry_memory else '')
        memory = summary['final_memory']
        results.append(dict(episode=name, score=summary['score'], stop_reason=summary['stop_reason'],
                            delay=summary['probe']['delay'], decisions=summary['model_decisions']))
        print(json.dumps(results[-1]), flush=True)
    save(args.output / f'results-{args.family}-{tag}.json', results)


if __name__ == '__main__':
    main()
