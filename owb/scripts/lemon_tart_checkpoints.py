"""Checkpoint starts for the lemon tart, from verified skill-oracle traces.

A checkpoint is the state after K milestones: the reference trace's native
actions replayed from reset up to the end of the skill in which the K-th
milestone latched (so the reference has set things down and let go). The bank
is the trace directory itself plus `checkpoints.json`, an index of those
prefixes (docs/checkpoint-starts.md):

    python -m owb.scripts.lemon_tart_checkpoints index assets/evaluation/lemon-tart-v1/skill-oracle-seed-7

Each entry: `milestones` (K), `milestone` (the K-th to latch), `skill` (row index
of that skill in the trace), `actions` (native control steps to replay),
`digest` (the state digest there, which restore checks), `simulated_seconds`,
`done` (the milestones done there) and `segment_actions` (control steps the
reference needed from here to the next milestone's checkpoint; a yardstick, not
an expected length). K = 0 is the reset itself.

Restoring replays the prefix: `restore(env, bank, K)` on a native LemonTart, or
`LemonTartConfig(checkpoint_bank=..., start_milestones=K)` behind
`owb.make_env`. The bank must come from the same seed and initial state.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from owb.tasks.lemon_tart_flow import MILESTONES

ACTIONS = "actions.jsonl.gz"
INDEX = "checkpoints.json"
CONTROL_SECONDS = 0.05


def digest(env):
    """sha256 of the simulator time, qpos and qvel (as in the reference traces)."""
    d = env.sim.data
    return hashlib.sha256(np.concatenate([[d.time], d.qpos, d.qvel]).astype(np.float64).tobytes()).hexdigest()


def rows(bank):
    with gzip.open(Path(bank) / ACTIONS, "rt") as f:
        for line in f:
            yield json.loads(line)


def build_index(bank):
    """checkpoints.json for a verified trace directory, from its recorded rows (no replay)."""
    bank = Path(bank)
    manifest = json.loads((bank / "manifest.json").read_text())
    verification = json.loads((bank / "verification.json").read_text())
    if not verification.get("verified"):
        raise RuntimeError(f"{bank} is not a verified trace")
    entries = [dict(milestones=0, milestone=None, skill=None, actions=0, digest=manifest["initial_digest"],
                    simulated_seconds=0.0, done=[])]
    seen = []
    for row in rows(bank):
        new = [m for m in MILESTONES if m in row["milestones"] and m not in seen]
        for name in new:
            seen.append(name)
            entries.append(dict(milestones=len(seen), milestone=name, skill=row["i"], actions=row["control_step"],
                                digest=row["digest"], simulated_seconds=round(row["control_step"] * CONTROL_SECONDS, 3),
                                done=sorted(row["milestones"])))
    for a, b in zip(entries, entries[1:]):
        a["segment_actions"] = b["actions"] - a["actions"]
    entries[-1]["segment_actions"] = None
    return dict(task="mobile_manipulation/lemon-tart-v1", seed=manifest["seed"], world_seed=manifest.get("world_seed"),
                trace_actions_sha256=verification["actions_sha256"], initial_digest=manifest["initial_digest"],
                code_commit=manifest["code_commit"], start="end of the skill in which the K-th milestone latched",
                checkpoints=entries)


def load_index(bank):
    return json.loads((Path(bank) / INDEX).read_text())


def restore(env, bank, k, step=None):
    """Replay the bank's prefix for checkpoint `k` into a freshly reset native env.

    `step(action)` steps the env (default `env.step`); returns the entry. Raises if
    the initial state or the state at the checkpoint differs from the bank's."""
    index = load_index(bank)
    entry = next((e for e in index["checkpoints"] if e["milestones"] == k), None)
    if entry is None:
        raise ValueError(f"the bank has no checkpoint after {k} milestones")
    if digest(env) != index["initial_digest"]:
        raise RuntimeError("Bank was collected from a different initial state")
    step = step or env.step
    done = 0
    for row in rows(bank):
        for action in row["native"]:
            if done == entry["actions"]:
                break
            step(np.asarray(action, np.float64))
            done += 1
        if done == entry["actions"]:
            break
    if digest(env) != entry["digest"]:
        raise RuntimeError(f"checkpoint {k}: replayed state differs from the bank")
    return entry


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    idx = sub.add_parser("index", help="write checkpoints.json into verified trace directories")
    idx.add_argument("banks", type=Path, nargs="+")
    check = sub.add_parser("check", help="restore checkpoints by replay and check their digests")
    check.add_argument("bank", type=Path)
    check.add_argument("--milestones", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    if args.command == "index":
        for bank in args.banks:
            index = build_index(bank)
            (bank / INDEX).write_text(json.dumps(index, indent=2) + "\n")
            print(bank, len(index["checkpoints"]) - 1, "checkpoints,",
                  "segments", [e["segment_actions"] for e in index["checkpoints"][:-1]])
    else:
        from owb.scripts.lemon_tart_skill_oracle import make_env, milestones
        seed = load_index(args.bank)["seed"]
        for k in args.milestones:
            env = make_env(seed)
            entry = restore(env, args.bank, k)
            done = sorted(n for n, v in milestones(env).items() if v)
            assert done == entry["done"], (done, entry["done"])
            print(f"checkpoint {k}: {entry['actions']} actions, digest ok, {len(done)} milestones", flush=True)
            env.close()


if __name__ == "__main__":
    main()
