"""Checkpoint starts for the guest dessert, from a verified skill-oracle trace
(docs/checkpoint-starts.md; the lemon tart's owb/scripts/lemon_tart_checkpoints.py).

A checkpoint is the state after K milestones: the reference trace's native actions replayed
from reset up to the end of the skill in which the K-th milestone latched. The bank is the
trace directory itself plus `checkpoints.json`, an index of those prefixes:

    python -m owb.scripts.guest_dessert_checkpoints index assets/evaluation/guest-dessert-v1/skill-oracle-seed-1
    python -m owb.scripts.guest_dessert_checkpoints build assets/evaluation/guest-dessert-v1/skill-oracle-seed-1
    python -m owb.scripts.guest_dessert_checkpoints check DIR --milestones 3 12

`index` reads the recorded rows (no replay). Each entry: `milestones` (K), `milestone` (the
K-th to latch), `skill` (row index of that skill), `actions` (native control steps to replay),
`digest` (the state digest there), `simulated_seconds`, `done` (the milestones done there) and
`segment_actions` (control steps the reference needed from here to the next checkpoint; a
yardstick, not an expected length; 0 where two milestones latch in one skill). K = 0 is the reset.

The guest dessert's oracle needs about 150,000 control steps at some 55 ms each, so replaying
a late prefix takes over two hours. `build` replays the trace once and saves the full state at
every checkpoint (`states/kNN.pkl`, `owb.scripts.guest_dessert_checkpoint` snapshots, a few
hundred KB each), checking every row's digest on the way. `restore` then loads that state into
the freshly reset environment instead of replaying: the restore is bit-identical (same state
digest after every following step as the replay continued; `tests/test_guest_dessert_checkpoints.py`).
Without `states/` it replays. Either way it checks the initial digest and the digest at the
checkpoint. The bank must come from the same seed and initial state.

Behind `owb.make_env`: `GuestDessertConfig(checkpoint_bank=DIR, start_milestones=K)`; reset
restores and reports `info["native"]["checkpoint"]`. A checkpoint-start episode is labelled
apart from full ones (the bank and K are in the recorded native config).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import pickle
import types
from pathlib import Path

import numpy as np

ACTIONS = "actions.jsonl.gz"
INDEX = "checkpoints.json"
STATES = "states"
CONTROL_SECONDS = 0.05
TASK = "mobile_manipulation/guest-dessert-v1"


def digest(env):
    """sha256 of the simulator time, qpos and qvel (as in the reference traces)."""
    d = env.sim.data
    return hashlib.sha256(np.concatenate([[d.time], d.qpos, d.qvel]).astype(np.float64).tobytes()).hexdigest()


def milestone_names():
    from owb.tasks.guest_dessert_flow import MILESTONES

    return [m if isinstance(m, str) else m[0] for m in MILESTONES]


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
    order = milestone_names()
    entries = [dict(milestones=0, milestone=None, skill=None, actions=0, digest=manifest["initial_digest"],
                    simulated_seconds=0.0, done=[])]
    seen = []
    for row in rows(bank):
        new = [m for m in order if m in row["milestones"] and m not in seen]
        for name in new:
            seen.append(name)
            entries.append(dict(milestones=len(seen), milestone=name, skill=row["i"], actions=row["control_step"],
                                digest=row["digest"], simulated_seconds=round(row["control_step"] * CONTROL_SECONDS, 3),
                                done=sorted(row["milestones"])))
    for a, b in zip(entries, entries[1:]):
        a["segment_actions"] = b["actions"] - a["actions"]
    entries[-1]["segment_actions"] = None
    return dict(task=TASK, seed=manifest["seed"], trace_actions_sha256=verification["actions_sha256"],
                initial_digest=manifest["initial_digest"], code_commit=manifest["code_commit"],
                environment_horizon=manifest.get("environment_horizon"),
                # the offscreen renderer changes the reset state (seed 1: different digests), so the
                # bank is replayed and restored with the trace's own setting
                has_offscreen_renderer=bool(manifest.get("environment", {}).get("has_offscreen_renderer", True)),
                start="end of the skill in which the K-th milestone latched", checkpoints=entries)


def load_index(bank):
    return json.loads((Path(bank) / INDEX).read_text())


class EnvOnly:
    """What owb.scripts.guest_dessert_checkpoint needs of a skills object, for an environment
    driven by native actions alone: the lemon tart's Driver (its snapshot keeps the simulator
    state, the tracker, the controllers' goals, the oven clock, the gripper's action) and no
    chef state. Building it touches nothing in the simulator."""

    def __init__(self, env):
        from owb.scripts.lemon_tart_reference import Driver

        self.driver = Driver(env, verbose=False)
        self.chef = types.SimpleNamespace()
        self.env = None


def state_path(bank, k):
    return Path(bank) / STATES / f"k{int(k):02d}.pkl"


def build_states(bank, ks=None, env=None):
    """Replay the trace once, checking every row's digest, and save the state at each checkpoint
    (all of them, or those in `ks`) under STATES. Returns the paths written."""
    from owb.scripts import guest_dessert_checkpoint as ck

    bank = Path(bank)
    index = load_index(bank)
    wanted = [e for e in index["checkpoints"] if ks is None or e["milestones"] in ks]
    own = env is None
    if own:
        env = make_env(index["seed"], index.get("environment_horizon"), index.get("has_offscreen_renderer", True))
    try:
        if digest(env) != index["initial_digest"]:
            raise RuntimeError("Bank was collected from a different initial state")
        holder = EnvOnly(env)
        (bank / STATES).mkdir(exist_ok=True)
        written, done = [], 0
        pending = sorted(wanted, key=lambda e: e["actions"])

        def save_due():
            while pending and pending[0]["actions"] == done:
                entry = pending.pop(0)
                if digest(env) != entry["digest"]:
                    raise RuntimeError(f"checkpoint {entry['milestones']}: replayed state differs from the bank")
                path = state_path(bank, entry["milestones"])
                ck.save(path, env, holder, extra=dict(checkpoint=entry, bank_actions_sha256=index["trace_actions_sha256"]))
                written.append(path)
                print(f"checkpoint {entry['milestones']} ({entry['milestone']}): {done} actions -> {path}", flush=True)

        save_due()
        for row in rows(bank):
            if not pending:
                break
            for action in row["native"]:
                env.step(np.asarray(action, np.float64))
                done += 1
            if digest(env) != row["digest"]:
                raise RuntimeError(f"replay diverged by the end of skill {row['i']} (step {done})")
            save_due()
        if pending:
            raise RuntimeError(f"the trace ended before checkpoints {[e['milestones'] for e in pending]}")
        return written
    finally:
        if own:
            env.close()


def restore(env, bank, k, step=None, replay=False):
    """Bring a freshly reset native GuestDessert to checkpoint `k` of the bank: load its saved
    state (STATES, written by `build`) or, without one or with `replay=True`, replay the prefix
    with `step(action)` (default `env.step`). Returns the entry, with `restored_by` "state" or
    "replay". Raises if the initial state or the state at the checkpoint differs from the bank's."""
    index = load_index(bank)
    entry = next((e for e in index["checkpoints"] if e["milestones"] == k), None)
    if entry is None:
        raise ValueError(f"the bank has no checkpoint after {k} milestones")
    if digest(env) != index["initial_digest"]:
        raise RuntimeError("Bank was collected from a different initial state")
    path = state_path(bank, k)
    entry = dict(entry)
    if path.exists() and not replay:
        from owb.scripts import guest_dessert_checkpoint as ck

        with open(path, "rb") as f:
            snap = pickle.load(f)
        if snap.get("extra", {}).get("bank_actions_sha256") != index["trace_actions_sha256"]:
            raise RuntimeError(f"{path} was not built from this bank's trace")
        ck.restore(snap, env, EnvOnly(env))
        entry["restored_by"] = "state"
    else:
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
        entry["restored_by"] = "replay"
    if digest(env) != entry["digest"]:
        raise RuntimeError(f"checkpoint {k}: restored state differs from the bank")
    return entry


def make_env(seed, horizon=None, offscreen=True):
    """GuestDessert as the skill oracle builds it for a trace (guest_dessert_skill_oracle.make_env)."""
    from owb.scripts.guest_dessert_skill_oracle import HORIZON, make_env as oracle_env

    return oracle_env(seed, offscreen=offscreen, horizon=horizon or HORIZON)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    idx = sub.add_parser("index", help="write checkpoints.json into verified trace directories")
    idx.add_argument("banks", type=Path, nargs="+")
    build = sub.add_parser("build", help="replay a bank's trace once and save the state at its checkpoints")
    build.add_argument("bank", type=Path)
    build.add_argument("--milestones", type=int, nargs="+", help="only these checkpoints (default all)")
    check = sub.add_parser("check", help="restore checkpoints and check their digests and milestones")
    check.add_argument("bank", type=Path)
    check.add_argument("--milestones", type=int, nargs="+", required=True)
    check.add_argument("--replay", action="store_true", help="replay even where a saved state exists")
    args = parser.parse_args(argv)
    if args.command == "index":
        for bank in args.banks:
            index = build_index(bank)
            (bank / INDEX).write_text(json.dumps(index, indent=2) + "\n")
            print(bank, len(index["checkpoints"]) - 1, "checkpoints,",
                  "segments", [e["segment_actions"] for e in index["checkpoints"][:-1]])
    elif args.command == "build":
        build_states(args.bank, set(args.milestones) if args.milestones else None)
    else:
        index = load_index(args.bank)
        for k in args.milestones:
            env = make_env(index["seed"], index.get("environment_horizon"), index.get("has_offscreen_renderer", True))
            entry = restore(env, args.bank, k, replay=args.replay)
            done = sorted(n for n, v in env.evaluator_state()["milestones"].items() if v)
            assert done == entry["done"], (done, entry["done"])
            print(f"checkpoint {k}: {entry['actions']} actions, by {entry['restored_by']}, digest ok, "
                  f"{len(done)} milestones", flush=True)
            env.close()


if __name__ == "__main__":
    main()
