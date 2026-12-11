"""Checkpoint starts for the middle interface, from verified middle-oracle traces: the lemon tart
and the guest dessert (the task is the trace manifest's `task_id`).

    python -m owb.scripts.middle_checkpoints index assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-*
    python -m owb.scripts.middle_checkpoints build assets/evaluation/guest-dessert-middle-v1/middle-oracle-seed-1
    python -m owb.scripts.middle_checkpoints check DIR --milestones 5 15 [--calls N] [--replay]

(`owb.scripts.lemon_tart_middle_checkpoints` and `owb.scripts.guest_dessert_middle_checkpoints`
are the same commands.)

A checkpoint is the state after K milestones: the end of the trace's call in which the K-th
milestone latched (the call is one model call; several milestones can latch in one, and then
share the state). The bank is the trace directory itself plus `checkpoints.json` (committed)
and `states/kNN.pkl` (git-ignored, rebuilt by `build`).

`index` reads the recorded rows (no replay). Each entry: `milestones` (K), `milestone` (the
K-th to latch), `call` (calls before the start), `decisions`, `control_steps`,
`simulated_seconds`, `digest` (the state digest there), `done`, and `segment_calls` /
`segment_decisions` (what the oracle needed from here to the next checkpoint; a yardstick,
not an expected length). K = 0 is the reset. A guest dessert index also records
`has_offscreen_renderer` (False: the trace's construction, which the guest's reset state depends
on; `GuestDessertBenchEnv._bank_offscreen` reads it).

`build` replays the trace once through `owb.make_env` (the common interface, as `--verify`
does), checking every call's digest, and saves an exact snapshot (owb/tasks/lemon_tart_state.py)
at every checkpoint. Taking a snapshot only reads, so the replay that takes them goes on to
match the trace to its end; `build` checks that too.

Behind `owb.make_env`: `LemonTartConfig` / `GuestDessertConfig(checkpoint_bank=DIR,
start_milestones=K)`. Reset checks the initial digest, loads the saved state (or, without one or
with `checkpoint_replay=True`, replays the first `call` calls through the middle interface) and
checks the digest at the checkpoint; `info["native"]["checkpoint"]` says which (`restored_by`).
The middle interface's counters and diagnostics continue from the trace's; the episode's own
steps and simulated seconds start at 0 (the guest's decision count, for the tracker's delays,
too). A skill-oracle bank (lemon_tart_checkpoints.py, guest_dessert_checkpoints.py) still works
the old way.

`check` starts from each checkpoint through `owb.make_env` and replays the trace's following
calls (all, or `--calls N`), comparing the digest and milestones after every call with the
trace: the uninterrupted run. The bank must come from the same seed and initial state.
"""
from __future__ import annotations

import argparse
import importlib
import json
import pickle
import time
from pathlib import Path

INDEX = "checkpoints.json"
STATES = "states"
LEMON = "mobile_manipulation/lemon-tart-v1"
GUEST = "mobile_manipulation/guest-dessert-v1"
# per task: its milestone order, its native config, and what the index adds for its construction
TASKS = {
    LEMON: dict(flow="owb.tasks.lemon_tart_flow", config=("owb.tasks.lemon_tart_bench", "LemonTartConfig"),
                index_extra={}),
    GUEST: dict(flow="owb.tasks.guest_dessert_flow", config=("owb.tasks.guest_dessert_bench", "GuestDessertConfig"),
                index_extra=dict(has_offscreen_renderer=False)),
}


def _task(task_id):
    if task_id not in TASKS:
        raise ValueError(f"no middle checkpoint starts for {task_id!r}")
    return TASKS[task_id]


def milestones_of(task_id):
    return importlib.import_module(_task(task_id)["flow"]).MILESTONES


def task_of(bank):
    return json.loads((Path(bank) / "manifest.json").read_text())["task_id"]


def is_middle_bank(bank):
    manifest = Path(bank) / "manifest.json"
    return manifest.exists() and json.loads(manifest.read_text()).get("interface") == "middle"


def build_index(bank):
    from owb.scripts.lemon_tart_middle_oracle import read_rows

    bank = Path(bank)
    manifest = json.loads((bank / "manifest.json").read_text())
    summary = json.loads((bank / "summary.json").read_text())
    verification = json.loads((bank / "verification.json").read_text())
    if not verification.get("verified") or verification.get("actions_sha256") != summary["actions_sha256"]:
        raise RuntimeError(f"{bank} is not a verified middle trace")
    task_id = manifest["task_id"]
    order = milestones_of(task_id)
    extra = dict(_task(task_id)["index_extra"])
    for key in extra:  # the trace's own construction
        if key in manifest.get("environment", {}):
            extra[key] = manifest["environment"][key]
    entries = [dict(milestones=0, milestone=None, call=0, decisions=0, control_steps=0, simulated_seconds=0.0,
                    digest=manifest["initial_digest"], done=[])]
    seen = []
    for row in read_rows(bank):
        for name in [m for m in order if m in row["milestones"] and m not in seen]:
            seen.append(name)
            entries.append(dict(milestones=len(seen), milestone=name, call=row["call"], decisions=row["decision"],
                                control_steps=row["control_step"], simulated_seconds=row["seconds"],
                                digest=row["digest"], done=list(row["milestones"])))
    for a, b in zip(entries, entries[1:]):
        a["segment_calls"], a["segment_decisions"] = b["call"] - a["call"], b["decisions"] - a["decisions"]
    entries[-1]["segment_calls"] = entries[-1]["segment_decisions"] = None
    return dict(task=task_id, interface="middle", seed=manifest["seed"], trace_actions_sha256=summary["actions_sha256"],
                initial_digest=manifest["initial_digest"], code_commit=manifest["code_commit"],
                replay_environment=manifest["replay_environment"], **extra,
                start="end of the call in which the K-th milestone latched", checkpoints=entries)


def load_index(bank):
    return json.loads((Path(bank) / INDEX).read_text())


def entry_of(index, k):
    entry = next((e for e in index["checkpoints"] if e["milestones"] == k), None)
    if entry is None:
        raise ValueError(f"the bank has no checkpoint after {k} milestones")
    return entry


def state_path(bank, k):
    return Path(bank) / STATES / f"k{int(k):02d}.pkl"


def load_state(bank, k, index):
    with open(state_path(bank, k), "rb") as f:
        snap = pickle.load(f)
    if snap.get("bank_actions_sha256") != index["trace_actions_sha256"]:
        raise RuntimeError(f"{state_path(bank, k)} was not built from this bank's trace")
    return snap


def step_row(env, row, neutral):
    """One recorded call through a common-interface env, with the runner's repeat rule.
    Returns (executed, terminated or truncated, info)."""
    from owb.scripts.lemon_tart_middle_oracle import _common

    action = _common(row["action"], neutral)
    executed, ended, info = 0, False, None
    for _ in range(row["repeat"]):
        before = sum(env.native.info["milestones"].values())
        _, _, terminated, truncated, info = env.step(action)
        executed += 1
        ended = terminated or truncated
        if ended or sum(info["native"]["milestones"].values()) > before:
            break
    return executed, ended, info


def replay_calls(bench, rows):
    """Replay recorded calls straight into a bench env's middle interface (the slow checkpoint
    start), with the repeat rule; checks each call's digest. The caller turns the camera off."""
    from owb.scripts.lemon_tart_middle_oracle import internal_action

    for row in rows:
        a = internal_action(row["action"])
        for _ in range(row["repeat"]):
            before = sum(bench.env.tracker.done.values())
            _, _, terminated, truncated, _ = bench._step_middle(a)
            if terminated or truncated or sum(bench.env.tracker.done.values()) > before:
                break
        if bench.state_digest() != row["digest"]:
            raise RuntimeError(f"checkpoint replay diverged by the end of call {row['call']}")


def make_env(seed, k=0, bank=None, replay=False, image_size=(64, 48), task=None):
    """owb.make_env for the bank's task (or `task`; the lemon tart without either), started after
    k milestones of `bank` when k > 0."""
    import owb

    task = task or (task_of(bank) if bank else LEMON)
    module, name = _task(task)["config"]
    config = getattr(importlib.import_module(module), name)
    cfg = config(checkpoint_bank=str(bank) if k else None, start_milestones=k, checkpoint_replay=replay)
    return owb.make_env(task, seed=seed, image_size=image_size, native_config=cfg)


def build_states(bank, ks=None):
    """Replay the trace once through make_env, checking every call, and save the snapshot at each
    checkpoint (K >= 1; all or those in `ks`). Returns the paths written."""
    from owb.bench.framework import neutral_action
    from owb.scripts.lemon_tart_middle_oracle import read_rows
    from owb.tasks import lemon_tart_state

    bank = Path(bank)
    index = load_index(bank)
    wanted = {}
    for e in index["checkpoints"]:
        if e["milestones"] and (ks is None or e["milestones"] in ks):
            wanted.setdefault(e["call"], []).append(e)
    (bank / STATES).mkdir(exist_ok=True)
    written, t0 = [], time.time()
    with make_env(index["seed"], task=index["task"]) as env:
        env.reset(seed=index["seed"])
        if env.native.state_digest() != index["initial_digest"]:
            raise RuntimeError("Bank was collected from a different initial state")
        for row in read_rows(bank):
            executed, _, _ = step_row(env, row, neutral_action)
            if executed != row["executed"] or env.native.state_digest() != row["digest"]:
                raise RuntimeError(f"replay diverged by the end of call {row['call']}")
            for entry in wanted.get(row["call"], []):
                snap = lemon_tart_state.snapshot(env.native)
                snap.update(checkpoint=entry, bank_actions_sha256=index["trace_actions_sha256"])
                path = state_path(bank, entry["milestones"])
                with open(f"{path}.partial", "wb") as f:
                    pickle.dump(snap, f, protocol=pickle.HIGHEST_PROTOCOL)
                Path(f"{path}.partial").replace(path)
                written.append(path)
                print(f"checkpoint {entry['milestones']} ({entry['milestone']}): call {row['call']} -> {path} "
                      f"({path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.0f} s)", flush=True)
        final = json.loads((bank / "summary.json").read_text())["final_digest"]
        if env.native.state_digest() != final:
            raise RuntimeError("the replay that took the snapshots did not end in the trace's final state")
    print(f"built {len(written)} states; the replay matched the trace to its end ({time.time() - t0:.0f} s)")
    return written


def check(bank, k, calls=None, replay=False):
    """Start from checkpoint k through make_env and replay the trace's following calls, comparing
    every call's digest and milestones with the trace. Returns a result dict."""
    from owb.bench.framework import neutral_action
    from owb.scripts.lemon_tart_middle_oracle import read_rows

    index = load_index(bank)
    order = milestones_of(index["task"])
    entry = entry_of(index, k)
    t0 = time.time()
    with make_env(index["seed"], k, bank, replay, task=index["task"]) as env:
        _, info = env.reset(seed=index["seed"])
        start = time.time() - t0
        cp = info["native"]["checkpoint"]
        assert cp["digest"] == entry["digest"] and env.native.state_digest() == entry["digest"]
        done = [m for m in order if info["native"]["milestones"][m]]
        assert done == entry["done"], (done, entry["done"])
        rows = [r for r in read_rows(bank) if r["call"] > entry["call"]]
        rows = rows if calls is None else rows[:calls]
        for row in rows:
            executed, _, info = step_row(env, row, neutral_action)
            if executed != row["executed"] or env.native.state_digest() != row["digest"]:
                raise RuntimeError(f"checkpoint {k}: differs from the uninterrupted run after call {row['call']}")
            done = [m for m in order if info["native"]["milestones"][m]]
            if done != row["milestones"]:
                raise RuntimeError(f"checkpoint {k}: milestones differ after call {row['call']}")
        result = dict(milestones=k, restored_by=cp["restored_by"], start_seconds=round(start, 1),
                      calls_checked=len(rows), last_call=rows[-1]["call"] if rows else entry["call"],
                      final_milestones=len(done), total_seconds=round(time.time() - t0, 1))
    print(json.dumps(result), flush=True)
    return result


def main(argv=None, description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    idx = sub.add_parser("index", help="write checkpoints.json into verified middle trace directories")
    idx.add_argument("banks", type=Path, nargs="+")
    build = sub.add_parser("build", help="replay a trace once and save the state at its checkpoints")
    build.add_argument("bank", type=Path)
    build.add_argument("--milestones", type=int, nargs="+", help="only these checkpoints (default all)")
    chk = sub.add_parser("check", help="start from checkpoints through make_env and replay on against the trace")
    chk.add_argument("bank", type=Path)
    chk.add_argument("--milestones", type=int, nargs="+", required=True)
    chk.add_argument("--calls", type=int, default=None, help="calls to replay after the start (default all)")
    chk.add_argument("--replay", action="store_true", help="replay the prefix even where a saved state exists")
    args = parser.parse_args(argv)
    if args.command == "index":
        for bank in args.banks:
            index = build_index(bank)
            (bank / INDEX).write_text(json.dumps(index, indent=1) + "\n")
            print(bank, len(index["checkpoints"]) - 1, "checkpoints, segment calls",
                  [e["segment_calls"] for e in index["checkpoints"][:-1]])
    elif args.command == "build":
        build_states(args.bank, set(args.milestones) if args.milestones else None)
    else:
        for k in args.milestones:
            check(args.bank, k, args.calls, args.replay)


if __name__ == "__main__":
    main()
