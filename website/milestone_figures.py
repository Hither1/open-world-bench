"""Attach one still per milestone, from assets/milestones, to the explorer data.

Stills are either Cycles renders of the verified Teyvat reference traces
(teyvat.json) or single frames of existing recordings (recorded.json). A
milestone without a still gets an explicit reason; another milestone's or
task's image is never substituted.
"""
import json
from pathlib import Path
import shutil
import struct

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/milestones"

UNAVAILABLE = {
    "mine-diamond": "No recording or replayable reference trace is available for this task yet.",
    "ender-dragon": "No successful reference recording exists. The only video is a model attempt from a diagnostic start in The End.",
    "guest-dessert": "This is a proposed task. Its second room is not implemented, so there is nothing to show.",
}
MISSING = {
    ("lemon-tart", "tools_restored"): "Not reached in the recorded run, which fails while removing the whisk from the dishwasher rack.",
}


def webp_size(path):
    """Width and height of a lossy or lossless WebP (standard library only)."""
    data = path.read_bytes()[:30]
    chunk = data[12:16]
    if chunk == b"VP8 ":
        width, height = struct.unpack("<HH", data[26:30])
        return width & 0x3FFF, height & 0x3FFF
    if chunk == b"VP8L":
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if chunk == b"VP8X":
        return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1
    raise ValueError(f"Unrecognised WebP: {path}")


def records():
    found = []
    for name in ("teyvat.json", "recorded.json"):
        path = SOURCE / name
        if path.is_file():
            found += json.loads(path.read_text())["records"]
    return found


def attach(tasks, output=None):
    # The archived courses have different actions, visuals or milestone IDs.
    archived = {"frostfall-spire", "fivefold-cleansing", "zenith-archive", "frostbound-pass",
                "valley-before-storm", "fallen-observatory", "three-layer-lifeline"}
    figures = {}
    for record in records():
        key = (record["site_task"] if "site_task" in record else record["task"], record["milestone"])
        if key[0] in archived:
            continue
        if key in figures:
            raise ValueError(f"Duplicate milestone figure: {key}")
        figures[key] = record
    known = {(t["id"], m["id"]) for t in tasks for m in t["milestones"]}
    unknown = sorted(set(figures) - known)
    if unknown:
        raise ValueError(f"Figures for unknown milestones: {unknown}")
    for task in tasks:
        for milestone in task["milestones"]:
            if task["world"] in ("teyvat", "wildlands", "skylands"):
                milestone["figureUnavailable"] = "A matching Cycles still is pending."
                continue
            key = (task["id"], milestone["id"])
            record = figures.get(key)
            if record is None:
                reason = MISSING.get(key) or UNAVAILABLE.get(task["id"])
                if reason is None:
                    raise ValueError(f"Milestone {key} has neither a figure nor a stated reason")
                milestone["figureUnavailable"] = reason
                continue
            source = ROOT / record["image"]
            if not source.is_file():
                raise ValueError(f"Milestone figure missing: {record['image']}")
            public = f"media/milestones/{task['id']}/{milestone['id']}.webp"
            if output:
                target = output / public
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
            width, height = webp_size(source)
            milestone["figure"] = dict(src=public, width=width, height=height,
                                       caption=record["caption"], renderer=record["renderer"])
