"""Attach recorded milestone stills and explain any unavailable images."""
import json
from pathlib import Path
import shutil
import struct

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "assets/milestones"

UNAVAILABLE = {
    "mine-diamond": "No recording or replayable reference trace is available for this task yet.",
    "ender-dragon": "No successful reference recording exists. The only video is a model attempt from a diagnostic start in The End.",
    "guest-dessert": "No individual milestone stills have been published for the guest dessert.",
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


def attach(tasks, output=None):
    figures = {}
    for record in json.loads((SOURCE / "recorded.json").read_text())["records"]:
        key = (record["task"], record["milestone"])
        if key in figures:
            raise ValueError(f"Duplicate milestone figure: {key}")
        figures[key] = record
    known = {(t["id"], m["id"]) for t in tasks for m in t["milestones"]}
    unknown = sorted(set(figures) - known)
    if unknown:
        raise ValueError(f"Figures for unknown milestones: {unknown}")
    for task in tasks:
        for milestone in task["milestones"]:
            if task["world"] in ("sparshoal", "redpine", "rivetcliff"):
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
