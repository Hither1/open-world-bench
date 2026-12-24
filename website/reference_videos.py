"""Task-to-recording catalogue. Only verified, present media becomes a play link."""
from pathlib import Path
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
SHARED = {
    f"videos/{path}": f"media/video/{Path(path).name}"
    for path in ("minecraft/ender-dragon-end-clip.mp4", "lemon-tart/lemon-tart-full.mp4")
}


def catalogue(tasks, output=None):
    copied = set()

    def asset(path):
        source = ROOT / path
        if not source.is_file():
            raise ValueError(f"Recording asset missing: {path}")
        public = SHARED.get(path, f"media/reference/{path}")
        if output and public not in copied:
            target = output / public
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            copied.add(public)
        return public

    def video(ident, label, source, poster, duration, credit, renderer, scope, provenance, entries=()):
        return dict(id=ident, label=label, duration=duration, credit=credit, renderer=renderer,
                    scope=scope, provenance=asset(provenance), poster=asset(poster) if poster else None,
                    parts=[dict(src=asset(source), start=0, end=duration)], chapters=list(entries))

    missing = {
        "mine-diamond": ("No reference recording is available for Mine Diamond from Scratch yet.", "docs/minecraft-long-horizon-tasks.md"),
    }
    records = {}
    for task in tasks:
        if task["world"] in ("sparshoal", "redpine", "rivetcliff"):
            missing[task["id"]] = ("No Cycles recording is available for the current task. The archive covers an earlier build.",
                                    "docs/" + task["source"])

    receipt = "videos/guest-dessert/middle/guest-dessert-middle-seed-1.json"
    guest = json.loads((ROOT / receipt).read_text())
    records["guest-dessert"] = [video(
        "middle", "Middle-interface reference run", guest["video"], None, guest["video_seconds"],
        "Scripted controller · seed 1 · 30 of 30 milestones · 10× playback",
        "MuJoCo native offscreen renderer · 960 × 540 · no Cycles exporter for RoboCasa.",
        "This controller uses assisted interactions. The episode includes the break after morning cleanup.",
        receipt, [dict(id=m["milestone"], title=m["milestone"].replace("_", " ").capitalize(),
                       time=m["video_seconds"]) for m in guest["milestones"]])]

    records["ender-dragon"] = [video("model", "Model attempt excerpt · not a reference solution", "videos/minecraft/ender-dragon-end-clip.mp4",
        "videos/minecraft/ender-dragon-poster.png", 26.05,
        "Opus 5 model life · diagnostic diamond-kit start in The End",
        "Native Minecraft capture via MFM / MCU · 640 × 360 source, existing 1280 × 720 upscaled delivery copy · no Cycles exporter.",
        "No successful reference video is available. This model attempt destroys three end crystals; it does not defeat the dragon. It does not show the from-scratch task.",
        "videos/minecraft/ender-dragon-end-clip.json")]
    records["lemon-tart"] = [video("partial", "Continuous procedure run · incomplete", "videos/lemon-tart/lemon-tart-full.mp4",
        "videos/lemon-tart/lemon-tart-full-poster.png", 461.3,
        "Scripted robot controller · seed 1 · 20 of 21 milestones · 6× playback",
        "MuJoCo native offscreen renderer · 1280 × 720 · no Cycles exporter for RoboCasa.",
        "The run fails after 6:41 while trying to remove the whisk from the dishwasher rack. It does not complete tools_restored or the final task; rack placement was changed after this recording.",
        "videos/lemon-tart/lemon-tart-full.json")]

    for task in tasks:
        task_id = task["id"]
        task["recordings"] = records.get(task_id, [])
        if not task["recordings"]:
            reason, source = missing[task_id]  # Every unrecorded task needs an explicit explanation.
            task["recordingUnavailable"] = dict(reason=reason, source=f"https://github.com/Hither1/open-world-bench/blob/main/{source}")
        for recording in task["recordings"]:
            ids = {m["id"] for m in task["milestones"]}
            # Some source chapter lists include a terminal hold; it is not a milestone.
            recording["chapters"] = [c for c in recording["chapters"] if c["id"] in ids]
            entries = recording["chapters"]
            if any(c["time"] is None or not 0 <= c["time"] < recording["duration"] for c in entries):
                raise ValueError(f"Invalid chapter timestamp: {task_id}")
            if len({c["id"] for c in entries}) != len(entries):
                raise ValueError(f"Duplicate chapter: {task_id}")
            if [c["time"] for c in entries] != sorted(c["time"] for c in entries):
                raise ValueError(f"Unordered chapters: {task_id}")
            end = 0
            for part in recording["parts"]:
                if abs(part["start"] - end) > .01 or part["end"] <= part["start"]:
                    raise ValueError(f"Non-contiguous video: {task_id}")
                end = part["end"]
            if abs(end - recording["duration"]) > .01:
                raise ValueError(f"Incomplete recording: {task_id}")
