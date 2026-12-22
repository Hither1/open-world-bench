"""Task-to-recording catalogue. Only verified, present media becomes a play link."""
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SHARED = {
    "videos/teyvat/frostfall-spire/walkthrough.mp4": "media/video/teyvat-frostfall-spire.mp4",
    "assets/demos/wildlands-reference/task-a-seed-7/walkthrough.mp4": "media/video/wildlands-a-walkthrough.mp4",
    **{
        f"videos/{path}": f"media/video/{Path(path).name}" for path in (
            "clips/skylands-b-preview-clip.mp4",
            "clips/wildlands-a-preview-clip.mp4", "minecraft/ender-dragon-end-clip.mp4",
            "lemon-tart/lemon-tart-full.mp4",
        )
    },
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

    def read(path):
        return json.loads((ROOT / path).read_text())

    def chapters(path):
        return [dict(id=c["id"], title=c["title"], time=c.get("start_seconds", c.get("video_seconds"))) for c in read(path)]

    def video(ident, label, source, poster, duration, credit, renderer, scope, provenance, entries=()):
        return dict(id=ident, label=label, duration=duration, credit=credit, renderer=renderer,
                    scope=scope, provenance=asset(provenance), poster=asset(poster),
                    parts=[dict(src=asset(source), start=0, end=duration)], chapters=list(entries))

    missing = {
        "mine-diamond": ("No reference recording is available for Mine Diamond from Scratch yet.", "docs/minecraft-long-horizon-tasks.md"),
        "guest-dessert": ("This is a proposed task. Its second room and reference recording are not implemented yet.", "docs/mobile-manipulation-tasks.md"),
    }
    records = {}
    for task_id, letter in (("frostbound-pass", "a"), ("valley-before-storm", "b")):
        folder = f"assets/demos/wildlands-reference/task-{letter}-seed-7"
        data = read(f"{folder}/summary.json")
        shot = data["presentation"]
        checkpoint_mode = data.get("checkpoint_walkthrough", True)
        records[task_id] = [video(
            "checkpoint" if checkpoint_mode else "continuous",
            "Complete checkpoint walkthrough" if checkpoint_mode else "Complete continuous walkthrough",
            f"{folder}/walkthrough.mp4", f"{folder}/preview.png",
            data["video_seconds"], f"Privileged reference controller · seed 7 · {data['required']} milestones",
            f"{shot['blender'].removesuffix(' LTS')} Cycles · OptiX GPU · {shot['samples']} samples · native {shot['width']} × {shot['height']} scene.",
            ("Current Wildlands world on the shared mainland, with winding roads and the working-memory probes. Selected replay states held on screen, not continuous gameplay."
             if checkpoint_mode else
             f"Current Wildlands world on the shared mainland, with winding roads and the working-memory probes. Continuous action replay (stride {data.get('render_stride', 1)}; brief holds on gestures and milestones)."),
            f"{folder}/summary.json", chapters(f"{folder}/chapters.json"))]
    records["frostbound-pass"].append(video("excerpt", "Continuous-motion excerpt", "videos/clips/wildlands-a-preview-clip.mp4",
        "videos/wildlands/reference-legacy/task-a-excerpt-poster.png", 51.8,
        "Privileged reference controller · seed 7 · A01–A05 and A09–A10 only",
        "Blender 4.5.4 Cycles · OptiX GPU · 48 samples · 960 × 540.",
        "A partial preview of the earlier compact course, before the shared world, winding roads and working-memory probes. The complete checkpoint walkthrough of the current task is in the recording selector.",
        "videos/clips/wildlands-a-preview-clip.json"))

    for task_id, letter in (("fallen-observatory", "a"), ("three-layer-lifeline", "b")):
        receipt = f"videos/skylands/reference/task-{letter}.json"
        data = read(receipt)
        shot = data["renderer"]
        records[task_id] = [dict(id="full", label="Complete task walkthrough", duration=data["duration"],
            credit=f"Privileged reference controller · seed 7 · {15 if letter == 'a' else 24} milestones",
            renderer=f"Blender {shot['blender_version'].removesuffix(' LTS')} Cycles · OptiX GPU · {shot['samples']} samples · "
                     f"native {shot['width']} × {shot['height']} scene in a {data['encoded_size'][0]} × {data['encoded_size'][1]} annotated frame.",
            scope="Current task in the shared-mainland world, with the working-memory probes. Walking plays at 16×, craft travel at 8× and mechanisms at 1×. The complete recording plays across consecutive parts with no video re-encoding or resolution change.",
            provenance=asset(receipt), poster=asset(data["poster"]),
            parts=[dict(src=asset(p["path"]), start=p["start"], end=p["end"]) for p in data["parts"]],
            chapters=[dict(id=c["id"], title=c["title"], time=c["video_seconds"]) for c in data["chapters"]])]
    records["three-layer-lifeline"].append(video("excerpt", "Short task excerpt", "videos/clips/skylands-b-preview-clip.mp4",
        "videos/skylands/reference/task-b-excerpt-poster.png", 102.3,
        "Privileged reference controller · seed 7 · B18–B21 of 24",
        "Blender 4.5.4 Cycles · OptiX GPU · 64 samples · 1280 × 720 scene in a 1600 × 900 annotated frame.",
        "Lossless keyframe excerpt of the current shared-mainland Task B walkthrough (sky-island ascent, B19 sky station, and B20 paraglide descent). The complete 9-part recording is in the recording selector.",
        "videos/clips/skylands-b-preview-clip.json", chapters("videos/clips/skylands-b-preview-clip-chapters.json")))

    for task_id in ("frostfall-spire", "fivefold-cleansing", "zenith-archive"):
        folder = f"videos/teyvat/{task_id}"
        data = read(f"{folder}/walkthrough.json")
        shot, film = data["renderer"], data["video"]
        scope = (
            f"The whole task on the shared island as a {film['time_lapse']:g}× time-lapse: one frame per simulated second, with each interact, attack "
            f"and skill step held for {film['holds_seconds']['action']} s and each milestone for {film['holds_seconds']['milestone']} s. "
            f"The camera is the policy's orbit view pulled in to {data['camera']['boom_metres']:g} m; the action poses are drawn for the video only."
        )
        chapters_list = [dict(id=c["milestone"], title=c["title"], time=c["video_seconds"]) for c in data["chapters"]]
        if data.get("parts"):
            scope += " The complete recording plays across consecutive parts with no video re-encoding or resolution change."
            records[task_id] = [dict(
                id="walkthrough", label="Complete task walkthrough", duration=film["seconds"],
                credit=f"Verified reference trace · seed {data['seed']} · {len(data['chapters'])} milestones",
                renderer=f"{shot['blender'].removesuffix(' LTS')} Cycles · OptiX GPU · {shot['samples']} samples · native {shot['width']} × {shot['height']} scene.",
                scope=scope, provenance=asset(f"{folder}/walkthrough.json"), poster=asset(f"{folder}/poster.webp"),
                parts=[dict(src=asset(p["path"]), start=p["start"], end=p["end"]) for p in data["parts"]],
                chapters=chapters_list,
            )]
        else:
            records[task_id] = [video("walkthrough", "Complete task walkthrough", f"{folder}/{film['file']}", f"{folder}/poster.webp",
                film["seconds"], f"Verified reference trace · seed {data['seed']} · {len(data['chapters'])} milestones",
                f"{shot['blender'].removesuffix(' LTS')} Cycles · OptiX GPU · {shot['samples']} samples · native {shot['width']} × {shot['height']} scene.",
                scope, f"{folder}/walkthrough.json", chapters_list)]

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
