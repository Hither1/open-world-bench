"""Extract one still per milestone from the existing task recordings.

No re-rendering: each still is a single decoded frame of a published recording,
taken just before the milestone's chapter ends (Wildlands, Skylands) or at the
logged control step where the milestone first latched (lemon tart). Frames keep
their original renderer; captions carry each recording's scope. Unrecorded
milestones get no still. Usage: python assets/milestones/extract_recorded.py
"""
import hashlib
import io
import json
from pathlib import Path
import subprocess

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets/milestones"
FFMPEG = ROOT / ".cache/render-tools/ffmpeg"
WIDTH = 960
HOLD = 0.4  # seconds before a chapter ends: the completed state, before the next cut


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame(video, seconds, target):
    """Decode the frame at ``seconds`` and store it as a 960-pixel-wide WebP."""
    png = subprocess.run([str(FFMPEG), "-v", "error", "-i", str(ROOT / video), "-ss", f"{seconds:.3f}",
                          "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-"],
                         check=True, capture_output=True).stdout
    image = Image.open(io.BytesIO(png)).convert("RGB")
    image = image.resize((WIDTH, round(image.height * WIDTH / image.width)), Image.LANCZOS)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, "WEBP", quality=80, method=6)


def wildlands():
    records = []
    for task, letter in (("frostbound-pass", "a"), ("valley-before-storm", "b")):
        receipt = f"videos/wildlands/reference-legacy/task-{letter}.json"
        data = json.loads((ROOT / receipt).read_text())
        for chapter in data["chapters"]:
            seconds = chapter["end_seconds"] - HOLD
            records.append(dict(task=task, milestone=chapter["id"], video=data["video"], seconds=seconds,
                                provenance=receipt, video_sha256=data["source_sha256"],
                                caption="Earlier compact Wildlands course (before the organic-world and working-memory-probe updates). "
                                        "Privileged reference controller, seed 7. Frame at the end of this milestone's chapter.",
                                renderer="Blender 4.5.4 Cycles · OptiX GPU · 48 samples · 960 × 540"))
    return records


def skylands():
    records = []
    for task, letter in (("fallen-observatory", "a"), ("three-layer-lifeline", "b")):
        receipt = f"videos/skylands/reference-legacy/task-{letter}.json"
        data = json.loads((ROOT / receipt).read_text())
        chapters = data["chapters"]
        for i, chapter in enumerate(chapters):
            end = chapters[i + 1]["video_seconds"] if i + 1 < len(chapters) else data["duration"]
            seconds = end - HOLD
            part = next(p for p in data["parts"] if p["start"] <= seconds < p["end"])
            records.append(dict(task=task, milestone=chapter["id"], video=part["path"], seconds=seconds - part["start"],
                                recording_seconds=seconds, provenance=receipt, video_sha256=part["sha256"],
                                caption="Earlier rectangular-world Skylands campaign (before the organic-world and working-memory-probe updates). "
                                        "Privileged reference controller, seed 7. Frame at the end of this milestone's chapter.",
                                renderer="Blender 4.5.4 Cycles · OptiX GPU · 64 samples · 1280 × 720 scene in a 1600 × 900 annotated frame"))
    return records


def lemon_tart():
    receipt = "videos/lemon-tart/lemon-tart-full.json"
    data = json.loads((ROOT / receipt).read_text())
    dt = data["simulated_seconds"] / data["steps"]  # control step length (0.05 s)
    records = []
    for milestone, step in data["milestone_first_seen_by_stage_end"].items():
        caption = ("Continuous scripted-controller run, seed 1, shown at 6× (20 of 21 milestones). "
                   "Frame at the logged step where this milestone latched. On-screen captions are in Chinese.")
        if milestone == "tools_washed":
            caption += " The dishwasher-rack placement in this stretch was changed after the recording."
        records.append(dict(task="lemon-tart", milestone=milestone, video="videos/lemon-tart/lemon-tart-full.mp4",
                            seconds=step * dt / data["video_speed"], step=step, provenance=receipt,
                            video_sha256=sha(ROOT / "videos/lemon-tart/lemon-tart-full.mp4"), caption=caption,
                            renderer="MuJoCo native offscreen renderer · 1280 × 720 · no Cycles exporter for RoboCasa"))
    return records


def main():
    records = wildlands() + skylands() + lemon_tart()
    for record in records:
        target = OUT / record["task"] / f"{record['milestone']}.webp"
        frame(record["video"], record["seconds"], target)
        record.update(image=str(target.relative_to(ROOT)), image_sha256=sha(target),
                      seconds=round(record["seconds"], 3))
        print("FRAME", record["task"], record["milestone"], f"{record['seconds']:.1f}s", flush=True)
    (OUT / "recorded.json").write_text(json.dumps(dict(
        method="One decoded frame per milestone from existing recordings; no re-rendering, upscaling or edits beyond a 960-pixel-wide WebP.",
        records=records), indent=2) + "\n")
    print(f"Extracted {len(records)} milestone stills", flush=True)


if __name__ == "__main__":
    main()
