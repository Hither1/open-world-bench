"""Extract the 20 reached milestones from the archived lemon tart run."""
import hashlib
import json
from pathlib import Path
import subprocess
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "assets/milestones"
FFMPEG = shutil.which("ffmpeg") or ROOT / ".cache/render-tools/ffmpeg"
WIDTH = 960


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame(video, seconds, target):
    """Decode the frame at ``seconds`` and store it as a 960-pixel-wide WebP."""
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            str(FFMPEG), "-y", "-nostdin", "-v", "error",
            "-ss", f"{max(0.0, seconds):.3f}", "-i", str(ROOT / video),
            "-frames:v", "1", "-vf", f"scale={WIDTH}:-2:flags=lanczos",
            "-c:v", "libwebp", "-quality", "80", "-compression_level", "6",
            str(target),
        ],
        check=True,
    )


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
    records = lemon_tart()
    for record in records:
        target = OUT / record["task"] / f"{record['milestone']}.webp"
        frame(record["video"], record["seconds"], target)
        record.update(image=str(target.relative_to(ROOT)), image_sha256=sha(target),
                      seconds=round(record["seconds"], 3))
    manifest = dict(method="One decoded frame per milestone from existing recordings; no re-rendering, upscaling or edits beyond a 960-pixel-wide WebP.",
                    records=records)
    (OUT / "recorded.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
