"""Publish existing recordings without re-rendering or re-encoding their video.

Asset preparation after a render, not part of the Pages build. The current
Skylands walkthroughs are remuxed at keyframes into files below GitHub's
per-file limit, in videos/skylands/reference/. Encoded packet hashes must
match, in order, before a manifest is written; a part set whose source video
has changed is replaced. The current Wildlands walkthroughs are small enough to
be served from assets/demos/ directly.

videos/skylands/reference-legacy/ holds the earlier rectangular-world
recordings. Their source videos are gone, so they are kept as committed and
never regenerated here. The Wildlands archive is copied byte-for-byte with its
original chapter/renderer receipts when that archive is present.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def run(ffmpeg, *args):
    return subprocess.check_output([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", *map(str, args)], text=True)


def packets(ffmpeg, path):
    output = run(ffmpeg, "-i", path, "-map", "0:v:0", "-c:v", "copy", "-f", "framehash", "-hash", "sha256", "-")
    return [line.split(",")[-1].strip() for line in output.splitlines() if line and not line.startswith("#")]


def poster(ffmpeg, source, target):
    if not target.exists():
        run(ffmpeg, "-n", "-i", source, "-frames:v", 1, "-update", 1, target)


def prepare(ffmpeg):
    for name in ("a", "b"):
        source = ROOT / f"assets/demos/skylands-campaign/task-{name}-seed-7"
        video = source / "walkthrough.mp4"
        receipt = read(source / "video-manifest.json")
        assert digest(video) == receipt["video_sha256"], f"Source hash mismatch: {video}"
        output = ROOT / "videos/skylands/reference"
        output.mkdir(parents=True, exist_ok=True)
        manifest = output / f"task-{name}.json"
        if manifest.exists():
            if read(manifest)["source_sha256"] == receipt["video_sha256"]:
                continue
            for stale in output.glob(f"task-{name}*"):      # parts of an earlier render
                stale.unlink()
        listing = output / f"task-{name}-segments.csv"
        run(ffmpeg, "-n", "-i", video, "-map", "0:v:0", "-c", "copy", "-f", "segment",
            "-segment_time", "180", "-reset_timestamps", "1", "-segment_start_number", "1",
            "-segment_format", "mp4", "-segment_format_options", "movflags=+faststart",
            "-segment_list", listing, "-segment_list_type", "csv", output / f"task-{name}-part-%02d.mp4")
        parts, published_packets = [], []
        for filename, start, end in csv.reader(listing.read_text().splitlines()):
            path = output / Path(filename).name
            assert path.stat().st_size < 95 * 1024 * 1024, f"Part too large: {path}"
            hashes = packets(ffmpeg, path)
            published_packets.extend(hashes)
            parts.append(dict(path=str(path.relative_to(ROOT)), start=float(start), end=float(end),
                              frames=len(hashes), bytes=path.stat().st_size, sha256=digest(path)))
        original_packets = packets(ffmpeg, video)
        assert original_packets == published_packets, "Remux changed, lost or reordered video packets"
        assert len(original_packets) == receipt["frames"]
        image = output / f"task-{name}-poster.png"
        poster(ffmpeg, video, image)
        data = dict(source=str(video.relative_to(ROOT)), source_sha256=digest(video),
                    source_manifest=str((source / "video-manifest.json").relative_to(ROOT)),
                    processing="FFmpeg stream copy at keyframes; no video re-encoding or rescaling",
                    encoded_packet_hashes_match=True, frames=len(original_packets),
                    duration=receipt["duration_seconds"], renderer=receipt["renderer"],
                    encoded_size=receipt["encoded_size"], source_render_size=receipt["source_render_size"],
                    poster=str(image.relative_to(ROOT)), parts=parts,
                    chapters=read(source / "chapters.json"),
                    playback=receipt["playback"], trace_sha256=receipt["trace_sha256"],
                    scope="Current task in the shared-mainland world, with the working-memory probes.")
        manifest.write_text(json.dumps(data, indent=2) + "\n")
        listing.unlink()
        print(f"Skylands {name}: {len(parts)} parts, {len(original_packets)} unchanged encoded frames", flush=True)

    for name in ("a", "b"):
        source = ROOT / f".cache/wildlands-published-before-20261115-130716/task-{name}"
        if not source.exists():
            continue                                         # archive kept as committed
        receipt = read(source / "summary.json")
        video = source / "walkthrough.mp4"
        assert digest(video) == receipt["video_sha256"]
        assert receipt["presentation"]["backend"] == "cycles"
        output = ROOT / "videos/wildlands/reference-legacy"
        output.mkdir(parents=True, exist_ok=True)
        target = output / f"task-{name}.mp4"
        if not target.exists():
            shutil.copyfile(video, target)
        assert digest(target) == receipt["video_sha256"]
        image = output / f"task-{name}-poster.png"
        poster(ffmpeg, target, image)
        data = dict(source_archive=str(source.relative_to(ROOT)), source_sha256=receipt["video_sha256"],
                    video=str(target.relative_to(ROOT)), poster=str(image.relative_to(ROOT)),
                    processing="Byte-for-byte copy of the archived Cycles recording",
                    duration=receipt["video_seconds"], chapters=read(source / "chapters.json"),
                    summary=receipt,
                    scope="Compact checkpoint walkthrough: selected replay states held on screen, not continuous gameplay. Predates the organic-world and working-memory-probe updates.")
        (output / f"task-{name}.json").write_text(json.dumps(data, indent=2) + "\n")
        print(f"Wildlands {name}: restored original Cycles checkpoint walkthrough", flush=True)

    for folder in sorted((ROOT / "videos/teyvat").iterdir()):
        manifest = folder / "walkthrough.json"
        video = folder / "walkthrough.mp4"
        if not (folder.is_dir() and manifest.is_file() and video.is_file()):
            continue
        if video.stat().st_size < 95 * 1024 * 1024:
            continue
        data = read(manifest)
        source_sha = digest(video)
        if data.get("source_sha256") == source_sha and data.get("parts"):
            if all((ROOT / p["path"]).is_file() for p in data["parts"]):
                continue
        for stale in folder.glob("walkthrough-part-*.mp4"):
            stale.unlink()
        listing = folder / "walkthrough-segments.csv"
        run(ffmpeg, "-n", "-i", video, "-map", "0:v:0", "-c", "copy", "-f", "segment",
            "-segment_time", "60", "-reset_timestamps", "1", "-segment_start_number", "1",
            "-segment_format", "mp4", "-segment_format_options", "movflags=+faststart",
            "-segment_list", listing, "-segment_list_type", "csv", folder / "walkthrough-part-%02d.mp4")
        parts, published_packets = [], []
        for filename, start, end in csv.reader(listing.read_text().splitlines()):
            path = folder / Path(filename).name
            assert path.stat().st_size < 95 * 1024 * 1024, f"Part too large: {path}"
            hashes = packets(ffmpeg, path)
            published_packets.extend(hashes)
            parts.append(dict(path=str(path.relative_to(ROOT)), start=float(start), end=float(end),
                              frames=len(hashes), bytes=path.stat().st_size, sha256=digest(path)))
        original_packets = packets(ffmpeg, video)
        assert original_packets == published_packets, "Remux changed, lost or reordered video packets"
        assert len(original_packets) == data["video"]["frames"]
        data["source_sha256"] = source_sha
        data["processing"] = "FFmpeg stream copy at keyframes; no video re-encoding or rescaling"
        data["encoded_packet_hashes_match"] = True
        data["parts"] = parts
        manifest.write_text(json.dumps(data, indent=2) + "\n")
        listing.unlink()
        print(f"Teyvat {folder.name}: {len(parts)} parts, {len(original_packets)} unchanged encoded frames", flush=True)

    # Exact first frames of the other recordings; no poster rescaling.
    for filename, destination in [
        ("videos/clips/wildlands-a-preview-clip.mp4", "videos/wildlands/reference-legacy/task-a-excerpt-poster.png"),
        ("videos/clips/skylands-b-preview-clip.mp4", "videos/skylands/reference-legacy/task-b-excerpt-poster.png"),
        ("videos/minecraft/ender-dragon-end-clip.mp4", "videos/minecraft/ender-dragon-poster.png"),
        ("videos/lemon-tart/lemon-tart-full.mp4", "videos/lemon-tart/lemon-tart-full-poster.png"),
    ]:
        target = ROOT / destination
        target.parent.mkdir(parents=True, exist_ok=True)
        poster(ffmpeg, ROOT / filename, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffmpeg", required=True)
    prepare(parser.parse_args().ffmpeg)
