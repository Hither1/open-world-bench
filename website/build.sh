#!/usr/bin/env bash
# Assemble the GitHub Pages site into an output directory (default: _site).
#
# The page source lives in website/. Media is copied from the repository at
# build time so GIFs, screenshots and MP4 clips are never duplicated in git.
#
#   bash website/build.sh            # -> _site/
#   bash website/build.sh /tmp/owb   # -> /tmp/owb/
#   python website/preview.py --port 8000   # local preview with video seeking
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$ROOT/_site}"

rm -rf "$OUT"
mkdir -p "$OUT/media/gif" "$OUT/media/img" "$OUT/media/video"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
  if command -v python3.12 >/dev/null 2>&1; then
    PYTHON="python3.12"
  else
    PYTHON="python3"
  fi
fi

cp "$ROOT/website/"{index.html,style.css,main.js,leaderboard-data.js,leaderboard.js,task-explorer.css,task-explorer.js,reference-player.js} "$OUT/"
"$PYTHON" "$ROOT/website/build_task_data.py" "$OUT/task-data.js" --media-output "$OUT"
touch "$OUT/.nojekyll"

# Animated previews (8 s, 480 px) cut from the MP4s below.
cp "$ROOT"/assets/demos/readme/{teyvat,skylands,wildlands,minecraft-ender-dragon,lemon-tart}.gif "$OUT/media/gif/"

# Blender Cycles stills (seed 7).
cp "$ROOT"/assets/screenshots/wildlands-blender.png "$OUT/media/img/"

# Environment covers: Cycles and native captures, WebP with PNG fallback.
cp "$ROOT"/assets/covers/*-cover.{png,webp} "$OUT/media/img/"

# Full clips. All are H.264 with fast-start metadata, so they stream in browsers.
cp "$ROOT/videos/clips/skylands-b-preview-clip.mp4" \
   "$ROOT/videos/clips/wildlands-a-preview-clip.mp4" \
   "$ROOT/videos/minecraft/ender-dragon-end-clip.mp4" \
   "$ROOT/videos/lemon-tart/lemon-tart-full.mp4" \
   "$OUT/media/video/"

# Blog posts. Images point at the covers already in media/img, so none are copied twice.
mkdir -p "$OUT/blog/memory-pilots"
sed 's#src="media/#src="../../media/img/#g' "$ROOT/website/blog/memory-pilots/index.html" \
  > "$OUT/blog/memory-pilots/index.html"

echo "Built site in $OUT ($(du -sh "$OUT" | cut -f1))"
