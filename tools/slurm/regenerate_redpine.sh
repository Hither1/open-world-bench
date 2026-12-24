#!/usr/bin/env bash
# Render both Redpine reference walkthroughs in Cycles with the current
# presentation code. The verified action traces are reused unchanged and are
# replay-checked again by every render chunk and by the assembly job.
#
# Run from the repository root on a Slurm login node:
#   bash tools/slurm/regenerate_redpine.sh
set -euo pipefail
[ -f owb/scripts/redpine_reference.py ] || { echo "Run from the repository root" >&2; exit 1; }
py="${OWB_PYTHON:-python}"
cache="${OWB_FRAME_CACHE:-$PWD/.cache/redpine-cycles}"
stamp=$(date +%Y%m%d-%H%M%S)
# Resumable frames are keyed to source hashes, but start clean so no stale
# chunk layout can mix with the new one.
if [ -e "$cache" ]; then mv "$cache" "${cache}.before-${stamp}"; echo "Moved previous frames to ${cache}.before-${stamp}"; fi
mkdir -p "$cache"
# Assembly never overwrites a published video; archive existing ones.
archive=".cache/redpine-published-before-${stamp}"
for task in a b; do
  dir="assets/demos/redpine-reference/task-${task}-seed-7"
  for f in walkthrough.mp4 summary.json chapters.json preview.png; do
    if [ -e "$dir/$f" ]; then mkdir -p "$archive/task-${task}"; mv "$dir/$f" "$archive/task-${task}/"; fi
  done
done
[ -d "$archive" ] && echo "Archived previous outputs in $archive"
# Fill the checksummed Blender mirror once, before parallel chunks need it.
"$py" owb/scripts/stage_blender.py --mirror-only >/dev/null
render_job=$(sbatch --parsable tools/slurm/render_redpine.slurm)
assemble_job=$(sbatch --parsable --dependency="afterok:${render_job}" tools/slurm/assemble_redpine.slurm)
echo "Submitted: render ${render_job} (23 continuous stride-1 chunks) -> assemble ${assemble_job}"
