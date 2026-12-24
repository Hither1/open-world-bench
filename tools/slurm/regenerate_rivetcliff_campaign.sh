#!/usr/bin/env bash
# Regenerate both Rivetcliff campaign walkthroughs with the current presentation
# code (landscape, lighting, materials). The verified action traces are reused
# unchanged; every replay is checked again during export.
#
# Run from the repository root on a Slurm login node:
#   bash tools/slurm/regenerate_rivetcliff_campaign.sh
# Then, after the final job succeeds:
#   cp assets/demos/rivetcliff-campaign/task-a-seed-7/walkthrough.mp4 videos/rivetcliff/rivetcliff-15-milestones.mp4
#   cp assets/demos/rivetcliff-campaign/task-b-seed-7/walkthrough.mp4 videos/rivetcliff/rivetcliff-24-milestones.mp4
set -euo pipefail
[ -f owb/render/blender_campaign.py ] || { echo "Run from the repository root" >&2; exit 1; }
if [ -n "$(git status --porcelain -- owb open_world_bench)" ]; then
  echo "Commit render/simulator changes first; the render contract records source hashes." >&2; exit 1
fi
stamp=$(date +%Y%m%d-%H%M%S)
# Scene caches from earlier renders would otherwise be reused as-is.
if [ -e .cache/rivetcliff-campaign ]; then mv .cache/rivetcliff-campaign ".cache/rivetcliff-campaign.before-${stamp}"; fi
mkdir -p .cache/rivetcliff-campaign
# The merge step only assembles when no walkthrough exists; archive the old ones.
archive=".cache/rivetcliff-published-before-${stamp}"
for task in a b; do
  dir="assets/demos/rivetcliff-campaign/task-${task}-seed-7"
  mkdir -p "$archive/task-${task}"
  for f in preview.png chapters.json video-manifest.json rendered-frame-verification.json \
           camera-verification.json frame-records.json playback-verification.json frames.json geometry.json; do
    if [ -e "$dir/$f" ]; then cp -p "$dir/$f" "$archive/task-${task}/"; fi
  done
  if [ -e "$dir/walkthrough.mp4" ]; then mv "$dir/walkthrough.mp4" "$archive/task-${task}/"; fi
done
echo "Archived previous outputs in $archive"
export_job=$(sbatch --parsable tools/slurm/export_rivetcliff_campaign.slurm)
render_job=$(sbatch --parsable --dependency="afterok:${export_job}" tools/slurm/render_rivetcliff_campaign_chunks.slurm)
camera_job=$(sbatch --parsable --dependency="afterok:${export_job}" tools/slurm/render_rivetcliff_campaign_camera.slurm)
# Sequential assembly: the second job rebuilds the index from both new videos.
assemble_a=$(sbatch --parsable --dependency="afterok:${render_job}:${camera_job}" tools/slurm/assemble_rivetcliff_campaign.slurm a)
assemble_b=$(sbatch --parsable --dependency="afterok:${assemble_a}" tools/slurm/assemble_rivetcliff_campaign.slurm b)
echo "Submitted: export ${export_job} -> render ${render_job}, camera ${camera_job} -> assemble ${assemble_a}, ${assemble_b}"
