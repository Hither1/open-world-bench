#!/usr/bin/env bash
#SBATCH --job-name=owb-teyvat-milestones
#SBATCH --account=kempner_sham_lab
#SBATCH --partition=kempner_rtx
#SBATCH --constraint=rtx6000pro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=.cache/teyvat-milestones-%j.log
# One Cycles still per Teyvat milestone, from the verified seed-7 reference traces.
# Usage (from the repository root, or a frozen snapshot of it):
#   sbatch assets/milestones/render_teyvat.slurm NEW_OUTPUT_DIR [TASK ...]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
destination="${1:?Pass a new output directory}"
shift
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
local_dir="${SLURM_TMPDIR:-/tmp}/owb-teyvat-milestones-${SLURM_JOB_ID}"
mkdir -p "$local_dir"
export TMPDIR="$local_dir" CUDA_CACHE_PATH="$local_dir/cuda"
py="${OWB_PYTHON:-python}"
blender="$PWD/.cache/render-tools/blender-4.5.4-linux-x64/blender"
if [ ! -x "$blender" ]; then
  blender="$("$py" owb/scripts/stage_blender.py "$local_dir/blender")"
fi
nvidia-smi --query-gpu=name,driver_version --format=csv
"$py" -u -B assets/milestones/export_teyvat.py "$destination" "$@"
for scene in "$destination"/*.npz; do
  name="$(basename "$scene" .npz)"
  "$blender" --background --factory-startup --python-exit-code 1 \
    --python assets/covers/render.py -- \
    --scene "$scene" --output "$destination/$name.png" \
    --samples 128 --threads 8 --device OPTIX
done
ls -la "$destination"
