#!/usr/bin/env bash
#SBATCH --job-name=owb-covers
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtxa6000|rtx6000pro|a40|a100|h100|h200
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=.cache/covers-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
destination="${1:?Pass a new output directory}"
shift
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
cover_local="${SLURM_TMPDIR:-/tmp}/owb-covers-${SLURM_JOB_ID}"
mkdir -p "$cover_local"
export TMPDIR="$cover_local" CUDA_CACHE_PATH="$cover_local/cuda"
py="${OWB_PYTHON:-python}"
blender="$PWD/.cache/render-tools/blender-4.5.4-linux-x64/blender"
if [ ! -x "$blender" ]; then
  blender="$("$py" owb/scripts/stage_blender.py "$cover_local/blender")"
fi
nvidia-smi --query-gpu=name,driver_version --format=csv
"$py" -u -B assets/covers/export.py "$destination" "$@"
if [ -f "$destination/redpine.npz" ]; then
  "$blender" --background --factory-startup --python-exit-code 1 \
    --python assets/covers/render.py -- \
    --scene "$destination/redpine.npz" --output "$destination/redpine.png" \
    --blend "$destination/redpine.blend" --samples 128 --threads 8 --device OPTIX
fi
if [ -d "$destination/rivetcliff_bundle" ]; then
  "$blender" --background --factory-startup --python-exit-code 1 \
    --python assets/covers/render_rivetcliff.py -- \
    --bundle "$destination/rivetcliff_bundle" --output "$destination" \
    --samples 128 --threads 8 --device OPTIX
fi
ls -la "$destination"
