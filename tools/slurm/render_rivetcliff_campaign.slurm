#!/usr/bin/env bash
#SBATCH --job-name=owb-rivetcliff-full-cycles
#SBATCH --partition=gpu
#SBATCH --constraint=avx512  # replay digests differ on non-AVX-512 CPUs (AMD Milan)
#SBATCH --gres=gpu:nvidia_a100-sxm4-80gb:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-1%2
#SBATCH --output=assets/demos/rivetcliff-campaign/render-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=8
export OWB_CAMPAIGN_RENDER_HELPERS="$PWD/owb/render"
export MPLCONFIGDIR="$PWD/.cache/rivetcliff-campaign/matplotlib-${SLURM_ARRAY_TASK_ID}"
export CUDA_CACHE_PATH="$PWD/.cache/rivetcliff-cycles/cuda-0"
mkdir -p "$MPLCONFIGDIR" "$CUDA_CACHE_PATH"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then task=a; else task=b; fi
trace="assets/demos/rivetcliff-campaign/task-${task}-seed-7"
scene=".cache/rivetcliff-campaign/video-${task}"
frames=".cache/rivetcliff-campaign/full-frames-${task}"
py="${OWB_PYTHON:-python}"
stage_dir="${SLURM_TMPDIR:-/tmp}/owb-rivetcliff-render-${SLURM_JOB_ID}"
blender=$("$py" owb/scripts/stage_rivetcliff_blender.py "$stage_dir")
export CUDA_CACHE_PATH="$stage_dir/cuda"
if [ ! -f "$scene/frames.json" ]; then
  "$py" -u -B -m owb.scripts.rivetcliff_campaign_video export --directory "$trace" --output "$scene"
fi
"$blender" --background --factory-startup --python-exit-code 2 --python "$OWB_CAMPAIGN_RENDER_HELPERS/blender_campaign_baked.py" -- --directory "$scene" --output "$frames" --samples 64 --threads 8 --device OPTIX
"$py" -u -B -m owb.scripts.rivetcliff_campaign_video assemble --directory "$scene" --render-dir "$frames" --output "$trace"
