#!/usr/bin/env bash
#SBATCH --job-name=owb-rivetcliff-cycles
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtxa6000|rtx6000pro|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G  # Blender holds ~52 GB with the presentation landscape; 64 GB was OOM-killed
#SBATCH --time=3:00:00  # landscape geometry adds render time; frames resume on requeue
#SBATCH --array=0-5%6
#SBATCH --output=assets/demos/rivetcliff-campaign/render-chunk-%A-%a.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
export OWB_CAMPAIGN_RENDER_HELPERS="$PWD/owb/render"
stage_dir="${SLURM_TMPDIR:-/tmp}/owb-rivetcliff-render-${SLURM_JOB_ID}"
blender_path=$("${OWB_PYTHON:-python}" owb/scripts/stage_rivetcliff_blender.py "$stage_dir")
export CUDA_CACHE_PATH="$stage_dir/cuda"
mkdir -p "$CUDA_CACHE_PATH"
# Frame intervals tile the exported journey (see chunk_ranges in rivetcliff_campaign_merge.py).
read -r task first last < <("${OWB_PYTHON:-python}" -c 'import sys; from owb.scripts.rivetcliff_campaign_merge import chunk_for; print(*chunk_for(int(sys.argv[1])))' "$SLURM_ARRAY_TASK_ID")
"$blender_path" --background --factory-startup --python-exit-code 2 --python "$OWB_CAMPAIGN_RENDER_HELPERS/blender_campaign_baked.py" -- --directory ".cache/rivetcliff-campaign/video-${task}" --output ".cache/rivetcliff-campaign/final-frames-${task}-${SLURM_ARRAY_TASK_ID}" --first "$first" --last "$last" --samples 64 --threads 8 --device OPTIX
