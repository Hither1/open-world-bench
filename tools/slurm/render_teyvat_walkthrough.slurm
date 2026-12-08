#!/usr/bin/env bash
#SBATCH --job-name=owb-teyvat-walkthrough
#SBATCH --account=kempner_sham_lab
#SBATCH --partition=kempner_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1
#SBATCH --constraint=avx512&rtx6000pro  # trace digests are checked; traces were collected on AVX-512 CPUs
#SBATCH --exclude=holygpu7c2313         # ECC errors on Cycles jobs (Nov 2026)
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00                 # cached frames resume on requeue
#SBATCH --output=.cache/teyvat-walkthrough/logs/%x-%A-%a.log

# One GPU per chunk of a Teyvat reference-trace walkthrough (Cycles OptiX, 64 spp,
# 1280x720, OpenImageDenoise, presentation-only chase camera). Array index = chunk.
#   sbatch --array=0-5 tools/slurm/render_teyvat_walkthrough.slurm TASK CHUNKS CACHE
# then: python -B -m owb.scripts.teyvat_walkthrough assemble TASK --cache CACHE --output DIR
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
task="${1:?task}" chunks="${2:?chunk count}" cache="${3:?frame cache directory}"
py="${OWB_PYTHON:-python}"
local_dir="${SLURM_TMPDIR:-/tmp}/owb-teyvat-walkthrough-${SLURM_JOB_ID}"
mkdir -p "$local_dir/tmp" "$local_dir/cuda"
trap 'rm -rf "$local_dir"' EXIT
export TMPDIR="$local_dir/tmp" CUDA_CACHE_PATH="$local_dir/cuda" MPLCONFIGDIR="$local_dir/mpl"
export OWB_BLENDER="$("$py" owb/scripts/stage_blender.py "$local_dir/blender")"
export OWB_CYCLES_DEVICE=OPTIX OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
grep -m1 -o 'avx512f' /proc/cpuinfo
"$py" -u -B -m owb.scripts.teyvat_walkthrough render "$task" --chunk "$SLURM_ARRAY_TASK_ID" "$chunks" \
  --cache "$cache" --samples 64 --threads 8
