#!/usr/bin/env bash
#SBATCH --job-name=owb-wildlands-cycles
#SBATCH --partition=gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=avx512&(rtxa6000|rtx6000pro|a40)  # replay digests differ on non-AVX-512 CPUs (AMD Milan)
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00  # ~84-189 frames x ~7 s measured on RTX PRO 6000 / A6000; frames resume on requeue
#SBATCH --array=0-22%23
#SBATCH --output=assets/demos/wildlands-reference/render-chunk-%A-%a.log

# One GPU per milestone range; tools/slurm/assemble_wildlands.slurm joins them.
# Submit both through tools/slurm/regenerate_wildlands.sh from the repository root.
# Each chunk replays its trace from the start with full checks, then renders every
# action continuously (--stride 1) in one persistent Blender process (Cycles OptiX,
# 48 samples, native 960x540, OpenImageDenoise). Python exports the next state while
# Blender renders the previous one.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit this script through sbatch from the repository root}"
test -f owb/scripts/wildlands_reference.py
# Ranges are balanced by primitive action count for stride=1 continuous rendering
# (A: 1131 actions across 8 chunks; B: 1991 actions across 15 chunks; max 189 frames/chunk).
case "$SLURM_ARRAY_TASK_ID" in
  0)  task=a; first=1;  last=2;;
  1)  task=a; first=3;  last=3;;
  2)  task=a; first=4;  last=4;;
  3)  task=a; first=5;  last=6;;
  4)  task=a; first=7;  last=7;;
  5)  task=a; first=8;  last=8;;
  6)  task=a; first=9;  last=9;;
  7)  task=a; first=10; last=12;;
  8)  task=b; first=1;  last=2;;
  9)  task=b; first=3;  last=3;;
  10) task=b; first=4;  last=5;;
  11) task=b; first=6;  last=7;;
  12) task=b; first=8;  last=9;;
  13) task=b; first=10; last=11;;
  14) task=b; first=12; last=13;;
  15) task=b; first=14; last=15;;
  16) task=b; first=16; last=16;;
  17) task=b; first=17; last=17;;
  18) task=b; first=18; last=19;;
  19) task=b; first=20; last=20;;
  20) task=b; first=21; last=21;;
  21) task=b; first=22; last=23;;
  22) task=b; first=24; last=24;;
  *) exit 2;;
esac
py="${OWB_PYTHON:-python}"
# Node-local disk for Blender and the large per-frame scene snapshots.
local_dir="${SLURM_TMPDIR:-/tmp}/owb-wildlands-${SLURM_JOB_ID}"
mkdir -p "$local_dir/tmp" "$local_dir/cuda"
trap 'rm -rf "$local_dir"' EXIT
export TMPDIR="$local_dir/tmp" CUDA_CACHE_PATH="$local_dir/cuda"
export OWB_BLENDER="$("$py" owb/scripts/stage_blender.py "$local_dir/blender")"
export OWB_CYCLES_DEVICE=OPTIX
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export OWB_FRAME_CACHE="${OWB_FRAME_CACHE:-$PWD/.cache/wildlands-cycles}"
export MPLCONFIGDIR="$OWB_FRAME_CACHE/matplotlib-$SLURM_ARRAY_TASK_ID"
mkdir -p "$MPLCONFIGDIR"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "Task $task milestones $first-$last (stride 1 continuous); Blender $OWB_BLENDER"
"$py" -u -B -m owb.scripts.wildlands_reference \
  --render-chunk "assets/demos/wildlands-reference/task-${task}-seed-7" \
  --cache "$OWB_FRAME_CACHE" --milestones "$first" "$last" --stride 1 --samples 48 --threads 4
