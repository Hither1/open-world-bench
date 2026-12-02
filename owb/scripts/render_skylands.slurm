#!/usr/bin/env bash
#SBATCH --job-name=owb-skylands-cycles
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-1%2
#SBATCH --output=assets/demos/skylands-reference/render-%A-%a.log
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/render_skylands.slurm" "$@"
