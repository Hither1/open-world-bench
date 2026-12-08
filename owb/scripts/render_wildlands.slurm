#!/usr/bin/env bash
#SBATCH --job-name=owb-wildlands-cycles
#SBATCH --partition=gpu_requeue
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtxa6000|rtx6000pro|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00  # ~20 frames x ~13 s measured on an RTX A6000; frames resume on requeue
#SBATCH --array=0-5%6
#SBATCH --output=assets/demos/wildlands-reference/render-chunk-%A-%a.log
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/render_wildlands.slurm" "$@"
