#!/usr/bin/env bash
#SBATCH --job-name=owb-first-person
#SBATCH --partition=gpu_requeue
#SBATCH --gres=gpu:1
#SBATCH --constraint=rtxa6000|rtx6000pro|a40
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH --output=runs/slurm-%x-%A-%a.log
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/render_first_person.slurm" "$@"
