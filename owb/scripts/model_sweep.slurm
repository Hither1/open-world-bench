#!/usr/bin/env bash
#SBATCH --job-name=owb-model-sweep
#SBATCH --partition=shared
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=runs/slurm-%x-%j.log
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/model_sweep.slurm" "$@"
