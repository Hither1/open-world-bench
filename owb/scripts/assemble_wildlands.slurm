#!/usr/bin/env bash
#SBATCH --job-name=owb-wildlands-video
#SBATCH --partition=serial_requeue
#SBATCH --requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=assets/demos/wildlands-reference/assemble-%j.log
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/assemble_wildlands.slurm" "$@"
