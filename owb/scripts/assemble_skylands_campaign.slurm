#!/usr/bin/env bash
#SBATCH --job-name=owb-skylands-video
#SBATCH --partition=serial_requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=assets/demos/skylands-campaign/assemble-%j.log
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/assemble_skylands_campaign.slurm" "$@"
