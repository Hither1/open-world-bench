#!/usr/bin/env bash
#SBATCH --job-name=owb-skylands-export
#SBATCH --partition=serial_requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --array=0-1%2
#SBATCH --output=assets/demos/skylands-campaign/export-%A-%a.log
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/export_skylands_campaign.slurm" "$@"
