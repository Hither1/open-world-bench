#!/usr/bin/env bash
#SBATCH --job-name=owb-ckpt-bank
#SBATCH --partition=serial_requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=assets/evaluation/checkpoint-bank/collect-%x-%j.log
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/checkpoint_bank.slurm" "$@"
