#!/usr/bin/env bash
#SBATCH --job-name=owb-probe-calibration
#SBATCH --partition=serial_requeue
#SBATCH --no-requeue
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=assets/evaluation/memory-probes/calibration-%j.log

# Calibrate the tier-2 Wildlands memory probes with controlled-memory scripted agents
# (docs/memory-dimensions.md). No model calls.
#   sbatch tools/slurm/probe_calibration.slurm
#   sbatch --export=ALL,OUT=assets/evaluation/memory-probes/calibration-v1,INSTANCES=12 tools/slurm/probe_calibration.slurm
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit through sbatch from the repository root}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"${OWB_PYTHON:-python}" -u -B -m owb.bench.probe_calibration \
  --output "${OUT:-assets/evaluation/memory-probes/calibration-v1}" \
  --instances "${INSTANCES:-12}" --workers "${SLURM_CPUS_PER_TASK:-16}"
