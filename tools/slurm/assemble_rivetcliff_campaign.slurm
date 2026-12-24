#!/usr/bin/env bash
#SBATCH --job-name=owb-rivetcliff-video
#SBATCH --partition=serial_requeue
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=assets/demos/rivetcliff-campaign/assemble-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
task="${1:?Pass task a or b}"
case "$task" in a|b) ;; *) exit 2;; esac
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export MPLCONFIGDIR="$PWD/.cache/rivetcliff-campaign/matplotlib-assembly-${task}"
mkdir -p "$MPLCONFIGDIR"
"${OWB_PYTHON:-python}" -u -B -m owb.scripts.rivetcliff_campaign_merge --task "$task"
"${OWB_PYTHON:-python}" -u -B -m owb.scripts.rivetcliff_campaign_frame_records --task "$task"
