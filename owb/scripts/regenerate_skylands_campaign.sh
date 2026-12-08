#!/usr/bin/env bash
# Compatibility launcher; submit/run from the repository root.
set -euo pipefail
exec bash "${SLURM_SUBMIT_DIR:-$PWD}/tools/slurm/regenerate_skylands_campaign.sh" "$@"
