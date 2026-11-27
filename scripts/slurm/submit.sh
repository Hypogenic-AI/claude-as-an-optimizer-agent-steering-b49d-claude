#!/bin/bash
# usage: scripts/slurm/submit.sh <sbatch script> "<description>" [extra sbatch args]  -> prints JOB_ID; creates bundle dir
set -euo pipefail
SCRIPT="$1"; DESC="$2"; shift 2
JOB_ID=$(sbatch --parsable --hold --chdir="$PWD" "$@" "$SCRIPT" | tail -n 1); JOB_ID="${JOB_ID%%;*}"
mkdir -p "dsi-slurm-artifacts/$JOB_ID"
printf '{"job_id":"%s","script":"%s","description":"%s","submitted_at_utc":"%s"}\n' "$JOB_ID" "$SCRIPT" "$DESC" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "dsi-slurm-artifacts/$JOB_ID/submit.json"
scontrol release "$JOB_ID"
echo "$JOB_ID"
