#!/bin/bash
#SBATCH --job-name=regpilot8
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --array=0-10
#SBATCH --requeue
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
# v8 pilot v2: config $SLURM_ARRAY_TASK_ID of PILOT_GRID_V2 (11 configs) on tuning seeds 1000, 1001, 1002; VALIDATION split
# only (test.pt never loaded); ~45 s per run. --constraint=a100: same GPU type as every v5-v8 job. Array -> general (T15);
# --requeue: a preempted task simply reruns its 3 deterministic runs. The last finishing task merges into reg_pilot_v2.json
# (the smoke job re-runs the merge as a separate step).
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
.venv/bin/python src/run_arms.py reg_pilot_v2 $SLURM_ARRAY_TASK_ID
