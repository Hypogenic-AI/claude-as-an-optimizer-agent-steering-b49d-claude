#!/bin/bash
#SBATCH --job-name=regpilot7
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# v7 regularisation pilot: tuning seed 1000, VALIDATION split only (test.pt never loaded), 9 configs ~45 s each.
# --constraint=a100: same GPU type as every v5-v7 job. --qos=protected: single short job, avoids preemption (T15).
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
.venv/bin/python src/run_arms.py reg_pilot
test -f results/tuning/reg_pilot.json
