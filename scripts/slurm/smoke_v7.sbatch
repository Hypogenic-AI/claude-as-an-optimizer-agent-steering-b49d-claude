#!/bin/bash
#SBATCH --job-name=smoke7
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# v7 smoke on tuning seed 1000 into results/smoke_v7/ (needs results/tuning/reg_pilot.json). --constraint=a100: same GPU
# type as v5-v7 runs. --qos=protected: single short job, no preemption (T15).
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
RESULTS_DIR=results/smoke_v7 .venv/bin/python src/run_arms.py seed 1000 claude_agent &
P=$!
.venv/bin/python scripts/smoke/smoke_v7.py checks
wait $P
.venv/bin/python scripts/smoke/smoke_v7.py claude
