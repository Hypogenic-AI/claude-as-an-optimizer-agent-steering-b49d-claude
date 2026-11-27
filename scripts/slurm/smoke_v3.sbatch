#!/bin/bash
#SBATCH --job-name=smoke3
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# v3 smoke: averaging checks + one Claude run on tuning seed 1000 into a scratch dir + diagnostic arms on seed 1000
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
RESULTS_DIR=results/smoke_v3 .venv/bin/python src/run_arms.py seed 1000 claude_agent &
P=$!
.venv/bin/python scripts/smoke/smoke_v3.py
DIAG_DIR=results/smoke_v3/diagnostics .venv/bin/python src/run_arms.py diag 1000
RESULTS_DIR=results/smoke_v3 .venv/bin/python src/run_arms.py seed 1000 frozen_agent,static_adamw
wait $P
