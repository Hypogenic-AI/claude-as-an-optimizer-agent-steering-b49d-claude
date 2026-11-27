#!/bin/bash
#SBATCH --job-name=smoke6
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# v6 smoke on tuning seed 1000 into results/smoke_v6/ (kept v5 tuned table). --constraint=a100: same GPU type as v5/v6 runs.
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
RESULTS_DIR=results/smoke_v6 .venv/bin/python src/run_arms.py seed 1000 claude_agent &
P=$!
.venv/bin/python scripts/smoke/smoke_v6.py checks
wait $P
.venv/bin/python scripts/smoke/smoke_v6.py claude
