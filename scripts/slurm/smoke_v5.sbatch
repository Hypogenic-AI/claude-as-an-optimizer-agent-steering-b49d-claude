#!/bin/bash
#SBATCH --job-name=smoke5
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# v5 smoke on tuning seed 1000 into results/smoke_v5/. Uses the archived v4 30-epoch tuned table for the Claude prompt so
# it can run alongside the v5 tuning sweep (the Claude run's start is the fixed transferred recipe AdamW 4e-3 either way).
# --constraint=a100: keep every v5 job on the same GPU type.
set -e
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
export TUNED_PATH=results/v4_previous/tuning/tuned.json
RESULTS_DIR=results/smoke_v5 .venv/bin/python src/run_arms.py seed 1000 claude_agent &
P=$!
.venv/bin/python scripts/smoke/smoke_v5.py checks
wait $P
.venv/bin/python scripts/smoke/smoke_v5.py memory
