#!/bin/bash
#SBATCH --job-name=tmerge
#SBATCH --partition=general
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# merge per-family sweeps -> results/tuning/tuned.json (best LR per family on validation, tuning seed 1000)
set -e
.venv/bin/python src/run_arms.py tune_merge
cat results/tuning/tuned.json | head -50
