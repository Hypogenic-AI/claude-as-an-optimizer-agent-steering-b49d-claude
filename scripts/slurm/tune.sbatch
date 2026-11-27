#!/bin/bash
#SBATCH --job-name=tune
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-3
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
FAMS=(adamw sgd_momentum lion muon)
export TORCHDYNAMO_DISABLE=1
.venv/bin/python src/run_arms.py tune ${FAMS[$SLURM_ARRAY_TASK_ID]}
