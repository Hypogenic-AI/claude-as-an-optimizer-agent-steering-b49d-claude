#!/bin/bash
#SBATCH --job-name=msdef
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --array=0-4
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
export MISSPEC_START=adamw_default
.venv/bin/python src/run_arms.py misspec $SLURM_ARRAY_TASK_ID claude &
.venv/bin/python src/run_arms.py misspec $SLURM_ARRAY_TASK_ID base
wait
