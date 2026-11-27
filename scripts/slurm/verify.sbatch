#!/bin/bash
#SBATCH --job-name=verify
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
export TORCHDYNAMO_DISABLE=1
.venv/bin/python src/verify_ckpts.py
