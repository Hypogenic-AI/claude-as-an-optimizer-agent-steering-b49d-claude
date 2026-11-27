#!/bin/bash
#SBATCH --job-name=post
#SBATCH --partition=general
#SBATCH --qos=protected
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:50:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err
# collect (manifest + validation analysis + figures) then reload-verify every manifest checkpoint
set -e
export TORCHDYNAMO_DISABLE=1
.venv/bin/python src/collect.py
.venv/bin/python src/verify_ckpts.py
