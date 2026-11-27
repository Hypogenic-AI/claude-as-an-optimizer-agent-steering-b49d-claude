#!/bin/bash
#SBATCH --job-name=vcpu
#SBATCH --partition=general
#SBATCH --cpus-per-task=6
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-3
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
# CPU-only reload check of every manifest checkpoint, 4 shards (no GPU; scorer-style CPU inference with 4-view TTA).
# harness.load_data puts data on CUDA, so a GPU is still requested for loading only.
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
export TORCHDYNAMO_DISABLE=1
VERIFY_DEVS=cpu VERIFY_NSHARDS=4 VERIFY_SHARD=$SLURM_ARRAY_TASK_ID .venv/bin/python src/verify_ckpts.py
