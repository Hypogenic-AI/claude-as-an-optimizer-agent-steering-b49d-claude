#!/bin/bash
#SBATCH --job-name=gen
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=h001
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
# Generalization study: runs line $SLURM_ARRAY_TASK_ID (0-based) of the command list $CMDS (one command per line).
# One GPU per task. Untyped GPU request (accuracy under a fixed example budget; paired arms of a seed share one job/GPU).
# --exclude=h001: the Claude CLI returned empty responses on h001 in an earlier iteration (whiteboard T29).
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
hostname
export TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
test -x "${CLAUDE_BIN:-/home/chenhao/.local/bin/claude}" || { echo "claude CLI not reachable on $(hostname)"; exit 127; }
CMD=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$CMDS")
echo "CMD: $CMD"
eval "$CMD"
