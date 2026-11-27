#!/bin/bash
#SBATCH --job-name=arms
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --array=0-9
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
# Claude arms are the slowest: run them in a second process concurrently with the non-LLM arms.
.venv/bin/python src/run_arms.py seed $SLURM_ARRAY_TASK_ID claude_agent,claude_agent_no_ckpt &
.venv/bin/python src/run_arms.py seed $SLURM_ARRAY_TASK_ID static_adamw,static_sgd_momentum,static_lion,static_muon,frozen_agent,best_val_checkpoint,rule_based,random_controller
# v3 diagnostic arms (frozen + fixed averaging rule), NOT in the scored manifest -> results/diagnostics/
.venv/bin/python src/run_arms.py diag $SLURM_ARRAY_TASK_ID
wait
