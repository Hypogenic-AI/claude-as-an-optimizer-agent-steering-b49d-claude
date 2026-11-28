#!/bin/bash
#SBATCH --job-name=arms9
#SBATCH --partition=general
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --cpus-per-task=6
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --array=0-9
#SBATCH --output=dsi-slurm-artifacts/%A/slurm_%A_%a.out
#SBATCH --error=dsi-slurm-artifacts/%A/slurm_%A_%a.err
# v9 main array (branch race tool; needs results/tuning/reg_pilot_v2.json for the Claude arms): all scored arms on seed $SLURM_ARRAY_TASK_ID + unscored diagnostics (scripted_table_lr, frozen_cutout_diag, scripted_pilot_best,
# claude_tuned_start). --constraint=a100: same GPU type for every v5-v8 job. Stays on general (T15).
nvidia-smi --query-gpu=name,memory.total --format=csv
export TORCHDYNAMO_DISABLE=1
S=$SLURM_ARRAY_TASK_ID
# Claude arms are latency-bound (claude -p calls): one process each, concurrently with the non-LLM arms.
.venv/bin/python src/run_arms.py seed $S claude_agent & P1=$!
.venv/bin/python src/run_arms.py seed $S claude_agent_no_ckpt & P2=$!
# optional UNSCORED diagnostic: Claude from the tuned 30-epoch optimum -> results/diagnostics/ (not in the manifest)
.venv/bin/python src/run_arms.py seed $S claude_tuned_start & P3=$!
# diagnostics scripted_table_lr + frozen_cutout_diag + scripted_pilot_best + v9 scripted_pilot_best_short (NOT in the scored manifest) -> results/diagnostics/
.venv/bin/python src/run_arms.py diag $S & P4=$!
set -e
.venv/bin/python src/run_arms.py seed $S static_adamw,static_sgd_momentum,static_lion,static_muon,frozen_agent,best_val_checkpoint,rule_based,random_controller
wait $P1
wait $P2
wait $P4
wait $P3 || echo "claude_tuned_start diagnostic failed (unscored)"
