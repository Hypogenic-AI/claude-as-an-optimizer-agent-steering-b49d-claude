# Claude as an Optimizer Agent: Steering Training from Dynamics and Checkpoints

This project tests whether Claude (Opus 5.5 via `claude -p`), placed inside a segmented CIFAR-10 training loop, can steer
training better than tuned static optimizers at equal total compute. It sees curves, per-layer statistics and checkpoints,
and can switch optimizers, change LR/WD/schedule, roll back or branch, average checkpoints, stop, and run probes.
Full details are in [REPORT.md](REPORT.md).

## Key findings (5k validation split; test accuracy is measured by the external scorer)
- **Tuned start (10 paired seeds):** Claude chose `continue` at all 50 decision points and requested no probes. Its final
  models are identical to the frozen-agent and static-AdamW runs, and on par with static Muon (−0.01 pp, CI ±0.2). It
  does not beat the tuned static recipes.
- Random interventions in the same action space hurt (−1.0 pp on average). The rule-based controller never triggered. On a
  tuned recipe there is little headroom, and Claude's abstention was well-reasoned.
- **Mis-specified start (SGD lr 10× too low, 5 seeds):** Claude intervened in 5/5 seeds (switched to Muon). In one seed it
  rolled back and branched after its own LR change caused a crash. It finished +3.5 pp over the frozen and rule-based
  controllers, matching the tuned static recipes.
- Cost per decision is about 7 s and about 25k tokens. The LLM post-training stage was not run (time limit).

## Reproduce (DSI Slurm)
```bash
uv venv .venv && uv sync          # torch, scipy, matplotlib
sbatch --chdir=$PWD scripts/slurm/tune.sbatch        # LR sweeps -> results/tuning/tune_*.json
# merge into results/tuning/tuned.json (best LR per family; see REPORT.md), then:
sbatch --chdir=$PWD scripts/slurm/seeds.sbatch       # 10 arms x 10 seeds -> results/ckpt, results/runs, results/agent_logs
sbatch --chdir=$PWD scripts/slurm/misspec.sbatch     # mis-specified-start experiment -> results/misspec
.venv/bin/python src/collect.py                      # manifest results/cifar10_runs.json + results/analysis.json + figures/
```
Requires a logged-in Claude Code CLI on the compute nodes. Set `CLAUDE_BIN` and `CLAUDE_MODEL` to override.

## Layout
- `src/cifar_model.py`: shared model, plus `build_model` / `predict_logits` (scorer interface).
- `src/harness.py`: compute-accounted segmented trainer, AdamW/SGD/Lion/Muon, and actions (rollback, average, probes).
- `src/run_arms.py`: tuning, all arms, and the Claude controller (prompt, parse, log).
- `src/collect.py`, `src/verify_ckpts.py`: manifest, analysis and checkpoint sanity check.
- `results/`, `figures/`, `planning.md`, `dsi-slurm-artifacts/`.
