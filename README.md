# Claude as an Optimizer Agent: Steering Training from Dynamics and Checkpoints

This project tests whether Claude (Opus 5.5 via `claude -p`), placed inside a segmented CIFAR-10 training loop, can steer
training better than tuned static optimizers at equal total compute. It sees curves, per-layer statistics and checkpoints,
and can switch optimizers, change LR/WD/schedule, roll back or branch, average checkpoints, stop, and run probes.
Full details are in [REPORT.md](REPORT.md).

## Key findings (5k validation split; test accuracy is measured by the external scorer). This is the v2 run, with all checkpoints regenerated.
- **Tuned start (10 paired seeds, 6 decision points):** Claude chose `continue` at all 70 decisions and requested no
  probes, even with a prompt asking it to test hypotheses. Its final models are identical to the frozen-agent and
  static-AdamW runs, and tied with static Muon (−0.01 pp, CI ±0.2). It did not beat the tuned static optimizers.
- On the tuned start, random actions hurt (−3.0 pp), and the rule-based and best-val controllers gave ±0. There was
  little headroom.
- **Default AdamW start (lr 1e-3, 5 seeds):** Claude raised the LR in 5/5 seeds and finished +0.98 pp over the frozen
  harness (p = 0.003), matching tuned static AdamW/Muon without a tuning sweep for that run.
- **SGD-lr-too-low start:**
  - v1, which used no probes: Claude switched to Muon and gained +3.5 pp.
  - v2: short look-ahead probes showed transient collapses after a switch, so Claude rejected switching. It gained only
    +0.37 pp (n.s.), and probes spent about 25% of the budget. Short look-ahead probes are biased against optimizer switches.
- LLM post-training was not run (1 h limit).

## Reproduce (DSI Slurm)
```bash
uv venv .venv && uv sync
sbatch --chdir=$PWD scripts/slurm/tune.sbatch            # LR sweeps -> results/tuning/tune_*.json
.venv/bin/python src/run_arms.py tune_merge              # -> results/tuning/tuned.json
sbatch --chdir=$PWD scripts/slurm/seeds.sbatch           # 10 arms x 10 seeds -> results/ckpt, runs, agent_logs
sbatch --chdir=$PWD scripts/slurm/misspec.sbatch         # D2a SGD lr 0.02 start -> results/misspec
sbatch --chdir=$PWD scripts/slurm/misspec_adamw_default.sbatch   # D2b -> results/misspec_adamw_default
.venv/bin/python src/collect.py                          # manifest + results/analysis.json + figures/
sbatch --chdir=$PWD scripts/slurm/verify.sbatch          # reload all checkpoints (CUDA + CPU)
```
Requires a logged-in Claude Code CLI on the compute nodes. Set `CLAUDE_BIN` and `CLAUDE_MODEL` to override.

## Layout
- `src/cifar_model.py`: shared model, plus `build_model` / `predict_logits` (scorer interface).
- `src/harness.py`: compute-accounted segmented trainer, AdamW/SGD/Lion/Muon, and actions (rollback, average, probes).
- `src/run_arms.py`: tuning, all arms, and the Claude controller (prompt, parse, log).
- `src/collect.py`, `src/verify_ckpts.py`: manifest, analysis and checkpoint sanity check.
- `results/`, `figures/`, `planning.md`, `dsi-slurm-artifacts/`.
