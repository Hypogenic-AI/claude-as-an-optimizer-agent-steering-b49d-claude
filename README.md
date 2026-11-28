# Claude as an Optimizer Agent: Steering Training from Dynamics and Checkpoints

This project tests whether Claude (Opus 5.5 via `claude -p`), placed inside a segmented CIFAR-10 training loop, can steer
training better than tuned static optimizers at equal total compute. It sees curves, per-layer statistics and checkpoints,
and can switch optimizers, change LR/WD/schedule, roll back or branch, average checkpoints, stop, and run probes.
Full details are in [REPORT.md](REPORT.md).

## Generalization study (frozen v9 agent; test scores; REPORT.md §G)

| task | seeds | claude − best tuned static (pp, 95% CI) | claude − frozen (pp, 95% CI) | non-default frac. |
|---|---|---|---|---|
| CIFAR-10 (main study) | 10 | +0.40 [+0.25, +0.55] | +0.48 [+0.36, +0.61] | 0.31 |
| CIFAR-100 | 10 | +0.03 [−0.36, +0.42] | +1.73 [+1.45, +2.00] | 0.31 |
| SVHN | 10 | +0.31 [+0.24, +0.38] | +0.38 [+0.34, +0.43] | 0.34 |
| GSM8K SFT (Qwen2.5-0.5B base; base model already 34.1%) | 5 | −0.03 [−1.33, +1.26] | +1.56 [+0.00, +3.12] | 0.43 |
| 4×4-digit multiplication SFT (base 0.4% → ~89%) | 5 | −0.06 [−1.91, +1.79] | −0.02 [−1.80, +1.76] | 0.25 |

Code: `src/gen/` (`vision.py`, `sft.py` with `SFT_TASK=gsm8k|arith`, `analyze.py`). Jobs: `scripts/slurm/gen/array.sbatch`
with the command lists `scripts/slurm/gen/*.txt`. Data: `scripts/gen/get_gen_data.py`. Outputs: `results/generalization/`.

## Key findings (5k validation split; test accuracy is measured by the external scorer). This is the v9 run, with all checkpoints regenerated.
- **v9 adds one TOOL to v8: a charged, paired, multi-epoch branch race with keep-best adoption** (`{"probe":"race",...}` then `adopt_race`; ≤135k discarded per run; the remaining schedule is compressed so the LR still ends at 0 at the budget). With no race the harness is bit-identical to v8 (100/100 non-Claude values match).
- **Result: pre-registered negative outcome (a).** Claude never raced (0/30 runs). It weighed the race in all 50 available decisions and declined, because the pilot had already settled the open questions within noise. Its runs are otherwise identical to v8: `claude_agent` 93.86 val, +0.63 [0.48, 0.78] vs frozen, +0.70 vs `static_adamw`, +0.03 vs `scripted_pilot_best`. The new cost control `scripted_pilot_best_short` (90k discarded) is −0.05 pp vs `scripted_pilot_best`. See REPORT.md §5.v9.

Previous (v8) findings:
- **v8 changes two things in v7.**
  - The pilot table becomes a **3-seed pilot covering combinations** (11 configs, mean ± sd).
  - The prompt documents **compound actions**: LR, wd and regularisation in one decision.
  - Every non-Claude arm except `random_controller` is bit-identical to v7.
- **Claude applies the pilot argmax at the first decision.** That is `set_regularization` cutout 16, ls 0.2,
  base_lr 0.008 at 5%, in **10/10 seeds** (v7: cutout 8 at 15%).
- **Validation results.** 93.87:
  - **+0.63 pp vs frozen** [0.48, 0.78];
  - **+0.70 vs `static_adamw`** [0.53, 0.87], 10/10;
  - +0.12 [0.01, 0.23] paired over v7 Claude;
  - non-default fraction 0.31.
- **The gain comes from the information.** The scripted rule "pilot argmax at 5%" (`scripted_pilot_best`) reaches 93.84.
  Claude is only +0.03 above it, from its EMA final.
- **v7 adds one piece of information to v6.** It is a pre-computed, validation-only **regularisation pilot table**
  (tuning seed 1000, 9 configs of cutout / label smoothing / timing, full 30-epoch horizon). It is shown neutrally in
  every Claude prompt. Actions, tools, start, budget and cadence are unchanged, and every non-Claude arm is
  bit-identical to v6.
- **Claude now uses the lever.** It set cutout 8 at the 15% decision in **10/10 seeds** (v6: 3/10, at 45–60%), after the
  5% LR repair.
- **Validation results.** 93.75: **+0.51 pp vs frozen** [0.33, 0.70] and **+0.58 vs `static_adamw`** [0.41, 0.75],
  10/10. It is +0.09 [−0.11, 0.28] vs the scripted cutout rule, so the v6 decision gap is closed. Non-default fraction
  0.54.
- **Caveat.** As with the LR table in v5, this is Claude applying offline tuning evidence. Static arms were not tuned
  over cutout.
- **v6 adds one agent action and one readout to v5.** The action is `set_regularization` (cutout 0–16 px, label
  smoothing 0–0.3, free). The readout is a free per-epoch train-subset vs validation gap. Everything else is as in v5.
- **Claude's result.** It reaches 93.43: **+0.20 pp vs frozen** [0.04, 0.35] and +0.26 vs `static_adamw` [0.00, 0.53].
  Its non-default fraction is 0.375.
- **Claude barely used the lever.** It applied cutout 8 in only 3/10 seeds, at 45–60%, and never changed label
  smoothing. `claude_agent_no_ckpt` used it in 6/10 seeds.
- **The lever itself is strong.** The scripted control "LR repair + cutout 8 from 5%" scores **+0.43 vs frozen (10/10)**
  and +0.31 over the LR repair alone. Claude is −0.23 pp below that rule, so the remaining gap is in the decision, not
  the tool.
- **Refuted premise.** The train/val gap does not widen late in the run. It peaks mid-run, while train accuracy
  saturates near 100%.
- **v5 setup.** The budget is 30 epochs (1.35M examples/run), with 4-view TTA and 8 decisions per run (5/15/30/45/60/75/90%
  + final). `frozen_agent` and all controller arms start from a **transferred recipe**: AdamW 4e-3, tuned at 15 epochs
  and reused at 30. The `static_*` arms are tuned at 30 epochs (AdamW 8e-3 is best).
- **What Claude did.** It applied `set_lr base_lr=0.008` at the 5% decision in **10/10 seeds** without probing, then
  enabled an EMA. Its non-default fraction is 0.31.
- **Validation gains.** **+0.14 pp vs frozen** [0.02, 0.27] and +0.21 pp vs the best static arm (`static_adamw`)
  [0.00, 0.42]. Most of the gain comes from the main line, which is noisy (sd 0.3 pp per seed).
- **Unscored diagnostic.** From the tuned 8e-3 start, Claude never changed the LR and gained only +0.07 pp, from the
  averaging final.
- v4 (rejected; tuned 30-epoch start, 6-view TTA): +0.05 pp vs frozen on validation. Its 6-view TTA made the scorer time out.
- **v3, tuned start, new in-run weight-averaging lever (`set_averaging` EMA/SWA, `averaging_eval` probe, final averaging):**
  - Claude enabled an EMA in 10/10 seeds and returned it in 9/10, for a non-default fraction of 0.27 (v2: 0).
  - The lever is worth very little on this decay-to-zero recipe: +0.03 pp vs frozen (n.s.), −0.05 pp vs static Muon.
  - The best fixed averaging rule (diagnostic) gets +0.04 pp. BN recompute after averaging hurts, so a free
    averaged-BN final was added.
- **v2, tuned start (10 paired seeds, 6 decision points):** Claude chose `continue` at all 70 decisions and requested no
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
sbatch --chdir=$PWD scripts/slurm/tune_merge.sbatch      # -> results/tuning/tuned.json
sbatch --chdir=$PWD --qos=protected scripts/slurm/reg_pilot.sbatch  # v7 regularisation pilot (seed 1000, val) -> results/tuning/reg_pilot.json
sbatch --chdir=$PWD --qos=protected scripts/slurm/smoke_v7.sbatch   # v7 smoke checks (seed 1000) -> results/smoke_v7
sbatch --chdir=$PWD scripts/slurm/reg_pilot_v2.sbatch    # v8 pilot v2: 11 configs x tuning seeds 1000-1002 (array, val) -> results/tuning/reg_pilot_v2.json
sbatch --chdir=$PWD --qos=protected scripts/slurm/smoke_v8.sbatch   # v8 smoke checks (seed 1000) -> results/smoke_v8
sbatch --chdir=$PWD scripts/slurm/smoke_v9.sbatch   # v9 smoke: race tool checks + Claude run (seed 1000) -> results/smoke_v9
sbatch --chdir=$PWD scripts/slurm/seeds.sbatch           # 10 arms x 10 seeds (+ scripted_table_lr, frozen_cutout_diag, scripted_pilot_best, claude_tuned_start diagnostics) -> results/ckpt, runs, agent_logs, diagnostics
sbatch --chdir=$PWD scripts/slurm/misspec.sbatch         # D2a SGD lr 0.02 start -> results/misspec
sbatch --chdir=$PWD scripts/slurm/misspec_adamw_default.sbatch   # D2b -> results/misspec_adamw_default
sbatch --chdir=$PWD scripts/slurm/post.sbatch            # collect.py (manifest, analysis, figures) + verify_ckpts.py
sbatch --chdir=$PWD scripts/slurm/verify.sbatch          # reload all checkpoints (CUDA + CPU)
sbatch --chdir=$PWD scripts/slurm/verify_cpu.sbatch      # CPU-only reload, 4 shards
```
Requires a logged-in Claude Code CLI on the compute nodes. Set `CLAUDE_BIN` and `CLAUDE_MODEL` to override.

## Layout
- `src/cifar_model.py`: shared model, plus `build_model` / `predict_logits` (scorer interface).
- `src/harness.py`: compute-accounted segmented trainer, AdamW/SGD/Lion/Muon, and actions (rollback, average, probes).
- `src/run_arms.py`: tuning, all arms, and the Claude controller (prompt, parse, log).
- `src/collect.py`, `src/verify_ckpts.py`: manifest, analysis and checkpoint sanity check.
- `results/`, `figures/`, `planning.md`, `dsi-slurm-artifacts/`.
