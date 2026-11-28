### G.1 Frozen agent design (v9 agent at commit b275b7e, used unchanged)
The agent was not tuned for the new tasks. `src/harness.py` and `src/run_arms.py` are imported as they are. All new code is
in `src/gen/` and only swaps the task adapter and the factual task strings.

| component | frozen setting (identical on every task) |
|---|---|
| Model / CLI | Claude Opus 5.5, `claude -p --output-format json --model claude-opus-5-5`, stateless calls, 240 s timeout |
| Prompt | `run_arms.SYSTEM` + `PROBE_HELP` / `FINAL_HELP` + `ANSWER`: practitioner framing, "a 'continue' at every decision reproduces the baseline", hypothesis-then-test instruction, short-horizon-bias caveat, full action/probe/race documentation |
| Information per decision | run state (compute used / remaining, optimizer, LR, base LR, wd, schedule, regularisation); provenance line ("recipe = best LR of a half-budget sweep, reused"); tuned static table; **offline pilot table** (pilot v2: 3 tuning seeds, mean ± sd, compound action at 5 %); per-epoch curve (train/val loss/acc, LR, grad norm); **generalisation-gap readout** (fixed train subset vs val, per epoch); per-layer weight norm / relative update / grad norm; actions applied so far; running-average status; checkpoint table; race budget line; **decision memory** (its own previous actions, rationale, probes and the val change since each) |
| Tools (probes, ≤ 3 per decision, all charged) | look-ahead ≤ 40 steps (any optimizer/LR/wd/regularisation, optionally from a checkpoint); `average_eval`; `averaging_eval`; paired branch race (H ∈ {1,2,3} epochs, ≤ 2 candidates, 15–75 % decisions, ≤ 2 per run, discard cap 10 % of budget, keep-best `adopt_race`) |
| Actions | continue, set_lr (base_lr / lr_scale / lr), set_wd, set_schedule (shape, end_frac), switch_optimizer, rollback, branch, average, set_averaging (EMA / SWA), set_regularization (cutout, label smoothing, + compound base_lr / wd), stop, adopt_race; final: current / ckN / checkpoint average / running average |
| Cadence | decisions at 5, 15, 30, 45, 60, 75, 90 % of the budget + final selection; one round of probes then a decision |
| Compute accounting | budget in training examples (forward+backward), including probes, discarded race branches and BN recomputation; LR schedule compressed after discarded compute so it still ends at the budget |
| Start | recipe transferred from a shorter budget: AdamW at the LR that was best at half the budget |

Task-specific factual substitutions (asserted verbatim; full list in `results/generalization/<task>/tuning/meta.json`):
- task name;
- steps per race branch;
- augmentation and test-time-view description (SVHN: no flips);
- the size of the output layer;
- half-budget length in the provenance line.

GSM8K additionally gets:
- batch size and "epoch" unit;
- BatchNorm statements (no BatchNorm, so recomputation costs 0);
- "cutout not applicable";
- the label-smoothing default;
- the exact-match evaluation description;
- the optimizer list (adamw|lion);
- the numbers in the compound-action syntax example, which were CIFAR-scale (base_lr 0.008).
