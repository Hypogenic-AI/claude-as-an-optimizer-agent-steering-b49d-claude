# Planning: Claude as an Optimizer Agent

## Motivation & Novelty Assessment

### Why This Research Matters
Optimizer, LR schedule and stopping are fixed before training, while experienced practitioners steer runs by watching curves
(lower LR on plateau, roll back after spikes, switch optimizers, average checkpoints). If a general LLM agent can play this
role at equal compute, it would make the expert's in-run judgement automatic. If it can't, it is useful to know why.

### Gap in Existing Work
(literature_review.md) Interactive Training v1/v2 use a narrow action set and no equal-compute comparison. LLMZero (Claude +
checkpoint-resume search, GRPO) has single seeds and small gains. AgentHPOBench and classical-HPO studies show LLM HPO rarely
beats tuned baselines, and that a tuned airbench recipe leaves only about 0–0.2 pp of headroom. No prior work tests
optimizer switching, rollback, branching and checkpoint averaging as in-run agent actions against *tuned* AdamW/SGD/Lion/Muon
at matched total compute, with paired seeds.

### Our Novel Contribution
A segmented, compute-accounted CIFAR-10 harness in which Claude (`claude -p`, the same path NeuriCo uses) makes every
in-run decision. It has a full action space, budgeted probes and checkpoint access, and is compared on paired seeds with
tuned static optimizers, a frozen-agent ablation, rule-based and random controllers with the same action space,
best-val checkpoint selection, and a no-checkpoint-access agent ablation.

### Experiment Justification
- Exp 0 (tuning sweep): static baselines must be tuned on validation at the same budget. Otherwise any "gain" is just tuning.
- Exp 1 (main, 10 paired seeds): tests the hypothesis directly. Claude starts from the best tuned static recipe, and must
  improve on it with its own decisions. Frozen-agent isolates the effect of the decisions. Rule-based and random controllers
  show whether an LLM is needed at all.
- Exp 2 (mis-specified start, D2): the tuned recipe leaves little headroom, so Exp 1 may show an agent that rationally does
  nothing. Exp 2 starts from a clearly bad recipe (SGD lr 10× too low) to test whether Claude intervenes and recovers when
  there *is* something to fix.
- Exp 3 (LLM post-training, D3): planned (Qwen2.5-0.5B-Instruct), but given the 1-hour limit it is deferred, and this
  is documented.

## Research Question
At equal total training compute, does Claude steering a CIFAR-10 run (optimizer switch, LR/WD/schedule changes, rollback,
branch, averaging, stop, probes) produce better final models than tuned static AdamW, SGD-momentum, Lion and Muon,
and than the same harness with its decisions frozen?

## Hypothesis Decomposition
- H1: claude_agent > best static arm (paired over seeds).
- H2: claude_agent > frozen_agent, i.e. the decisions themselves add value.
- H3: Claude takes non-default actions (not inert) and does better than random or rule-based actions in the same action space.
- H4 (D2): when started from a mis-specified recipe, Claude intervenes and closes much of the gap to the tuned recipes.

## Design
- Data: CIFAR-10 train.pt (50k), fixed split of 45k train / 5k val (split seed 12345). Test split is never touched by us.
- Model: airbench94-style CNN (patch whitening, 3 conv groups 64/256/256, BN, GELU), fp32 weights, bf16 autocast.
  Batch 500, label smoothing 0.2, flip and 2px translate augmentation.
- Budget: 675,000 training examples per run (15 epochs). Probes, branches and BN recomputation (5,000) are all charged.
- Static recipe: 0.5-epoch warmup, then linear decay to 0. LR grid of 4 values per family (seed 1000, val split).
- Decision points at 20/40/60/80% of the budget, plus a final model-selection decision. Up to 2 probes per decision
  (look-ahead ≤40 steps, or averaged-checkpoint eval), followed by a second Claude call with the probe results.
- Starting configuration for the agent, frozen, rule and random arms is the best tuned static recipe (AdamW lr 4e-3).
- Agent: `claude -p --output-format json --model claude-opus-5-5`, run in an empty temp cwd. The JSON decision is parsed;
  if parsing fails, the agent falls back to continue (logged).

## Baselines
static_{adamw,sgd_momentum,lion,muon} (tuned), frozen_agent, best_val_checkpoint, rule_based (rollback on >1pp val drop,
halve LR on val-loss plateau, final best-val selection), random_controller (uniform over the same actions),
claude_agent_no_ckpt.

## Metrics & Statistics
The scorer measures test accuracy. Our own analysis uses validation accuracy only: per-seed paired differences,
mean with t-based 95% CI, paired t-test, and win/tie/loss counts. We also record the non-default action fraction,
action types, latency, tokens and probe compute.

## Expected Outcomes
Literature suggests about 0–0.2 pp headroom over a tuned recipe, so H1/H2 are likely null. A null with an agent that is
non-inert and rational would be informative. H4 is the most likely to show a positive effect.

## Timeline (1 h total)
Setup and code 15 min · tuning 3 min · main array ~10 min · D2 array ~10 min (parallel) · analysis and docs 15 min.

## Potential Challenges / Ambiguities
- interface.md: the decision log for multi-round (probe) decisions joins the prompts and responses with a
  `=====ROUND=====` marker, so it stays one line per decision point. The final model-selection decision is logged as a
  decision point (action type continue, rollback or average).
- Claude latency and quota: there are 240 s timeouts, after which the agent falls back to continue.
- Muon's best LR is at the edge of the grid (0.2). This is noted as a limitation.

## Directions (from literature_review.md §8)
Kept: D1 (in-run steering vs tuned static, main), D2 (steering from a mis-specified recipe), D3 (LLM post-training; deferred
by the time limit). Pruned: D4 action-type ablation (partly covered by no_ckpt and random arms), D5 Centaur hybrid,
D6 cross-run LLM-HPO, D7 trained forecaster, D8 LLM pretraining (infeasible), D9 VeLO. The reasons are in literature_review.md.

## v2 re-run plan (second experiment_runner session, 2026-11-27 16:19 UTC)

The v1 artifacts were produced by an earlier session. Because scored checkpoints must come from the current run, every v1 checkpoint was deleted. v1 JSON logs were archived to `results/v1_previous/` for comparison only.

**v1 problem.** On the tuned start, Claude chose `continue` at 50/50 decisions and never requested a probe. Its reasons were sensible ("tuned recipe, probes not worth the compute"), but the agent was inert in effect, which is the failure mode the user warned about.

**v2 changes.** These are pre-registered before any v2 result was seen:
1. Six mid-run decision points (15/30/45/60/75/90% of budget) instead of four.
2. Probe budget of 3 per decision instead of 2.
3. The system prompt now makes explicit that `continue` everywhere *equals* the frozen baseline. It asks the agent to form a hypothesis and test it with same-length paired probes, warns about short-horizon bias, and explains how to reserve budget for a final average. It still says `continue` is correct if the evidence does not favour a change. The prompt does not force any action.
4. The Muon LR grid is extended to {0.05, 0.1, 0.2, 0.4}, because the v1 optimum sat at the grid edge.

Everything else is identical to v1: budget, harness, arms, seeds 0–9, and the D2 mis-specified start on seeds 0–4. LLM post-training (D3) stays out of scope for the 1 h limit.

## v3 re-run plan (AutoResearch attempt from node 44aa3bd, 2026-11-27; pre-registered before any v3 result)

**v2 problem.** On the tuned start Claude chose `continue` at 70/70 decisions with 0 probes. Its stated reason was that the
only levers (LR/WD/optimizer) can be tested only with ≤40-step probes that carry short-horizon bias, and checkpoint averaging
at 15% spacing is too coarse. On this start the action space contained no low-risk intervention that can be checked
from evidence.

**v3 change (one lever, harness only).** We add an in-run running average of the main-line weights:
- `set_averaging` action: EMA with decay 0.9–0.999, or tail-uniform SWA every k steps, or off. It can be combined with
  `end_frac` to reserve the 5,000 examples needed for BN recompute.
- `averaging_eval` probe: BN recomputed, charged 5,000. At the final decision its result is cached, so finalising does not
  pay twice.
- `{"final":"averaging"}` option.
- A free approximate running-average val acc in every report. It uses the averaged BN running stats, with no BN recompute,
  and is labelled as approximate.

The shadow average never touches the main-line weights, RNG or data stream. With averaging on and `final: current`, the
model is bit-identical to frozen (smoke-checked). Rollback, branch and average restart the shadow average from the new
weights. The prompt documents the semantics and costs neutrally and keeps "`continue` is right when evidence does not
favour a change". It does not tell the agent to use averaging.

Other arms:
- `random_controller` gets `set_averaging` in its action space (final may pick `averaging` when it is on).
- `rule_based` is unchanged.
- `claude_agent_no_ckpt` keeps averaging, since it is not checkpoint access. It is asked for a final decision only if
  averaging is on.
- `frozen_agent` is unchanged (never averages, final current).

**Diagnostic arms** (not scored, in `results/diagnostics/`): the frozen recipe plus a fixed rule that starts averaging and
returns `final: averaging`:
- EMA d=0.99 from 75%;
- SWA every 5 from 75%;
- EMA d=0.995 from 60%;
- EMA d=0.999 from 45%.
All reserve 5,000 examples for BN. These separate "the tool helps" from "Claude's decision helps", and measure the bias of
the free approximate diagnostic.

**Predictions.** If averaging helps on validation:
- Claude enables it at a mid or late decision and finalises on it, giving a non-default fraction of about 0.2–0.3;
- the gain vs frozen is about +0.1–0.4 pp;
- with linear decay to 0, the averaging benefit may be about 0, in which case the expected (and correct) behaviour is to
  decline and the scores stay flat.

**Unchanged:** budget 675k, batch 500, model, split 12345, seeds 0–9, LR grids, selection rule (tuning seed 1000),
decision fractions, MAX_PROBES=3, Claude model/command, starting recipe (AdamW 4e-3), frozen definition.

**Execution plan:**
1. Smoke job on seed 1000 into `results/smoke_v3/`.
2. Re-run `tune.sbatch`.
3. Run all scored arms for seeds 0–9 with fresh `results/ckpt/*.pt` (stale ones deleted first), plus the diagnostic arms
   in the same array.
4. Run collect, then verify.

D2 untuned-start re-runs are optional and not scored. They are skipped in v3, and the D2 numbers in the report remain v2.
v2 logs are archived to `results/v2_previous/`.

## v4 (rejected AutoResearch attempt, child f99c4fc) — summary for the record

v4 raised the budget to 30 epochs (1.35M examples), used 6-view TTA, re-tuned the static LRs at 30 epochs and added a
decision-memory block to the Claude prompt. The re-tuned AdamW optimum moved to 8e-3, which became the shared start, so
`frozen_agent` = best static arm. Claude's only remaining lever was the EMA-vs-current final pick (≈0 pp):
`gain_vs_frozen_agent_pp` fell to +0.0017. The 6-view TTA also tripled CPU inference cost, so the scorer timed out
before evaluating `static_muon` seeds 6–9 and all recommended arms. v4 JSON results are archived in `results/v4_previous/`.

## v5 re-run plan (AutoResearch attempt from node 09db76c, 2026-11-27; pre-registered before any v5 result)

**Why the start changes.** Across v1–v4, every controller arm started from the optimally tuned recipe at the run's own
budget. On that start no evidence-checkable lever (LR, WD, optimizer switch, rollback, checkpoint or in-run averaging)
was worth more than ≈0.05 pp, so `claude_agent − frozen_agent` measured ≈0 by construction. The realistic case where
in-run steering can matter is a recipe carried over from a shorter budget without re-tuning. v5 measures exactly that,
while the static arms stay fully tuned at the new budget, so `gain_vs_best_static_*` is still measured against the
strongest tuned baseline.

**v5 changes.**
1. *Shared recipe/inference (from v4, re-checked).* `BUDGET = 30·EPOCH = 1,350,000`; budget-derived prompt strings and
   reserves; extended tuning grids (edge-extension rule from v4); decision memory kept.
   `predict_logits` TTA is cut to **4 equal-weight views**: identity, hflip, identity shifted (−1,−1), hflip shifted
   (+1,+1) (1-px reflect padding; views run one at a time, so peak memory equals one view). Harness validation uses the
   same function. The smoke job times CPU inference of 10k images with `torch.set_num_threads(5)` for v3 flip-only, v4
   6-view and v5 4-view; the 4-view predictor must cost ≲2× flip-only, otherwise fall back to 3 views.
2. *Manifest order.* `results/cifar10_runs.json` lists all required arms first (`claude_agent`, `frozen_agent`,
   `static_adamw`, `static_sgd_momentum`, `static_lion`, `static_muon`; seeds 0–9 inside each arm), then the
   recommended arms. `collect.py` asserts this.
3. *Shared transferred start (main change).* AdamW lr **4e-3**, wd 0.05, 0.5-epoch warmup, linear decay to 0 over the
   30-epoch budget. This is exactly the v1–v3 recipe tuned at the 15-epoch budget (`results/v3_previous/tuning/tuned.json`),
   reused unchanged at 30 epochs. It is fixed in advance (`START_TRANSFERRED` in `src/run_arms.py`) and is not tuned on
   test or on evaluation seeds. Users: `frozen_agent` (every decision = continue), `claude_agent`,
   `claude_agent_no_ckpt`, `rule_based`, `random_controller`, `best_val_checkpoint`, and the `frozen_ema_diag` diagnostic.
   `static_*` arms are tuned at 30 epochs on seed 1000 (validation only), as in v4.
   Prompt: the baseline sentence and the report state the provenance neutrally — "the current recipe is the best LR from
   a 15-epoch sweep, reused at this 30-epoch budget; the static table below was tuned at this 30-epoch budget". The
   tuned-static table and "`continue` is the right call if the evidence does not favour a change" are kept. The prompt
   does not suggest any action.
4. *`set_lr` semantics (checked and fixed).* Before v5, `{"lr": X}` set the *current* LR to X with linear decay to 0 from
   now (not constant, but not a rescale of the planned schedule either), and `lr_scale` multiplied the current LR and reset
   t0 (equivalent to a rescale only after warmup with the linear shape). v5: `{"base_lr": X}` and `{"lr_scale": s}` rescale
   the *remaining planned schedule* (lr0 ×= X/base, warmup ramp, t0, shape, t_end unchanged), so from that point on the
   LR is exactly what the planned schedule with peak X would give. `{"lr": X}` keeps its documented "current LR := X"
   meaning. All three forms are documented in the prompt; none sets a constant LR. The smoke job checks the rescale
   numerically (after warmup and inside warmup).
5. *One earlier decision point.* `DECISION_FRACS = [0.05, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90]` + final = 8 logged
   decisions per run, identical for every controller arm (frozen always continues).
6. *Optional unscored diagnostic* `claude_tuned_start`: Claude starting at the 30-epoch tuned optimum (best family's
   tuned LR; expected AdamW 8e-3), frozen twin = `static_<best family>`, seeds 0–9, written to `results/diagnostics/`
   (not in the manifest).

**Hypotheses and predictions (validation; scorer measures test).**
- H5a: frozen (4e-3 for 30 epochs) sits ≈0.2 pp below the 30-epoch optimum. Claude, seeing the provenance and the
  30-epoch tuned table, raises the LR toward ≈8e-3 at the 5% or 15% decision (as in v2 D2b, where it repaired the LR in
  5/5 seeds), plus the averaging final → `claude − frozen` ≈ +0.1 to +0.25 pp.
- H5b: after the LR repair Claude's trajectory is close to `static_adamw` (8e-3), so `claude − best static` ≈ −0.10 to 0
  pp with a tighter CI (10 seeds actually scored).
- H5c: non-default fraction ≈ 0.25–0.4 (≥ 0.2).
- Main risk: Claude raises the LR only partway (≈6e-3) or waits until 15%; the gain vs frozen would then be smaller
  but still positive. If Claude does not repair the LR at all, that is reported as a negative result.

**Unchanged.** Model (`build_model`), 45k/5k split (seed 12345), seeds 0–9 and arm set, Claude command
(`claude -p --output-format json --model claude-opus-5-5`), `MAX_PROBES = 3`, 40-step probe cap, v3 averaging lever with
the free averaged-BN final, compute charging of probes/branches/BN recompute, agent-log schema and `is_default` semantics,
static tuning protocol (seed 1000, validation only, same per-run budget). `test.pt` is never loaded.

**Execution (DSI Slurm, `--constraint=a100` on every GPU job).**
1. Archive v3 results to `results/v3_previous/` (done) and v4 JSONs to `results/v4_previous/`.
2. `smoke_v5` (seed 1000 → `results/smoke_v5/`) in parallel with the v5 tuning sweep (4-view validation numbers differ from
   v4, so tuning is re-run).
3. `tune_merge`; then delete stale `results/ckpt/*.pt`, agent logs, run records and diagnostics; then the main array
   (seeds 0–9: all scored arms + `frozen_ema_diag` + `claude_tuned_start`).
4. `post` (collect + verify): 100/100 checkpoints reload on CUDA and CPU, `compute_budget_per_run = 1,350,000`,
   required arms first in the manifest.

## v6 pre-registered (AutoResearch attempt from node e1687d5, 2026-11-27; written before any v6 result)

**Why.** v5 left `agent_test_accuracy` (0.9383) as the only unmet property. Claude's only main-line action in v5 was
`set_lr base_lr 0.008` at 5%, followed by an EMA final (worth ≤0.05 pp; T3/T9). The action space has no lever that
targets generalisation. The airbench-style recipe was designed for about 10–15 epochs and runs here for 30, so that is
where the remaining headroom most plausibly is. T10 rules out shared-recipe and inference upgrades, so the change is a
new agent ACTION plus a free INFORMATION readout (T4 axes "actions" + "information").

**Changes (harness + prompt only).**
1. `set_regularization` action, `{"type":"set_regularization","cutout":0|4|8|12|16,"label_smoothing":0.0–0.3}`:
   - either key is optional, it applies from the next main-line step, and it costs 0 compute;
   - the setting persists across rollback/branch;
   - cutout is one square per image, centre uniform, clipped at the border, applied to the normalised batch after
     flip/translate and zero-filled (= dataset-mean pixel);
   - cutout draws only from a separate generator seeded `seed*100003+777`, so the data-order/flip/translate stream is
     byte-identical with or without cutout;
   - defaults (cutout 0, ls 0.2) reproduce v5 bit-for-bit (smoke-checked);
   - look-ahead probes accept optional `cutout` / `label_smoothing` and inherit the main line's setting otherwise
     (40-step cap and charging unchanged).
2. Free generalisation-gap readout in every report: train-subset accuracy and plain-CE loss per epoch on a fixed 5k
   subset of the 45k training images (no augmentation, 4-view predictor, not charged), next to val acc/loss and the
   gap. The same numbers are logged in every run's history.
3. The prompt documents the action neutrally: semantics, 0 cost, current values, and "effect builds up over many
   epochs, so a ≤40-step look-ahead cannot measure it". There is no value recommendation and no instruction to use it.
   "`continue` is right when the evidence does not favour a change", the provenance line, the tuned table and the
   decision memory are all kept.
4. `random_controller` samples `set_regularization` (random cutout from the allowed set and/or ls ∈ {0, .1, .2, .3}).
   `rule_based` and `frozen_agent` are unchanged, and `is_default` semantics are unchanged.
5. Unscored diagnostics (`results/diagnostics/`, not in the manifest), seeds 0–9:
   - `scripted_table_lr`: transferred start + `base_lr 0.008` at 5%, final current. This is the missing T14 control.
   - `frozen_cutout_diag`: the same LR repair + `cutout 8` both from 5%, final current. It separates "the tool helps"
     from "Claude's decision helps".
   - `claude_tuned_start` is kept as in v5, and `frozen_ema_diag` is dropped.

**Hypothesis.** At 30 epochs the recipe overfits: the train-subset/val gap widens over the second half of the run.
Shown the gap readout and the lever, Claude raises regularisation at an early or mid decision (cutout 8–12, and/or
keeps or raises ls), and possibly lowers ls late.

**Predictions** (validation, n = 10 paired seeds):
- `claude − scripted_table_lr` = +0.1 to +0.3 pp;
- `claude − frozen` = +0.25 to +0.45 pp;
- non-default fraction ≥ 0.35.

Negative outcomes are reported as such: Claude declines the lever, or uses it and it hurts (`frozen_cutout_diag` vs
`scripted_table_lr` measures whether cutout 8 helps at all).

**Unchanged.**
- Budget 1,350,000, batch 500, `build_model`, `predict_logits` (4-view TTA), the 45k/5k split (12345), seeds 0–9.
- Arm set, `START_TRANSFERRED` (AdamW 4e-3), static tuning (`results/tuning/tuned.json` not re-run), frozen definition.
- `DECISION_FRACS`, `MAX_PROBES`, the 40-step cap, compute charging, the Claude command/model and the agent-log schema.
- `test.pt` is never loaded.

**Execution (DSI Slurm, `--constraint=a100`).**
1. v5 archived to `results/v5_previous/`.
2. `smoke_v6` (seed 1000 → `results/smoke_v6/`).
3. Delete stale ckpt/runs/agent_logs/diagnostics.
4. `seeds.sbatch` array 0–9.
5. `post` (collect + verify).

## v7 pre-registered (AutoResearch attempt from node 8e19f31, 2026-11-27; written before any v7 result)

**Why.** v6 left `agent_test_accuracy` (0.9384) 0.0016 short. The `set_regularization` lever is real: the scripted
"base_lr 8e-3 + cutout 8 from 5%" rule (`frozen_cutout_diag`) gave +0.43 pp val vs frozen in 10/10 seeds. Claude used
cutout in only 3/10 seeds, and only at 45–60%. Its stated reason was missing evidence ("gap is normal"; "≤40-step probes
can't measure it"). In v5 it applied the table LR at 5% in 10/10 seeds, because it was shown a full-horizon tuning table.
Hypothesis: Claude acts on slow levers when given offline full-horizon evidence.

**Single change (INFORMATION axis, T4).** A pre-computed, validation-only regularisation pilot table is shown in every
Claude arm's report. It plays the same role for cutout/label smoothing that the 30-epoch static LR table plays for LR.
- Pilot: tuning seed **1000** only, validation split only, 30-epoch budget, same harness/predictor. Every pilot run follows
  the trajectory Claude controls: transferred start (AdamW 4e-3) → `base_lr 8e-3` at the 5% decision → setting below
  → final `current`. Grid (9 runs): cutout ∈ {0,4,8,12,16} from 5% (ls 0.2); cutout 8 from 30% and from 60% (ls 0.2);
  cutout 8 from 5% with ls ∈ {0.1, 0.0}. Output `results/tuning/reg_pilot.json` (val acc, val loss, final train-subset
  gap). Like the static sweep it is offline tuning and not charged to any run.
- Prompt: a compact table "Regularisation pilot (tuning seed 1000, validation, this 30-epoch budget; trajectory = …)".
  It is stated neutrally as a single-seed pilot, with no recommendation and no instruction to act. Everything else is
  as in v6: "`continue` is right when the evidence does not favour a change", provenance, static table, decision
  memory, gap readout, action/probe semantics. For `claude_tuned_start` the pilot is labelled as run from the
  transferred-start trajectory.
- Action interface unchanged: one action `type` per decision. Extra fields such as `base_lr` on a `set_regularization`
  are honoured by the harness, as in v6, where `frozen_cutout_diag` used that. No multi-action support is added.

**Unchanged.** Budget 1,350,000; batch 500; `build_model`; `predict_logits` (4-view TTA); the 45k/5k split (12345);
seeds 0–9; the arm set and manifest order; `START_TRANSFERRED`; static tuning (`tuned.json` not re-run; static arms are
not tuned over cutout); `DECISION_FRACS`; `MAX_PROBES`; the 40-step cap; compute charging; the Claude command/model; the
agent-log schema; `is_default`. `frozen_agent`, `static_*`, `rule_based`, `random_controller` and `best_val_checkpoint`
are bit-identical to v6. `scripted_table_lr`, `frozen_cutout_diag` and `claude_tuned_start` remain unscored
diagnostics. `test.pt` is never loaded.

**Hypothesis.** With full-horizon offline evidence, Claude enables regularisation (cutout > 0) at the 5% or 15% decision
in ≥ 8/10 seeds (`claude_agent`).

**Predictions** (validation, n = 10 paired seeds):
- `claude − frozen_cutout_diag` ≈ −0.1 to 0 pp;
- `claude − frozen` ≈ +0.3 to +0.45 pp;
- non-default fraction ≥ 0.375.

**Negative outcomes are reported as such.** One case is that Claude still declines (cutout early in < 8/10 seeds). The
other is that it picks the pilot-optimal value and that value does not transfer to the eval seeds: claude below
`frozen_cutout_diag` by more than 0.1 pp despite early adoption.

**Execution (DSI Slurm, `--constraint=a100`; single jobs on `--qos=protected`, the array on `general`).**
1. Archive v6 to `results/v6_previous/`.
2. `reg_pilot` job.
3. `smoke_v7` on seed 1000 → `results/smoke_v7/`: the table is in the prompt, the defaults are bit-identical to frozen,
   and a Claude decision parses.
4. Delete stale ckpt/runs/agent_logs/diagnostics.
5. `seeds.sbatch` array 0–9.
6. `post`: 100/100 reloads, required arms first, `compute_used` ≤ 1,350,000.

## v8 pre-registered (AutoResearch attempt from node a49404a, 2026-11-27; written before any v8 result, incl. the pilot)

**Why.** v7 left `agent_test_accuracy` (0.93928) 0.0007 short. `gain_vs_best_static_ci_low_pp` (+0.022) only just
clears 0. In all 10 seeds Claude did the same thing: `set_lr base_lr 0.008` at 5%, then `set_regularization` cutout 8
(ls 0.0 in 7 seeds, 0.2 in 3) at 15%, then an EMA with an averaged-BN final. It chose cutout 8 rather than the pilot's
top value (16) because, it said, the single-seed pilot cannot rank the cutout > 0 settings. The pilot had no combinations
and no weight decay. With one action `type` per decision, the regularisation could only start at 15%. Four seeds also
reserved 5k examples with `end_frac` that they never used.

**Two changes (INFORMATION + ACTIONS, T4).**
1. INFORMATION: pilot v2 (`results/tuning/reg_pilot_v2.json`; v7 `reg_pilot.json` kept untouched). Tuning seeds
   **1000, 1001, 1002** (not eval seeds), validation only, offline, not charged. Trajectory: transferred start → ONE
   compound action at the 5% decision (`base_lr 8e-3` + setting) → final `current`. Grid (11 configs × 3 seeds = 33 runs):
   cutout ∈ {0, 8, 12, 16} × ls ∈ {0.0, 0.2} at wd 0.05; cutout 16, ls 0.0, wd ∈ {0.1, 0.2}; cutout 8, ls 0.2 applied at
   15% (v7 timing, reference). Cutout 20 is not in the harness's allowed set, so the set is left unchanged. The prompt
   shows mean ± sd and n = 3 per row, framed neutrally (no recommendation). The "continue is right when the evidence does
   not favour a change" sentence, provenance, static table, decision memory and gap readout are unchanged.
2. ACTIONS: compound actions are documented in the prompt. `Trainer.apply` already honours `base_lr`/`lr_scale`/`lr` and
   `wd` inside any action type, including `set_regularization` (`frozen_cutout_diag` relies on this). So `harness.py` is
   unchanged. Example in the prompt: `{"type":"set_regularization","cutout":16,"label_smoothing":0.0,"base_lr":0.008,"wd":0.1}`.
   `is_default` is unchanged (true only for the exact `{"type":"continue"}`), so a compound action counts as one
   non-default decision. One neutral factual sentence is added: an `end_frac` reserve is only useful with a
   `bn: recompute` final.

**Controls.** New unscored diagnostic `scripted_pilot_best` (results/diagnostics/, not in the manifest): transferred
start → one compound action at 5% = `base_lr 8e-3` + pilot-v2 argmax (by mean val acc, computed from the JSON) → final
`current`, seeds 0–9. It separates "the information helps" from "Claude's judgement helps". `scripted_table_lr`,
`frozen_cutout_diag` and `claude_tuned_start` are kept. `random_controller` may now add `wd` (×0.5 / ×2, the existing
`set_wd` range) to its `set_regularization` draws, so it is not bit-identical to v7. `frozen_agent`, `static_*`,
`rule_based` and `best_val_checkpoint` are bit-identical to v7.

**Unchanged.** Budget 1,350,000; batch 500; `build_model`; `predict_logits` (4-view TTA); the 45k/5k split (12345);
seeds 0–9; `START_TRANSFERRED`; `tuned.json`; `DECISION_FRACS`; `MAX_PROBES`; the 40-step cap; compute charging; the
Claude command/model; the agent-log schema; the arm set and manifest order. `test.pt` is never loaded.

**Hypothesis.** Claude's v7 choices were limited by noisy, narrow evidence, not by its judgement. Given a 3-seed pilot
with combinations and a way to apply the LR repair and the regularisation together, it will choose a stronger
regulariser, earlier.

**Predictions** (validation, n = 10 paired seeds, `claude_agent`):
- In ≥ 8/10 seeds, the regularisation is on by the 5% decision (one compound action), with cutout ≥ 12 or the pilot argmax.
- `claude − frozen` ≥ v7's +0.51 pp. Expected gain over v7 Claude: about +0.05 to +0.15 pp val.
- `claude − scripted_pilot_best` ≈ 0 to +0.1 pp (residual ≈ the EMA final).
- non-default fraction ≈ 0.45 (it falls from 0.54 because two decisions merge), and stays ≥ 0.2.
- Claude − `static_adamw` CI low rises above v7's.

**Negative outcomes are reported as such.**
- (a) Claude still picks cutout 8 / ls 0.2 at 15%: the information did not change behaviour.
- (b) The pilot-best config does not transfer: `scripted_pilot_best` ≤ `frozen_cutout_diag` on validation (10 seeds).
- (c) Claude adopts the pilot argmax, but `claude_agent` does not beat its v7 mean.

**Execution (DSI Slurm, `--constraint=a100`; single jobs `--qos=protected`, arrays on `general`).**
1. Archive v7 to `results/v7_previous/`.
2. `reg_pilot_v2.sbatch` array (11 tasks × 3 seeds).
3. `smoke_v8` on seed 1000: defaults bit-identical to frozen; the compound action applies the LR rescale, wd and the
   regularisation from the next step; the pilot-v2 table is in every Claude prompt; a decision parses.
4. Delete stale ckpt/runs/agent_logs/diagnostics.
5. `seeds.sbatch` 0–9.
6. `post`: 100/100 reloads on CPU and CUDA; required arms first; `compute_used` ≤ 1,350,000.

## v9 pre-registered (AutoResearch attempt from node bf5e4cf, 2026-11-28; written before any v9 result, incl. the smoke)

**Why.** v8 (accepted): Claude applied the pilot-v2 argmax (`set_regularization` cutout 16, ls 0.2, `base_lr` 8e-3) as one
compound action at 5% in 10/10 seeds, then only an EMA; 0 probes. Its main line equals the unscored `scripted_pilot_best`
in every seed (residual +0.03 pp, the EMA final). Whiteboard T19/T21 and REPORT §8: further agent value needs a new
evidence-gathering capability. ≤40-step look-aheads cannot measure slow levers (wd, ls, cutout schedules; T5, T8).

**One change (TOOLS axis, T4): a charged, paired, multi-epoch branch race with keep-best adoption.**
- Request (probe list, decisions 15%–75% only): `{"probe":"race","epochs":H,"candidates":[A,B]}`, H ∈ {1, 2, 3} epochs
  (90/180/270 steps), 1–2 candidates, each `"continue"` or an action of type `set_regularization` / `set_wd` / `set_lr`
  (compound fields allowed). A race counts as 1 probe (`MAX_PROBES` stays 3) and runs after the other probes of the request.
- Isolation: `Trainer.fork()` deep-copies the full trainer state once per candidate (model, optimizer state, schedule,
  regularisation, averaging shadow, data-stream position/generator, cutout generator, history). Branches see byte-identical
  batches (paired). Report per branch: val acc/loss (4-view), train-subset acc/loss + gap, val trace per half epoch.
- Adoption: round-2 answer `{"type":"adopt_race","index":i}` (optional further compound fields) makes branch i the main
  line; its H epochs count as main-line progress. Any other answer discards every branch (the decision is then applied to
  the pre-race state). Cap rule: if discarding all would exceed the remaining race budget, the `"continue"` branch is kept.
- Charging: every branch step is charged. Discarded branches are charged when the race is resolved and logged as
  `probe_compute`. Cap: 135,000 discarded examples per run (10%), ≤ 2 races per run, ≤ 1 per decision; a race is refused if
  its worst case ((n−1)·H·45k with a `"continue"` candidate, n·H·45k otherwise) exceeds the remaining cap.
- Schedule: after discarded compute D the remaining planned schedule is uniformly compressed (`sched.u0`, re-anchored at
  the current compute) so it ends exactly at the planned end (LR → 0 when the budget runs out). Equivalent to moving the
  schedule end to budget − discarded in main-line-progress coordinates (the `end_frac` mechanism; exact for linear decay).
  `compute_used` ≤ 1,350,000 by construction (asserted).
- With no race the harness is bit-identical to v8 (the `u0` key is absent; the controller's decision index equals the v8
  counter).
- Prompt: race documented neutrally (semantics, paired batches, cost, cap, compression) plus the sentence "A race measures
  an H-epoch effect, longer than a look-ahead but shorter than the full run." Every report shows the race budget. No race is
  recommended; the pilot-v2 table and all v8 text are kept, including "'continue' is the right call".

**Other arms.** `frozen_agent`, `static_*`, `rule_based`, `best_val_checkpoint`, `scripted_table_lr`, `frozen_cutout_diag`,
`scripted_pilot_best` bit-identical to v8. `random_controller` gains a `"race"` option (H = 1, `"continue"` vs one random
set_regularization / set_wd / set_lr draw, random adoption), so it is not bit-identical. `claude_agent_no_ckpt` gets races
(a race forks from the current state; it is not checkpoint access). New unscored diagnostic `scripted_pilot_best_short`:
`scripted_pilot_best` + a fixed 90,000 examples charged at the 15% decision through the same `_charge_discard` mechanism
(isolates the cost of exploration). `claude_tuned_start` kept.

**Logging.** Agent-log schema unchanged (+ optional `race` field); the race result is in `probes` of the multi-round record;
discarded compute in `probe_compute`. `is_default` true only for exact `{"type":"continue"}`; `adopt_race` (any index) is
non-default. Run records gain `races` and `race_discarded`.

**Hypothesis.** Given a paired multi-epoch race, Claude tests at least one question the pilot leaves open (e.g. wd 0.1 vs
0.05 under cutout 16 / ls 0.2, a lower ls late, cutout off for the tail) in ≥ 6/10 seeds, and adopts the winner.

**Predictions** (validation, 10 paired seeds, `claude_agent`):
- races in ≥ 6/10 seeds;
- `claude − scripted_pilot_best` in [+0.05, +0.15] pp;
- non-default fraction ≥ 0.4;
- `claude − frozen` ≥ v8's +0.63 pp;
- `scripted_pilot_best_short − scripted_pilot_best` ≈ −0.05 to 0 pp (cost of 90k fewer main-line examples).

**Negative outcomes, reported as such.** (a) Claude never races. (b) Races run, but the discarded compute costs more than the
information gains (`claude < scripted_pilot_best`).

**Execution (DSI Slurm, `--constraint=a100`; single jobs `--qos=protected`, arrays on `general`).** Archive v8 →
`results/v8_previous/`; `smoke_v9` (seed 1000 → `results/smoke_v9/`: no-race bit-identity vs v8 frozen and pilot-v2
seed-1000 argmax row; identical batches in both branches; adopt == main-line apply + H epochs; charging, compression,
cap and `compute_used` ≤ budget; a scripted race decision parses through the Claude policy, plus a real Claude run);
delete stale ckpt/runs/agent_logs/diagnostics; `seeds.sbatch` 0–9; `post` (100/100 reloads CUDA+CPU, required arms first,
max `compute_used` ≤ 1,350,000); REPORT v9 row.

## Generalization study pre-registered (comment handler, 2026-11-28; written before any generalization result)
**Frozen agent.** The v9 agent at commit b275b7e, used unchanged: `src/run_arms.py` (prompt, probe help, decision memory,
pilot-table rendering, compound actions, race tool, parsing) and `src/harness.py` (decision cadence 5/15/30/45/60/75/90 % +
final, ≤ 3 probes per decision, ≤ 40-step look-aheads, race H ∈ {1,2,3} epochs with a 10 % discard cap, compute accounting).
New code lives in `src/gen/` and only (a) swaps the task adapter inside the harness (data, model, augmentation, evaluation)
and (b) replaces the factual task strings in the prompt; every substitution is asserted verbatim and saved per task
(`results/generalization/<task>/tuning/meta.json: prompt_diff`). The CIFAR-10 files (`results/cifar10_runs.json`,
`results/ckpt/`, `results/agent_logs/`, `src/cifar_model.py`) are not touched.

**Protocol per task (= CIFAR-10 v9).** Tuning seed 1000, validation only: four statics swept at the full budget (same LR
grids; edge extended up to 2x); transferred start = AdamW at the best LR of the same sweep at HALF the budget; pilot v2
(same 11 configs, seeds 1000-1002, transferred start → one compound action at 5 % = base_lr <full-budget AdamW LR> +
setting) shown to Claude. Arms per paired seed: claude_agent, frozen_agent, static_{adamw,sgd_momentum,lion,muon},
rule_based, random_controller, + unscored diagnostic scripted_pilot_best. Test split used only by the final `score` job.
- (a) CIFAR-100: same CNN with a 100-way head, 45k/5k split, 30 epochs = 1,350,000 examples, 10 seeds.
- (b) SVHN (cropped digits): 68k/5k split (257 unused), 20 epochs = 1,360,000 examples, no flips (digits), 4-view
  shift-only TTA, 10 seeds. Chosen over Tiny-ImageNet-64 because it fits the compute (same 32 px CNN, ~same budget).
- (c) GSM8K SFT of Qwen2.5-0.5B BASE: 500-problem val split from train, 6,973 training problems, batch 32, budget 21,120
  sequences (~3 passes, 660 steps); harness 'epoch' = 704 examples = 1/30 of the budget (so curve rows, warmup and race
  horizons keep their CIFAR proportions); val_acc = greedy exact match on the 500 val problems; families AdamW + Lion; pilot
  over label smoothing x wd (7 configs, same structure); 5 seeds; starting-model score = untouched base model, same prompt.

**Predictions (test, paired).**
- The agent repeats its CIFAR-10 behaviour: a compound pilot-argmax + LR action at the 5 % decision in ≥ 8/10 seeds, then
  mostly 'continue' (+ an EMA); non-default fraction 0.25-0.4; races and look-aheads rare (< 10 % of decisions).
- CIFAR-100: claude − frozen > 0 with CI excluding 0 (regularisation matters more with 100 classes); claude − best
  static ≥ 0.
- SVHN: smaller gain vs frozen (0 to +0.3 pp); vs best static a tie is likely.
- GSM8K: claude − frozen within ±1.5 pp, CI including 0 (EM noise on 1,319 test problems ~1.3 pp per run); SFT clearly
  above the untouched base model.
- claude − scripted_pilot_best ≈ 0 on every vision task (the agent mostly executes the pilot argmax).
**Negative outcomes, reported as such:** gains that vanish or reverse on a new task, or a pilot argmax that hurts on test.
