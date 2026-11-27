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
