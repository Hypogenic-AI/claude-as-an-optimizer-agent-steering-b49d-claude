# Claude as an Optimizer Agent: Steering Training from Dynamics and Checkpoints

> **Note on numbers.** This run is in scoring mode. The scored metric (held-out CIFAR-10 *test* accuracy) is measured
> independently by the post-run scorer from `results/cifar10_runs.json` and the checkpoints in `results/ckpt/`. We never
> touched the test split. Every accuracy in this report is on the **5,000-image validation split carved from the
> training set**. These are the same numbers the agent and controllers saw when deciding. They are not the scored metric.

## 1. Executive Summary
**Question.** At equal total training compute, can Claude (Opus 5.5 via `claude -p`) steer a CIFAR-10 training run better
than tuned static AdamW / SGD-momentum / Lion / Muon? At each decision point it reads the training dynamics and the
checkpoint list, may run budgeted look-ahead probes, and then chooses the next segment's configuration.

**This is the third (v3) execution.** Every scored checkpoint (100/100) and every Claude log was regenerated in this session.
v2 logs are archived in `results/v2_previous/`, and v1 logs in `results/v1_previous/`. **The only change from v2 is one new
lever: an in-run running average of the main-line weights.** It comes with:
- a `set_averaging` action (EMA or tail-uniform SWA);
- an `averaging_eval` probe;
- a `{"final":"averaging"}` option;
- a free per-report readout of the average's validation accuracy.

v3 was pre-registered in `planning.md` before any results were seen. It was added because in v2 Claude chose `continue` at
70/70 decisions, saying that no available lever was both low-risk and checkable from evidence.

**Finding 1: given a low-risk, verifiable lever, Claude uses it, but the lever is worth little on this recipe.**
- **Not inert any more.** Claude enabled an EMA (d=0.99 in 9 seeds, 0.995 in 1) at the 15–45% decision in **10/10
  seeds**. It then picked between the EMA and the last iterate at the final decision from the free validation readout,
  choosing the EMA in **9/10** seeds. The non-default action fraction is **0.27** (19/70 decisions; v2: 0.0). Claude
  requested no probes and took no other non-default actions. The main line therefore stayed bit-identical to frozen, and
  the whole difference comes from the final choice.
- **Tiny gain.** On validation the gain is **+0.03 pp vs `frozen_agent`** (95% CI −0.02 to +0.07, p = 0.24, 6/2/2 W/T/L).
  Against static Muon, the strongest static arm on validation in v3, it is **−0.05 pp** (CI −0.31 to +0.21). The test-set
  numbers come from the external scorer and are not reported here.
- **Tool vs decision.** Fixed averaging rules on the same seeds (diagnostic arms, not scored) give:
  - EMA 0.99 from 75%: +0.04 pp (CI −0.005 to +0.085);
  - SWA from 75%: −0.03 pp;
  - EMA 0.995 from 60%: −0.02 pp;
  - EMA 0.999 from 45%: **−1.25 pp**.

  So averaging is worth about 0–0.05 pp at best with a linear-decay-to-0 schedule, which already performs implicit
  tail averaging. Claude's choices captured roughly what the best fixed rule gets (+0.03 vs +0.04). It avoided the harmful
  long horizons, but its validation-based EMA-vs-current pick added no measurable value beyond "always take the EMA".
- **Without checkpoint access the result is the same.** `claude_agent_no_ckpt` enabled the EMA in 10/10 seeds, finalised
  on it in 8/10, and gained +0.045 pp vs frozen on average.

**Finding 2 (harness, found in the v3 smoke test): recomputing BN after averaging hurts here.** Recomputing BatchNorm
statistics on 5k non-augmented training images:
- costs about 0 on the plain current model (−0.03 pp on 3 tuning seeds);
- makes a tail EMA or SWA about 0.05–0.2 pp *worse* than keeping the averaged BN running statistics (timm-style EMA).
  EMA from 75%: recompute −0.02 pp vs averaged-BN +0.04 pp over frozen.

We therefore added a free `{"final":"averaging","bn":"averaged"}` variant alongside the charged recompute variant. This is a
deviation from the proposal, explained in §4. Claude chose the free variant in all 9 averaging finals. Because it needs no
reserved budget, the main line stays identical to frozen.

**Finding 3 (v2, not re-run in v3): from untuned starts Claude intervenes, and the payoff depends strongly on the probe
evidence.**
- D2b (default AdamW lr 1e-3): **+0.98 pp over frozen** (5/5 seeds).
- D2a (SGD lr 0.02): +0.37 pp (n.s.). Here short look-ahead probes talked Claude out of an optimizer switch that had
  gained +3.5 pp in v1.

**Implication.** Claude's inertia in v1/v2 was a property of the action space, not of the agent. Given a lever that is free
and has a direct validation readout, it adopts it immediately and uses it sensibly. On a tuned, decay-to-zero CIFAR recipe,
though, the only such lever adds ≈0.03 pp, which is far below what a paired 10-seed design can resolve. We still find no
evidence that in-run steering beats strong tuned static optimizers at equal compute in this setting.

## 2. Research Question & Motivation
Hypothesis: an LLM agent that sees in-run dynamics and checkpoints can choose next-segment optimization configurations
better than a fixed recipe at equal compute. Prior work lacks compute-matched, paired-seed tests against *tuned*
AdamW/SGD/Lion/Muon with a rich action space. Interactive Training uses narrow actions, and LLMZero is single-seed with
GRPO (see `literature_review.md`). An earlier attempt with a 7B open model as controller was inert. Here the controller is
Claude itself, called through `claude -p` exactly as NeuriCo does. The v1 run of this project found Claude inert on
the tuned start. v2 therefore asks whether that inertia is a prompt artefact, and whether the D2 recovery result
generalises to a second untuned start. v3 tests the v2 agent's own explanation: that it lacked a low-risk lever it could
verify from evidence. It adds exactly one such lever, an in-run weight average.

## 3. Data Construction
- CIFAR-10 `datasets/cifar10_airbench/train.pt` (50,000 uint8 32×32×3 images, 10 balanced classes).
- Fixed split (permutation seed 12345): **45,000 train / 5,000 validation**, identical for all arms and seeds.
  The test split (`test.pt`) was never loaded by any of our code.
- Preprocessing: per-channel mean/std normalisation. Training augmentation is random horizontal flip plus random
  translation up to 2 px (reflect pad). Evaluation uses horizontal-flip TTA (inside `predict_logits`).

## 4. Methodology
**Model** (`src/cifar_model.py`): airbench94-style CNN. A fixed 2×2 patch-whitening conv is initialised from training
patches. It is followed by three conv groups (64/256/256, BN, GELU, max-pool), global max-pool and a linear head
(about 2M params). Weights are fp32 with bf16 autocast in training. All arms share `build_model()`/`predict_logits()`.

**Compute accounting** (`src/harness.py`): the unit is training examples with forward+backward. The budget is
**675,000 per run** (15 epochs of 45k, batch 500). Look-ahead probes, discarded branches and BN-statistics recomputation
(5,000 examples for every averaging) are all charged, and validation evaluation is free for every arm. Every run's
`compute_used` is ≤ budget (checked by assertion and by `src/verify_ckpts.py`).

**Static baselines**: 0.5-epoch linear warmup, then linear decay to 0 at the end of the budget. Each was tuned with a
4-point LR grid on the validation split (tuning seed 1000, not among the evaluation seeds, not charged per run).

| Optimizer | LR grid | Selected LR | WD | Sweep val acc |
|---|---|---|---|---|
| AdamW (β=0.9,0.99) | 1e-3, 2e-3, 4e-3, 8e-3 | 4e-3 | 0.05 | 0.9252 |
| SGD Nesterov m=0.9 | 0.05, 0.1, 0.2, 0.4 | 0.2 | 5e-4 | 0.9154 |
| Lion (β=0.9,0.99) | 1e-4 … 8e-4 | 4e-4 | 0.5 | 0.8956 |
| Muon (conv filters; AdamW at 0.02× LR for rest) | 0.05, 0.1, 0.2, 0.4 | 0.2 (interior in v2) | 0 | 0.9250 |

**Segmented harness and decision points.** Decisions happen at 15/30/45/60/75/90% of the budget (v2; v1 used 20/40/60/80%), and a final model-selection
decision happens at the end. A checkpoint (weights + optimizer state + val scores) is saved at every decision point.
The agent receives a text report with:
- the per-epoch curve (train/val loss and accuracy, LR, mean gradient norm);
- per-layer weight norm, relative update over the segment, and mean gradient norm;
- the current optimizer and schedule, and the applied-action history;
- the tuned static table;
- the checkpoint list with validation scores.

Actions are `continue`, `set_lr`, `set_wd`, `set_schedule` (shape and early end), `switch_optimizer` (fresh state plus
10-step ramp), `rollback`, `branch` (rollback plus new optimizer), `average` (+BN recompute), `stop`, and from v3
`set_averaging` (see below). The final
decision is current / any checkpoint / average. Before deciding, the agent may request up to 3 probes (v2; v1: 2): a look-ahead of
≤40 steps with any optimizer and LR from current or a checkpoint, or the val accuracy of a checkpoint average. Probes
are charged, and a second Claude call then receives their results.

**v3: in-run running average** (`src/harness.py`: `Trainer.start_averaging/_avg_update/probe_averaging/finalize`).
- **What is averaged.** A shadow fp32 copy of all floating-point parameters *and* buffers (weights + BN running stats) is
  updated after every main-line optimizer step, under `no_grad`:
  - EMA: `avg = d·avg + (1−d)·w`, with d clipped to [0.9, 0.999] (default 0.99), every k steps (default 1);
  - SWA: a uniform running mean every k steps (default 5).
- **Isolation.** The update never touches the main-line weights, the RNG or the data stream. The smoke test checks that
  averaging on with `final: current` is bit-identical to frozen and that frozen is bit-identical to `static_adamw`
  (`results/smoke_v3/smoke_checks.json`). Rollback, branch and average restart the shadow from the new weights.
- **Action.** `{"type":"set_averaging","mode":"ema|swa|off","decay":…,"every":…,"end_frac":…}`. `end_frac` works exactly
  as in `set_schedule`, so the 5k BN-recompute reserve can be set in the same action.
- **Probe.** `averaging_eval` (charged 5,000) reports the BN-recomputed average, the averaged-BN average and the current
  model on validation. At the final decision the BN-recomputed model is cached, so finalising on it is not charged twice.
- **Final options.**
  - `{"final":"averaging","bn":"recompute"}` (charged 5,000; needs `end_frac` ≤ 0.99259);
  - `{"final":"averaging","bn":"averaged"}` (free).
- **Free readout.** While averaging is on, every report shows the val acc/loss of the averaged-BN model, which is exactly
  the model the free final returns, with a per-epoch trace next to the current model.
- **Prompt.** The text describes semantics and costs neutrally. It keeps "`continue` is right when the evidence does not
  favour a change" and never asks the agent to average (full text in `src/run_arms.py`).

Other arms:
- `random_controller` samples `set_averaging` (random mode, decay, every and optional reserve) and, if averaging is on, may
  pick `averaging` as its final.
- `rule_based` is unchanged.
- `claude_agent_no_ckpt` keeps averaging, since a running average is not checkpoint access. It gets a final decision only
  when averaging is on.
- `frozen_agent` never averages.

**Deviation from the proposal (decided after the smoke test, before the main run).** The proposal had final averaging always
recompute BN (5k charged) and called the free readout "approximate". The smoke test (seed 1000) and a check on tuning seeds
1000–1002 (`results/smoke_v3/bn_check.json`, job 2342474) showed:
- BN recompute on the current model: −0.03 pp on average;
- EMA with averaged BN vs current: +0.05 pp;
- EMA with recompute vs current: −0.06 pp.

So the "approximation" is itself a legitimate, better model, and the recompute is what degrades it. We therefore exposed the
averaged-BN model as a free final option, and the readout is now *exact* for that option. The charged recompute path is
unchanged, and so are all BN-recompute charges.

**Diagnostic arms (v3, not in the scored manifest; `results/diagnostics/`).** These use the frozen recipe plus a fixed
averaging rule with `final: averaging`:
- `frozen_ema_diag` (EMA 0.99 from 75%) and `frozen_swa_diag` (SWA/5 from 75%), each with averaged BN;
- `_bnrecompute` variants of both, which reserve 5k for BN recompute;
- EMA 0.995 from 60%;
- EMA 0.999 from 45%.

They separate "the tool helps" from "Claude's decision helps".

**Agent**: `claude -p --output-format json --model claude-opus-5-5`, called from Slurm compute nodes in an empty temp
directory. Every prompt, raw response, applied action, latency and token count is logged in `results/agent_logs/*.jsonl`.

**Arms** (10 paired seeds 0–9; same init, data order and augmentation stream per seed):

| Arm | Description |
|---|---|
| `claude_agent` | Claude, full action space + checkpoints + probes; starts from best tuned recipe (AdamW 4e-3) |
| `frozen_agent` | same harness/start, every decision = continue / keep current |
| `static_adamw`, `static_sgd_momentum`, `static_lion`, `static_muon` | tuned fixed recipes |
| `rule_based` | rollback if val drops >1 pp below best ckpt; halve LR if val loss plateaus (<0.01 gain); final = best-val ckpt |
| `random_controller` | uniform random action from the same space (tuned LRs for switches) |
| `best_val_checkpoint` | frozen run, final = best-val saved checkpoint |
| `claude_agent_no_ckpt` | Claude without checkpoint list/rollback/branch/average |

**v2 prompt change (pre-registered in `planning.md`).** The system prompt now states that `continue` at every point equals
the frozen baseline by construction. It asks the agent to form a hypothesis (hybrid optimizer, LR/schedule, WD, a final
average with reserved budget, rollback) and test it with same-length paired probes. It warns about short-horizon bias and
still says `continue` is right when the evidence does not favour a change. The full prompt is in `src/run_arms.py` (`SYSTEM`).

**D2: untuned starts** (5 seeds each; same harness; arms `claude_misspec`, `frozen_misspec` and `rule_misspec`; not in the
scored manifest):
- D2a: SGD-momentum lr 0.02 (10× below tuned), in `results/misspec/`.
- D2b (new in v2): textbook AdamW lr 1e-3 (4× below tuned, a "practitioner default"), in `results/misspec_adamw_default/`.

**Statistics.** We use per-seed paired differences (pp), mean with a t-based 95% CI, a paired t-test, and win/tie/loss
counts.

**Hardware.** NVIDIA A100 80GB (DSI Slurm `general` partition), one GPU per seed. Python 3.12.3, torch 2.15.0+cu132,
and `TORCHDYNAMO_DISABLE=1` (no compile). Each training run takes about 18 s. A main-run Claude decision averages 8.0 s and about 27k tokens (v3), mostly cached context.
In v3, seeds 0–8 ran on A100 nodes and reproduced v2 bit-for-bit for all static and frozen arms. Seed 9 was scheduled on an A40 node (g005),
so its numbers differ slightly from v2 (for example static_adamw −0.14 pp, static_muon +0.50 pp). All arms of a seed run in the
same job on the same GPU, so paired comparisons are unaffected.

## 5. Results (validation split, not the scored test metric)

### 5.1 Main experiment: tuned start, v3 (10 paired seeds, budget 675k examples/run)
Validation accuracy in %. The paired columns are `claude_agent` minus arm, in pp, with t-based 95% CIs. Source:
`results/analysis.json`.

| Arm | Val acc (mean ± sd) | Paired Δ (Claude − arm) [95% CI] | p | W/T/L |
|---|---|---|---|---|
| `claude_agent` | 92.39 ± 0.22 | – | – | – |
| `frozen_agent` | 92.36 ± 0.18 | +0.03 [−0.02, +0.07] | 0.24 | 6/2/2 |
| `static_adamw` | 92.36 ± 0.18 | +0.03 [−0.02, +0.07] | 0.24 | 6/2/2 |
| `static_sgd_momentum` | 91.70 ± 0.26 | +0.69 [+0.46, +0.93] | 9e-05 | 10/0/0 |
| `static_lion` | 89.23 ± 0.35 | +3.15 [+2.91, +3.39] | 3e-10 | 10/0/0 |
| `static_muon` | 92.44 ± 0.25 | −0.05 [−0.31, +0.21] | 0.66 | 4/0/6 |
| `rule_based` | 92.35 ± 0.18 | +0.03 [−0.01, +0.08] | 0.13 | 7/2/1 |
| `random_controller` | 91.10 ± 1.57 | +1.29 [+0.10, +2.48] | 0.04 | 7/0/3 |
| `best_val_checkpoint` | 92.36 ± 0.17 | +0.02 [−0.02, +0.07] | 0.27 | 6/2/2 |
| `claude_agent_no_ckpt` | 92.40 ± 0.21 | −0.01 [−0.03, +0.01] | 0.30 | 1/6/3 |

Agent behaviour (v2 in parentheses):

| | `claude_agent` | `claude_agent_no_ckpt` |
|---|---|---|
| Decisions logged | 70 (70) | 70 (60; v3 logs a final decision when averaging is on) |
| Non-default fraction | **0.271** (0.0) | 0.257 (0.0) |
| Action types | continue 51, set_averaging 10, final averaging 9 | continue 52, set_averaging 10, final averaging 8 |
| Seeds enabling averaging / finalising on it | 10 / 9 | 10 / 8 |
| When enabled | 15%: 2 seeds, 30%: 5, 45%: 3 | 15%: 2, 30%: 7, 45%: 1 |
| Probes requested | 0 | 0 |
| Mean latency / tokens per decision | 8.0 s / 26.8k | 7.7 s / 26.2k |
| Mean Δ vs frozen when final = averaging / current | +0.029 pp (n=9) / 0.0 (n=1) | +0.045 (n=8) / 0.0 (n=2) |

Per-seed `claude_agent` − frozen (pp, val): +0.04, −0.04, +0.04, 0 (kept current), 0, −0.06, +0.18, +0.02, +0.02, +0.06.
`random_controller` used `set_averaging` in 7/10 seeds but never returned the average (its random final choices fell
elsewhere). Its large loss comes from random optimizer switches and rollbacks.

**How Claude decided** (quotes from `results/agent_logs/claude_agent_seed*.jsonl`):
- *Enabling (seed 6, 15%):* "I'll turn on a free EMA shadow average (horizon about 100 steps). It doesn't change the main
  line, and every later report will show its validation accuracy at no cost, so I can decide near the end whether to use
  it as the final model."
- *Declining (seed 3, final):* "0.9252 vs 0.9248, a gap of 2 images, which is well within noise … the linear decay to 0
  already gives an implicit tail average, so a 100-step EMA over weights trained at tiny LRs adds little … I'll return the
  cleaner end-of-schedule model."
- *Accepting on lower loss (seed 1, final):* "The accuracy gap is 0.0004 … which is noise. The EMA's validation loss is
  about 0.006 lower, which is the more stable signal … the lower loss tips me to the free EMA option."
- Claude never ran `averaging_eval`. It reasoned that the budget was fully spent at the end, since it never reserved
  `end_frac`, and that the free readout was enough.

### 5.1b Tool vs decision: fixed-rule averaging diagnostics (v3, 10 paired seeds, not scored)

| Diagnostic arm (frozen + fixed rule) | Val acc | Δ vs frozen [95% CI] | W/T/L | Δ vs static Muon |
|---|---|---|---|---|
| `frozen_ema_diag` (EMA 0.99 from 75%, averaged BN) | 92.40 | +0.040 [−0.005, +0.085] | 7/1/2 | −0.04 |
| `frozen_ema_diag_bnrecompute` (same, BN recomputed) | 92.34 | −0.022 [−0.095, +0.051] | 4/1/5 | −0.10 |
| `frozen_swa_diag` (SWA/5 from 75%, averaged BN) | 92.33 | −0.034 [−0.100, +0.032] | 3/2/5 | −0.11 |
| `frozen_swa_diag_bnrecompute` | 92.36 | −0.000 [−0.125, +0.125] | 5/0/5 | −0.08 |
| `frozen_ema_diag_d0.995_at0.6` | 92.34 | −0.018 [−0.067, +0.031] | 4/0/6 | −0.10 |
| `frozen_ema_diag_d0.999_at0.45` | 91.11 | −1.254 [−1.401, −1.107] | 0/0/10 | −1.33 |
| **`claude_agent`** (for reference) | 92.39 | +0.026 [−0.021, +0.073] | 6/2/2 | −0.05 |

![averaging](figures/averaging_tool_vs_decision.png)

Reading:
1. **The tool.** At best it gives about +0.04 pp on this schedule. The best fixed rule is a short EMA at the end with
   averaged BN. Long horizons are harmful, because the average drags in weights from the high-LR phase.
2. **BN recompute.** It removes the small benefit for EMA (−0.06 pp relative to averaged BN). For SWA the effect is mixed.
3. **Claude's decision.** It lands where the best fixed rule lands: +0.03 vs +0.04, a difference well inside noise. It
   picked the good horizon (100 steps) and avoided the bad ones. Its validation-based "keep current" in 1/10 seeds did
   not add measurable value.

![curves](figures/cifar10_val_curves_and_gains.png)

The v2 main-experiment numbers (Claude inert, 70/70 `continue`) are in `results/v2_previous/analysis.json`.

### 5.2 D2: untuned starts (5 paired seeds each; v2 harness, NOT re-run in v3)

| Start | Claude | Frozen | Rule | Claude − frozen [95% CI], W/L | Claude − static AdamW / Muon | Claude actions | Probe compute |
|---|---|---|---|---|---|---|---|
| D2b AdamW lr 1e-3 (v2) | **92.40** | 91.42 | 91.41 | **+0.98 [+0.55, +1.40]**, p=0.003, 5/0 | +0.02 / −0.09 | `set_lr` → 2e-3…4e-3 at the 1st or 2nd decision in 5/5 seeds; probes at 3 of 35 decisions | 90k total (1.3%) |
| D2a SGD lr 0.02 (v2) | 89.32 | 88.96 | 89.05 | +0.37 [−0.70, +1.43], p=0.39, 4/1 | −3.06 / −3.17 | `set_lr` (0.03–0.1) in 4/5 seeds; switches rejected after probes | 860k total (≈25% of each run) |
| D2a SGD lr 0.02 (v1, archived) | 92.46 | 88.94 | 88.88 | +3.52 [+3.17, +3.87], 5/0 | +0.08 / −0.03 | `switch_optimizer`→Muon 4×, `branch` 1×; no probes | 0 |

![d2b](figures/misspec_adamw_default_val_curves.png)
![d2a](figures/misspec_val_curves.png)

**Example (D2a v2, seed 2, decision 0; quoted from `results/misspec/claude_misspec_seed2.jsonl`).** Claude proposed
probes for unchanged vs Muon 0.2 vs AdamW 4e-3. It received "Muon fell to 0.303 and AdamW to 0.346, while the unchanged
SGD line rose from 0.777 to 0.799", concluded "I won't switch families", and raised the SGD LR to 0.1. That LR jump
crashed validation to 0.18. At the next decision a 30-step Muon probe again looked bad (0.63 vs 0.81), so it continued
on SGD.

## 6. Analysis & Discussion
- **v3: was the v2 inertia rational?** Yes. Claude explained in v2 that no lever was low-risk and evidence-checkable. When
  given one (free, shadow-only, with a free validation readout), it adopted it at an early decision in 10/10 seeds without
  being told to. It then used the readout to choose the final model, including declining it once when the evidence was a
  tie. Its stated reasoning matches the diagnostics: decay-to-zero already performs implicit tail averaging, so a short
  EMA adds little.
- **v3: did it pay off?** Barely: +0.03 pp on validation (n.s.), close to the best fixed averaging rule. On this tuned
  recipe the averaging lever is worth less than the ±0.2 pp seed-to-seed noise of the AdamW-vs-Muon comparison. H1 and
  H2 therefore remain unsupported on the tuned start. H3 (non-inert, better than random) is now supported on the tuned
  start too.
- **Selecting on 5k validation is noisy.** Most per-seed EMA-vs-current gaps are 1–4 validation images. Claude correctly
  called these "noise" and fell back on val loss as a tiebreaker. That pick is a mild, reasonable prior, not evidence.
- **H1 (beat the best static optimizer at equal compute): not supported.** On the tuned start the agent reproduces
  static AdamW exactly in v2, and within +0.03 pp of it in v3. AdamW and Muon are statistically tied (±0.2 pp), so the ranking against the "best static" arm is
  a coin flip.
- **H2 (agent decisions add value over the frozen harness): not supported on the tuned start, supported on untuned
  starts.**
  - Tuned start: gain exactly 0 in v2, because no non-default actions were taken. In v3 it is +0.03 pp (n.s.), from
    in-run averaging.
  - D2b: +0.98 pp, 5/5 seeds, p = 0.003.
  - D2a: +3.5 pp in v1, and +0.37 pp (n.s.) in v2.
  The rule-based controller never helps: halving the LR on a plateau is the wrong move when the LR is too low.
- **H3 (Claude is not inert, unlike the earlier Qwen-7B controller): supported conditionally.** Claude intervenes
  decisively when the report reveals a gap to the sweep table, and abstains otherwise. On the tuned start, the v2
  abstention was correct relative to random actions (−3 pp) and the rule controller (±0). In v3 the fixed-rule averaging
  diagnostics confirm that the best available free intervention was worth only about +0.04 pp.
- **Prompting for evidence changed behaviour, but not on the tuned start.** The v2 prompt raised probe use in D2a from 0 to
  25 of 35 decisions, and did not change the tuned-start decisions: Claude repeatedly argued that probes are uninformative
  there. In D2a the probes were *actively misleading*. A ≤40-step look-ahead after an optimizer switch shows the
  fresh-state transient (val accuracy 0.78 → 0.30), not the full-horizon benefit, which v1 realised (+3.5 pp) by switching
  without probing. So more probing is not automatically better. Probe design, meaning horizon, ramp and comparison after
  equalised warmup, matters as much as the agent. Claude discounted short-horizon bias for *LR* probes, as the prompt
  told it to, but not for *optimizer-switch* probes.
- **Compute cost of probes is real.** In D2a about 25% of each run's budget went to discarded look-aheads, which shortens
  the main line. In D2b Claude skipped probes ("the full-horizon sweep already shows this") and got the larger gain.
- **Practical reading.** Steering from an untuned default (D2b) reached tuned-sweep quality using one run's compute
  instead of a 4-run sweep plus a final run. That is the strongest positive result here. But the agent was given the sweep
  table, so this measures "using prior knowledge mid-run", not blind HPO.
- **Agent cost** is 7–16 s and 25–45k tokens (mostly cache reads) per decision. That is small next to training at
  realistic scales, but larger than an 18-s training run here.

## 7. Limitations
- v3 changes the harness, not the agent: the averaging lever exists only from v3 on, and a v2→v3 behavioural comparison
  confounds "new lever" with nothing else, since the prompt only gained the lever's documentation. D2 untuned starts were
  **not re-run** with v3 (optional, unscored, skipped to keep the session short). Their numbers in §5.2 are from v2.
- The free `bn:"averaged"` final is a deviation from the proposal, made after the smoke test and before the main run (§4).
  Claude never used the charged recompute path or the `averaging_eval` probe in the main run, so those paths are tested only
  by the smoke test and the diagnostic arms.
- Seed 9 ran on an A40, the other seeds on A100. Pairing within a seed is intact.
- There is one small CNN with a 15-epoch budget, and the tuned recipe leaves almost no headroom (about 0.1–0.2 pp). Settings
  with more instability or longer runs might reward intervention more.
- The D2 conditions have only 5 seeds each. D2a's v1 vs v2 comparison confounds the prompt change with the number of
  decision points (4 vs 6) and of probes (2 vs 3).
- Harness asymmetry: look-ahead probes ramp a switched optimizer over 5 steps, while real switches ramp over 10. This makes
  switch probes somewhat more pessimistic than the real action. It is a harness limitation, not the agent's fault, and a
  likely contributor to the D2a v2 result.
- Claude sees the static tuning table. That is realistic, but it means D2 tests knowledge-guided repair, not blind HPO.
- All numbers are on the 5k validation split (about ±0.3 pp sampling noise). Held-out test accuracy of the scored arms is
  measured only by the external scorer, and we never loaded the test split.
- **The LLM post-training stage (D3) was not run** within the 1-hour session limit, and `results/posttrain_runs.json`
  (recommended, unscored) is therefore not produced. The segment → report → `claude -p` → apply loop is task-agnostic,
  but we provide no evidence for it on LLM post-training.
- One model (Opus 5.5) was used, with a single sample per decision (no self-consistency).
- No PBT or greedy-branching non-LLM controller was included.

## 8. Conclusions & Next Steps
**v3 addendum.** Given a free, verifiable in-run averaging lever, Claude stopped being inert: it enabled averaging in 10/10
seeds and returned the EMA in 9/10, for a non-default fraction of 0.27. The lever itself is worth only about +0.03–0.04 pp
on this decay-to-zero recipe, so the gain over frozen (+0.03 pp, n.s.) and over static Muon (−0.05 pp) stay within noise.
The decomposition shows Claude doing about as well as the best fixed averaging rule. It is not better than that rule, and
it avoids the harmful long-horizon variants.

Claude as an in-run optimizer controller is a conservative, competent practitioner. On a tuned CIFAR-10 recipe it
abstains, across 70/70 decisions and two prompt versions, so it matches but does not beat tuned AdamW/Muon at equal
compute. From untuned starts it reliably spots LR mis-specification and repairs it: +1.0 pp (D2b) and +3.5 pp (D2a v1)
over the frozen harness, reaching tuned-static level. Its weak point is over-trusting short look-ahead probes that are
biased against optimizer switches. Next steps:
1. Fix probe design: equal-warmup, longer-horizon, or cooldown-matched branches, and tell the agent about switch transients.
2. Run LLM post-training where training clearly improves over the start, e.g. SFT/GRPO of a base model on GSM8K format.
3. Use settings with real headroom (longer budgets, harder datasets, unstable large-LR regimes), and use more D2 seeds.
4. Add PBT/greedy-branch controllers at equal compute, and test whether the agent works without the sweep table.

## Reproduction / Files
- `src/cifar_model.py` is the scorer interface. `src/harness.py` holds the trainer, optimizers, compute accounting,
  actions and probes. `src/run_arms.py` handles tuning, arms, the Claude agent and D2. `src/collect.py` builds the
  manifest, analysis and figures, and `src/verify_ckpts.py` checks checkpoints.
- **v3 jobs:**
  - smoke #1: 2342468 (all checks passed; Claude enabled EMA and declined it after an exact probe);
  - tune re-run: 2342469 (identical tuned LRs and val);
  - BN check: 2342474;
  - smoke #2: 2342475. Its checks passed and Claude finalised on the free EMA, but the job is marked FAILED: a log-writer
    bug (`json.dumps(..., probes=…)`) crashed only the decision-log write, and it was fixed before the main run.
  - main array (all scored arms + diagnostics): 2342477;
  - collect + verify: 2342489 and 2342490. Both give 100/100 checkpoints reloading on CUDA and CPU with matching val
    accuracy, and every `compute_used` ≤ 675,000.

  Scripts are `scripts/slurm/{smoke_v3,bn_check,seeds,post,tune}.sbatch` plus `submit.sh`/`record.sh`, with smoke code in
  `scripts/smoke/`.
- Slurm scripts are `scripts/slurm/{tune,seeds,misspec,misspec_adamw_default,verify}.sbatch`. v2 jobs:
  - tune: 2342402;
  - main: 2342441;
  - D2a: 2342451;
  - D2b: 2342456;
  - verify: 2342463 (100/100 checkpoints reload on CUDA and CPU with matching val accuracy);
  - cancelled: 2342418/2342419, a decision-point alignment bug; no outputs used.
  Logs are in `dsi-slurm-artifacts/<JOB_ID>/`.
- Outputs:
  - `results/cifar10_runs.json` (100 runs);
  - `results/ckpt/*.pt` (git-ignored, regenerated in this session);
  - `results/agent_logs/*.jsonl`;
  - `results/runs/`, `results/tuning/`, `results/misspec*/` and `results/analysis.json`;
  - `results/v1_previous/` and `results/v2_previous/` (archived v1/v2 logs);
  - `results/diagnostics/` (v3 fixed-rule averaging arms; checkpoints in `results/diagnostics/ckpt/`);
  - `results/smoke_v3/` (smoke checks, BN check).

## References
Jordan et al., airbench and Muon. Chen et al. 2023, Lion. Loshchilov & Hutter, AdamW. Interactive Training (2025). LLMZero.
AgentHPOBench. The full list is in `literature_review.md` and `papers/README.md`.
