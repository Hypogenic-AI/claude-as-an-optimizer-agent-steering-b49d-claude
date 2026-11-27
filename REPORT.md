# Claude as an Optimizer Agent: Steering Training from Dynamics and Checkpoints

> **Note on numbers.** This run is in scoring mode. The scored metric (held-out CIFAR-10 *test* accuracy) is measured
> independently by the post-run scorer from `results/cifar10_runs.json` and the checkpoints in `results/ckpt/`. We never
> touched the test split. Every accuracy in this report is on the **5,000-image validation split carved from the
> training set**. These are the same numbers the agent and controllers saw when deciding. They are not the scored metric.

## 1. Executive Summary
**Question.** At equal total training compute, can Claude (Opus 5.5 via `claude -p`) steer a CIFAR-10 training run better
than tuned static AdamW / SGD-momentum / Lion / Muon? At each decision point it reads the training dynamics and the
checkpoint list, may run budgeted look-ahead probes, and then chooses the next segment's configuration.

**This is the second (v2) execution.** Every scored checkpoint was regenerated in this session, and the v1 checkpoints
were deleted. The v1 decision logs and analysis are archived in `results/v1_previous/` for comparison.

**Finding 1: no gain over a tuned recipe, even with a prompt that pushes for evidence-gathering.** Claude started from the
best tuned recipe (AdamW 4e-3) on 10 paired seeds with 6 mid-run decision points:
- It chose `continue` at **all 70 decisions** (60 mid-run plus 10 final selections) and requested **zero probes**.
- Its final models are identical to `frozen_agent` / `static_adamw`. The gain vs frozen is exactly 0, and vs static
  Muon it is −0.01 pp (95% CI −0.22 to +0.19, 5/5 wins/losses).
- Its rationales are consistent across seeds: the run is healthy, the LR was swept for this full horizon, and a ≤40-step
  probe is dominated by short-horizon bias, so it is not worth the compute.
- The same behaviour appeared without checkpoint access. Non-LLM controllers found no headroom either: rule-based −0.01 pp,
  best-val selection ±0, and random actions −2.96 pp.

**Finding 2: from untuned starts Claude intervenes, and the payoff depends strongly on the probe evidence.**
- **D2b, default AdamW lr 1e-3.** Claude raised the LR toward the swept optimum in **5/5 seeds**, without probing. It
  finished **+0.98 pp over the frozen agent** (95% CI +0.55 to +1.40, p = 0.003, 5/5 wins) and over the rule controller
  (+0.99 pp). It thereby matched tuned static AdamW (+0.02 pp) and Muon (−0.09 pp) *without running a tuning sweep for
  this run*, although it did read the sweep table.
- **D2a, SGD lr 0.02.** In v1, Claude switched to Muon without probes and gained +3.5 pp. In v2 it followed the new prompt:
  it probed the Muon/AdamW switches against the unchanged line. The probes showed the switched arms collapsing (for
  example Muon val 0.78 → 0.30 after 20 steps), a transient from the fresh optimizer state that the short probe cannot
  see past. Claude therefore rejected switching and only raised the SGD LR. Probes consumed about 25% of the budget. The
  result was +0.37 pp over frozen (CI −0.70 to +1.43, n.s.) and −3.1 pp vs tuned static AdamW.

**Implication.** Claude behaves like a careful practitioner. It abstains when the recipe is already tuned, and it fixes
obviously mis-set LRs. Its main weakness is calibrating to *probe evidence*: cheap short look-aheads systematically
penalise optimizer switches, and an agent that trusts them is talked out of the right move. We found no evidence that
in-run steering beats strong tuned static optimizers at equal compute in this setting. Its value is in recovering untuned
or broken runs to tuned-recipe level.

## 2. Research Question & Motivation
Hypothesis: an LLM agent that sees in-run dynamics and checkpoints can choose next-segment optimization configurations
better than a fixed recipe at equal compute. Prior work lacks compute-matched, paired-seed tests against *tuned*
AdamW/SGD/Lion/Muon with a rich action space. Interactive Training uses narrow actions, and LLMZero is single-seed with
GRPO (see `literature_review.md`). An earlier attempt with a 7B open model as controller was inert. Here the controller is
Claude itself, called through `claude -p` exactly as NeuriCo does. The v1 run of this project found Claude inert on
the tuned start. v2 therefore asks whether that inertia is a prompt artefact, and whether the D2 recovery result
generalises to a second untuned start.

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
10-step ramp), `rollback`, `branch` (rollback plus new optimizer), `average` (+BN recompute) and `stop`. The final
decision is current / any checkpoint / average. Before deciding, the agent may request up to 3 probes (v2; v1: 2): a look-ahead of
≤40 steps with any optimizer and LR from current or a checkpoint, or the val accuracy of a checkpoint average. Probes
are charged, and a second Claude call then receives their results.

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
and `TORCHDYNAMO_DISABLE=1` (no compile). Each training run takes about 18 s. A main-run Claude decision averages 7.6 s and about 25k tokens, mostly cached context.

## 5. Results (validation split, not the scored test metric)

### 5.1 Main experiment: tuned start (10 paired seeds, budget 675k examples/run)
Validation accuracy in %. The paired columns are `claude_agent` minus arm, in pp, with t-based 95% CIs. Source:
`results/analysis.json`.

| Arm | Val acc (mean ± sd) | Paired Δ (Claude − arm) [95% CI] | p | W/T/L |
|---|---|---|---|---|
| `claude_agent` | 92.38 ± 0.18 | – | – | – |
| `frozen_agent` | 92.38 ± 0.18 | +0.00 [+0.00, +0.00] | 1 | 0/10/0 |
| `static_adamw` | 92.38 ± 0.18 | +0.00 [+0.00, +0.00] | 1 | 0/10/0 |
| `static_sgd_momentum` | 91.73 ± 0.26 | +0.65 [+0.44, +0.86] | 7e-05 | 10/0/0 |
| `static_lion` | 89.24 ± 0.36 | +3.13 [+2.90, +3.37] | 2e-10 | 10/0/0 |
| `static_muon` | 92.39 ± 0.20 | −0.01 [−0.22, +0.19] | 0.88 | 5/0/5 |
| `rule_based` | 92.37 ± 0.19 | +0.01 [−0.01, +0.03] | 0.37 | 2/7/1 |
| `random_controller` | 89.42 ± 3.96 | +2.96 [+0.15, +5.76] | 0.04 | 8/0/2 |
| `best_val_checkpoint` | 92.38 ± 0.18 | −0.00 [−0.01, +0.00] | 0.34 | 0/9/1 |
| `claude_agent_no_ckpt` | 92.38 ± 0.18 | +0.00 [+0.00, +0.00] | 1 | 0/10/0 |

Agent behaviour:

| | `claude_agent` | `claude_agent_no_ckpt` |
|---|---|---|
| Decisions logged | 70 | 60 |
| Non-default fraction | 0.0 | 0.0 |
| Probes requested | 0 | 0 |
| Mean latency / tokens per decision | 7.6 s / 25.3k | 7.0 s / 25.1k |

The static AdamW, SGD, Lion and Muon runs are bit-identical to v1, because training is deterministic per seed. The
`claude_agent` behaviour also repeated v1 (50/50 `continue`) under the new prompt and with more decision points.

![curves](figures/cifar10_val_curves_and_gains.png)

### 5.2 D2: untuned starts (5 paired seeds each)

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
- **H1 (beat the best static optimizer at equal compute): not supported.** On the tuned start the agent reproduces
  static AdamW exactly. AdamW and Muon are statistically tied (±0.2 pp), so the ranking against the "best static" arm is
  a coin flip.
- **H2 (agent decisions add value over the frozen harness): not supported on the tuned start, supported on untuned
  starts.**
  - Tuned start: gain exactly 0, because no non-default actions were taken.
  - D2b: +0.98 pp, 5/5 seeds, p = 0.003.
  - D2a: +3.5 pp in v1, and +0.37 pp (n.s.) in v2.
  The rule-based controller never helps: halving the LR on a plateau is the wrong move when the LR is too low.
- **H3 (Claude is not inert, unlike the earlier Qwen-7B controller): supported conditionally.** Claude intervenes
  decisively when the report reveals a gap to the sweep table, and abstains otherwise. On the tuned start this abstention
  was correct relative to what random actions (−3 pp) and the rule controller (±0) achieve. But a stronger *no-op*
  baseline would be needed to rule out that some intervention could have helped there.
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
  - `results/v1_previous/` (archived v1 logs).

## References
Jordan et al., airbench and Muon. Chen et al. 2023, Lion. Loshchilov & Hutter, AdamW. Interactive Training (2025). LLMZero.
AgentHPOBench. The full list is in `literature_review.md` and `papers/README.md`.
