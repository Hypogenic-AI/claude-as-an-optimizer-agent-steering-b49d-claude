# Claude as an Optimizer Agent: Steering Training from Dynamics and Checkpoints

> **Note on numbers.** This run is in scoring mode. The scored metric (held-out CIFAR-10 *test* accuracy) is measured
> independently by the post-run scorer from `results/cifar10_runs.json` and the checkpoints in `results/ckpt/`. We never
> touched the test split. Every accuracy in this report is on the **5,000-image validation split carved from the
> training set**. These are the same numbers the agent and controllers saw when deciding. They are not the scored metric.

## 1. Executive Summary
**Question.** At equal total training compute, can Claude (Opus 5.5 via `claude -p`) steer a CIFAR-10 training run better
than tuned static optimizers? It inspects the training dynamics and checkpoints at decision points, may run budgeted probes,
and can switch optimizers, change LR/WD/schedule, roll back or branch, average checkpoints, or stop.

**Finding 1: no gain over a tuned recipe (H1/H2 not supported).** In the main experiment (10 paired seeds), Claude
started from the best tuned static recipe (AdamW, lr 4e-3). It chose `continue` at **all 50 decision points** (0% non-default
actions, no probes). Its final models are therefore bit-identical to the frozen-agent and static-AdamW runs. Paired gain vs
frozen agent is exactly 0. Against the strongest static optimizer on validation (Muon, lr 0.2) the paired gain is −0.01 pp
(95% CI −0.22 to +0.19, 5 wins / 5 losses). Claude's logged rationales are consistent and sensible: the curves were healthy
and the recipe was already swept, so it did not want to spend probe compute or disturb the annealing phase.

**Finding 2: Claude is not inert, and fixes broken runs (H4 supported).** In a second experiment the run started from a
deliberately mis-specified recipe (SGD-momentum with lr 10× below tuned). At the first decision point Claude intervened in
**5/5 seeds**, mostly by switching to Muon at about the tuned LR. In one seed it first raised the SGD LR. That caused a
crash (val 0.81 → 0.38), which Claude diagnosed at the next decision ("momentum state … wrecked the model"), and it then
*branched from the pre-crash checkpoint* to Muon. Final validation accuracy was **+3.5 pp** over the frozen agent (95% CI
+3.2 to +3.9, 5/5 wins) and over the rule-based controller. This matches the tuned static recipes (−0.03 to +0.08 pp)
under the same total budget.

**Implication.** On a well-tuned CIFAR-10 recipe, a careful LLM controller rationally does nothing. There is little
headroom (about 0.1–0.2 pp, consistent with AgentHPOBench), and Claude does not chase noise. Its value shows up when the
recipe is wrong. There it acts like a practitioner: it diagnoses the problem from curves and the tuning table, recovers by
rollback/branch, and closes the gap to tuned static recipes without a new sweep. We found no evidence that it *beats*
strong static optimizers.

## 2. Research Question & Motivation
Hypothesis: an LLM agent that sees in-run dynamics and checkpoints can choose next-segment optimization configurations
better than a fixed recipe at equal compute. Prior work lacks compute-matched, paired-seed tests against *tuned*
AdamW/SGD/Lion/Muon with rich actions. Interactive Training uses narrow actions, and LLMZero has single seeds
(see `literature_review.md`). An earlier attempt with a 7B open model was inert. Here the controller is Claude itself.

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
| Muon (conv filters; AdamW at 0.02× LR for rest) | 0.025 … 0.2 | 0.2 (grid edge) | 0 | 0.9250 |

**Segmented harness and decision points.** Decisions happen at 20/40/60/80% of the budget, and a final model-selection
decision happens at the end. A checkpoint (weights + optimizer state + val scores) is saved at every decision point.
The agent receives a text report with:
- the per-epoch curve (train/val loss and accuracy, LR, mean gradient norm);
- per-layer weight norm, relative update over the segment, and mean gradient norm;
- the current optimizer and schedule, and the applied-action history;
- the tuned static table;
- the checkpoint list with validation scores.

Actions are `continue`, `set_lr`, `set_wd`, `set_schedule` (shape and early end), `switch_optimizer` (fresh state plus
10-step ramp), `rollback`, `branch` (rollback plus new optimizer), `average` (+BN recompute) and `stop`. The final
decision is current / any checkpoint / average. Before deciding, the agent may request up to 2 probes: a look-ahead of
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

**D2: mis-specified start** (5 seeds). This is the same harness, but it starts from SGD-momentum lr 0.02 (10× below
tuned) with arms `claude_misspec`, `frozen_misspec` and `rule_misspec`. Results are in `results/misspec/`, and these runs
are not part of the scored manifest.

**Statistics.** We use per-seed paired differences (pp), mean with a t-based 95% CI, a paired t-test, and win/tie/loss
counts.

**Hardware.** NVIDIA A100 80GB (DSI Slurm `general` partition), one GPU per seed. Python 3.12.3, torch 2.15.0+cu132,
and `TORCHDYNAMO_DISABLE=1` (no compile). Each training run takes about 18 s, and each Claude call 5–11 s (mean 6.8 s,
about 24.6k tokens, mostly cached system context).

## 5. Results (validation split, not the scored test metric)

### 5.1 Main experiment (10 paired seeds)
| Arm | Val acc mean ± sd (%) | Paired Δ (claude_agent − arm), pp [95% CI] | W/T/L |
|---|---|---|---|
| claude_agent | 92.38 ± 0.18 | — | — |
| frozen_agent | 92.38 ± 0.18 | 0.00 [0.00, 0.00] | 0/10/0 |
| static_adamw | 92.38 ± 0.18 | 0.00 [0.00, 0.00] | 0/10/0 |
| static_muon | 92.39 ± 0.20 | −0.01 [−0.22, +0.19] | 5/0/5 |
| static_sgd_momentum | 91.73 ± 0.26 | +0.65 [+0.44, +0.86] | 10/0/0 |
| static_lion | 89.24 ± 0.36 | +3.13 [+2.90, +3.37] | 10/0/0 |
| rule_based | 92.38 ± 0.18 | 0.00 (never triggered) | 0/10/0 |
| random_controller | 91.37 ± 1.60 | +1.00 [−0.22, +2.23] | 8/0/2 |
| best_val_checkpoint | 92.38 ± 0.18 | 0.00 (last ckpt always best) | 0/10/0 |
| claude_agent_no_ckpt | 92.38 ± 0.18 | 0.00 | 0/10/0 |

Agent behaviour: 50/50 decisions were `continue` (non-default fraction 0.0) and 0 probes were requested. The
no-checkpoint agent likewise chose `continue` at 40/40 decisions. A typical rationale (seed 0, 80% budget) read: the run
is on track, the gap between train and validation is moderate and shrinking, and averaging with earlier high-LR
checkpoints would likely hurt and costs compute, so Claude let the schedule anneal unchanged. At the final decision it
noted that averaging was impossible (0 budget left) and that every earlier checkpoint was worse.

![curves and gains](figures/cifar10_val_curves_and_gains.png)

### 5.2 D2: mis-specified start (SGD lr 0.02; 5 paired seeds)
| Arm | Val acc mean (%) | Paired Δ claude − arm (pp) |
|---|---|---|
| claude_misspec | 92.46 | — |
| frozen_misspec | 88.94 | +3.52 [+3.17, +3.87], 5/0/0, p<1e-4 |
| rule_misspec | 88.88 | +3.58 [+3.11, +4.05], 5/0/0 |
| static_adamw (tuned, same seeds) | — | +0.08 |
| static_muon (tuned, same seeds) | — | −0.03 |

Non-default fraction was 0.24 (6/25 decisions). The breakdown:
- 4 seeds switched to Muon (lr 0.17–0.2) at the 20% decision;
- 1 seed tried `set_lr 0.17` on SGD, then `branch` from ck0 to Muon after the resulting crash;
- after its fix, Claude chose `continue` at every later decision.

![misspec](figures/misspec_val_curves.png)

## 6. Analysis & Discussion
- **H1 (beat best static): not supported.** Claude reproduced the tuned AdamW recipe exactly. AdamW and Muon are
  statistically indistinguishable on validation, so the "best static" arm is effectively a coin flip at about ±0.2 pp.
- **H2 (decisions add value over frozen): not supported in the main setting.** The gain is exactly 0 because no
  decisions were taken. The idea is *not refuted*: the agent simply judged that intervention had negative expected value.
  That judgement is defensible. The rule-based controller also never fired, best-val selection always picked the final
  model, and random interventions *hurt* by −1.0 pp on average (one seed −5 pp). So the tuned trajectory has no obvious
  improvement available to these actions.
- **H3 (non-inert, better than random/rule): partially supported.** Claude did better than random in the main experiment
  by not acting (+1.0 pp, 8/10 wins). It acted decisively when there was signal (D2), unlike the earlier inert Qwen-7B
  controller, which kept the default even when it was bad.
- **H4 (recovers from bad recipe): supported**, with a large effect (+3.5 pp, 5/5 seeds). Claude used the tuned-recipe
  table in the report, so this is "steering with knowledge of a prior sweep", not tuning from scratch. The frozen and
  rule-based controllers cannot recover. Halving the LR on a plateau is the wrong move when the LR is too low.
- **Interesting failure and recovery**: raising the SGD LR 8.5× without resetting momentum or adding a ramp caused a loss
  spike. Claude correctly attributed it and used rollback+branch. This is the practitioner behaviour the project aimed to test.
- **Probes went unused.** Across 75 decisions Claude never requested a probe. It reasoned that the evidence was either
  clear (D2) or that probes would not be informative early in training. So the probe and averaging machinery was not
  exercised by the agent. Averaging also needed reserved budget, which no agent run left.
- **Cost**: about 7 s and about 25k tokens (mostly cache reads) per decision, i.e. 5 calls per run. That is negligible
  next to training at this scale, but large relative to an 18-s run.

## 7. Limitations
- With a single small CNN on a 15-epoch budget, the tuned recipe leaves almost no headroom. Settings with more
  instability (longer runs, larger LRs, LLM fine-tuning) might reward intervention more.
- Claude saw the static tuning table. This is realistic, but it means D2 tests "use prior knowledge to fix a run",
  not blind HPO.
- Decisions happen only every 3 epochs (4 points plus final). Finer-grained control was not tested.
- Muon's selected LR is at the edge of its grid, so Muon may be slightly under-tuned.
- Results are on validation (5k images, about ±0.3 pp sampling noise). Test accuracy is left to the scorer.
- **The LLM post-training stage (D3) was not run** within the 1-hour limit, and `results/posttrain_runs.json` is
  therefore not produced. The harness design (segment, report, `claude -p` decision, apply) carries over directly.
- One prompt wording was used. Prompts that push harder toward intervention might change behaviour, but tuning the prompt
  toward non-default actions would bias the test.

## 8. Conclusions & Next Steps
Claude, used as an in-run optimizer controller, is a *conservative, competent practitioner*. On a tuned CIFAR-10 recipe it
does not intervene and so matches, but does not beat, tuned AdamW/Muon at equal compute. When the run is mis-specified, it
reliably diagnoses the problem, switches optimizers and rolls back after its own mistakes, recovering +3.5 pp to tuned-
recipe level. Next steps:
1. LLM post-training where training clearly helps, e.g. GRPO/SFT of a base (non-instruct) model on GSM8K formatting.
2. Settings with real headroom (longer budgets, harder datasets, unstable LRs).
3. Forcing budget reservation so that averaging and probes are actually usable.
4. Comparing against PBT/greedy-branch non-LLM controllers in the D2 setting.

## Reproduction / Files
- `src/cifar_model.py` (scorer interface), `src/harness.py` (trainer, optimizers, compute accounting, actions),
  `src/run_arms.py` (tuning, arms, Claude agent), `src/collect.py` (manifest + analysis), `src/verify_ckpts.py`.
- Slurm: `scripts/slurm/{tune,seeds,misspec}.sbatch`. Job bundles are in `dsi-slurm-artifacts/<JOB_ID>/`.
- Outputs:
  - `results/cifar10_runs.json` (manifest, 100 runs);
  - `results/ckpt/*.pt` (git-ignored);
  - `results/agent_logs/*.jsonl`;
  - `results/runs/*.json` (curves and events);
  - `results/tuning/`, `results/misspec/` and `results/analysis.json`.

## References
Jordan et al. airbench / Muon; Chen et al. 2023 (Lion); Loshchilov & Hutter (AdamW); Interactive Training (2025);
LLMZero; AgentHPOBench. Full list in `literature_review.md` and `papers/README.md`.
