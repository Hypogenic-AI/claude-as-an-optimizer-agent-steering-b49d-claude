# Literature Review: Claude as an Optimizer Agent (steering training from dynamics and checkpoints)

Detailed, quantitative per-paper notes are in `notes/deep_read_A.md` (agent-steering systems), `notes/deep_read_B.md` (LLM curve reading, LLM vs classical HPO, optimizer switching) and `notes/deep_read_C.md` (airbench, LAWA, optimizer benchmarks, AlgoPerf, PBT, CIFAR hyperparameter grids). This file is the synthesis. Paper PDFs are listed in `papers/README.md`.

Search method: the paper-finder service was down, so papers were found by arXiv API keyword search (`scripts/arxiv_search.py`, results in `paper_search_results/arxiv_manual.jsonl`) plus web search. The Semantic Scholar API was rate-limited (HTTP 429).

## 1. Research area overview

The hypothesis sits where four lines of work meet:

1. **LLM agents controlling training.** This includes Interactive Training v1/v2, LLMZero, AgentHPO, AgentHPOBench, and the LLM-for-HPO papers.
2. **Non-LLM online/adaptive training control.** Examples are PBT/PB2, hypergradients, RL-learned LR schedules, AdaLRS, GreedyLR, AOS optimizer switching, and freeze-thaw BO.
3. **Strong static optimizers and fair benchmarking.** This covers AdamW, Lion and Muon, plus three benchmarking studies (AlgoPerf, Fantastic Optimizers, the EPFL LLM-optimizer benchmark) and the airbench CIFAR-10 speedruns.
4. **Checkpoint-level operations.** These are SWA, LAWA and other weight averaging, model soups and merging, WSD/cooldown schedules, and schedule-free methods.

**The specific claim has not been tested: an LLM agent with a rich action space (switch optimizer, re-schedule LR/WD, roll back or branch, average checkpoints, stop) beating well-tuned static optimizers at equal total compute.** Prior agent work either uses a narrow action space with a broken baseline (IT v1), skips compute matching (IT2), or covers only RL post-training hyperparameters with single seeds (LLMZero).

## 2. Key papers

### 2.1 Closest prior work (agent steers a live run)

**Interactive Training (Zhang, Lu, Deng; EMNLP'25 demo; 2510.02297).**
- The agent is o4-mini. It reads text summaries of loss and LR history and can only double, halve or keep the LR.
- It never uses checkpoints.
- Its "win" (val loss ~5.1 vs 5.5) is against a deliberately bad constant LR of 5e-3, one run, no seeds.
- Code: `code/interactive-training` (tag v2.0.2).

**Interactive Training 2 (2607.18314).**
- Typed knobs, explicit control points, and an auditable action journal; the agent (GPT-5.5) plans, acts, then reflects.
- On a Muon+AdamW GPT, val loss improves from 4.797 to 4.429. That figure is the best of 10 fresh rounds against one reference run, so roughly 10× the compute; the authors say it is not a controlled comparison.
- Training pauses while the LLM thinks.

**LLMZero (2606.18388; Amazon; code `code/LLMZero`).** This is the closest work in spirit.
- Setup: Claude Opus proposes GRPO hyperparameter changes **and which checkpoint to resume from** inside a tree search (Qwen3-4B, 4 reasoning tasks). An agentic early-stopper checks runs every 15 minutes, and optimizer state is reset when a run resumes.
- Gains: +1–3 points over random, grid and skill-agent baselines, single seed, on 500-example test sets. These are small and plausibly within noise.
- Ablations:
  - Removing multi-stage checkpoint resume costs **−9.4 points**, the largest effect.
  - Showing the agent only the reward costs −12.
  - Early stopping halted 62% of runs and saved an estimated 40–60% of GPU time.
  - Haiku 4.5 (39.5) fell *below* the default config (44.0), while Opus 4.8 reached 61.5. Backbone strength matters a lot.
- A "skill agent" (Claude Code + Opus 4.6) cost **73× more in API fees** than the search.

### 2.2 Can LLMs read training dynamics?

**Reading the Tea Leaves, Again (2611.30141).**
- Forecasting from the first 20% of a run, Claude Opus 5 has skill 0.70 vs 0.66 for LC-PFN on pretraining curves, and 0.43 vs 0.13 on noisy RL reward curves. LLMs read curves about as well as specialist models.
- Skill collapses on sparsely logged runs, so log densely.
- **Good forecasts do not automatically give better keep/stop decisions**: in most sweeps, forecast-based selection does not beat keeping the current leader.
- LLMs order the effects of described changes correctly (35–36 of 36 pairs) but exaggerate their size 3–7× and misjudge cooldown effects.
- In online failure detection Claude catches only 29% of failures, vs 41% for boosted trees.
- Implication: **check proposed interventions with short branch probes from a checkpoint** rather than trusting the model's predictions.

### 2.3 LLM vs classical HPO

**Can LLMs Beat Classical HPO? (2603.24647).**
- At equal compute, TPE (0.9768 bpb) and CMA-ES beat every LLM agent searching a fixed space, and several LLM agents do worse than random search.
- LLMs struggle to keep track of numbers across trials; their OOM rates are close to random search.
- The **Centaur** hybrid, where CMA-ES shares its internal state with the LLM on 30% of trials, is best (0.9739). Giving the LLM 80% of the trials hurts.

**AgentHPOBench (2607.29626).**
- 30 tasks, including **cifar10_airbench94**.
- Agents beat HPO only when scored on their final (5th) intervention. Scored on the best result found, random search ties GPT-5.5.
- On tuned airbench, interventions changed accuracy by only about 0–0.2 pp. **There is little headroom on a tuned recipe.**

**Older work: AgentHPO, LLM-for-HPO (Zhang et al.), LLAMBO, OPRO.** LLMs help most in small-budget, early or warm-start regimes.

### 2.4 Non-LLM online control (the controllers our agent must beat)

**PBT (1711.09846).**
- Exploit (copy the best weights) plus explore (perturb hyperparameters ×0.8/1.2), at the same population compute.
- Beats random search. Most of the gain comes from selecting branches and discovering LR annealing online.

**PB2** adds a GP-bandit version with guarantees.

**AdaLRS** fits the loss slope, adjusts the LR, and **backtracks** (rolls back) if a change hurts.

**GreedyLR** is a loss-change scheduler.

**AOS (2608.01997).**
- AdamW→SGD-M switching triggered by training-state signals, transferring the momentum state (Adam's bias-corrected m, scaled by the LR ratio).
- It ramps the LR over about 400 steps and enforces a minimum dwell time with hysteresis.
- Ablations: resetting optimizer state costs −0.9 pp; skipping the ramp costs −0.7 pp.
- The headline gain is only +0.4 pp, single seed.

**Ephemeral cost of switching optimizers (2610.22650).** AdamW↔Muon switches between training stages cost almost nothing once the LR is re-tuned. Muon is a strong default for SFT, and in GRPO it wants a 2–4× larger LR.

### 2.5 Static baselines and fair comparison

**airbench (2404.00498; `code/cifar10-airbench`).**
- airbench94_muon: 8 epochs, batch 2000, Muon (lr 0.24, mom 0.6, Nesterov) on convs plus Nesterov SGD on biases and head; linear decay to 0; label smoothing 0.2; flip + translate augmentation; TTA. Result: **94.01% in 2.6 s on an A100**.
- Legacy airbench94: Nesterov SGD, triangular LR, Lookahead.
- Per-run std is **~0.13%**, so detecting a 0.1–0.2 pp effect needs dozens of seeds.

**Fantastic Pretraining Optimizers (2509.02046).**
- Against a properly tuned AdamW, most claimed 2× speedups shrink to ≤1.4× (Muon/SOAP), and to ~1.1× at 1.2B parameters.
- Hyperparameters do not transfer between optimizers: Lion's best WD is ~0.6–0.7 vs 0.1 for AdamW, and its LR is 4–8× smaller.
- **Optimizer rankings flip during LR decay**, so judge at the end of the budget.

**EPFL LLM-optimizer benchmark (2509.01440).**
- Decay the LR to ≤1% of peak; WD 0.1 is a robust default.
- Muon needs WD on its matrices and prefers WSD schedules; AdamW prefers cosine.
- Sign-based optimizers (Lion) need long warmup and a small LR.

**AlgoPerf (2306.07179).**
- The tuning protocol counts as part of the algorithm. Compare on time-to-target or accuracy-at-budget, with equal, stated tuning budgets (e.g. 20 quasirandom trials × 5 studies).
- An in-run adaptive agent fits the "self-tuning" ruleset.
- On CIFAR WRN, small workload changes flip the ranking: Nesterov error goes from 3.76% to 7.26%, and warmup fixes it.

**No Train No Gain (2307.06440).** Efficiency tricks vanish once budgets are matched fairly.

### 2.6 Checkpoint operations

**SWA (1803.05407).** Averaging along a cyclic or high-constant-LR trajectory leads to wider optima; requires a BN update afterwards.

**LAWA (2306.03241, 2209.14981).**
- Averaging the last ~5 checkpoints acts as a free stand-in for LR decay.
- Gains are large mid-run or at high LR and small after a full decay.
- It fails before checkpoints become linearly mode-connected; SWA started early diverges.

**Model soups and pretraining merging (2203.05482, 2505.12082).** Merging checkpoints from the constant-LR phase matches the annealed model.

**WSD and the river-valley view (2404.06395, 2410.05192).**
- A constant LR followed by a short cooldown can be branched from any checkpoint. This is the natural "branch and cool down to evaluate" primitive for an agent.

**Anytime pretraining (2602.03702)** and **Schedule-Free (2405.15682).** Horizon-free schedules plus averaging are strong no-schedule baselines.

## 3. Common methodologies

| Approach | Papers |
|---|---|
| Text/plot summaries of curves fed to an LLM, which outputs discrete knob changes | IT v1/v2, LLMZero, AgentHPOBench |
| Tree search or branching over checkpoints | PBT, PB2, LLMZero |
| Short probe runs to judge an intervention | LLMZero early-stopper, AdaLRS backtracking |
| Optimizer-state transfer when switching optimizers | AOS (momentum carry plus LR ramp) |
| Tail averaging or merging as a free LR-decay substitute | LAWA, SWA, merging |

## 4. Standard baselines (must include)

1. **Well-tuned static optimizers, each tuned separately at the same step budget and for the same metric:**
   - SGD-Nesterov and Muon: the known-good airbench recipes.
   - AdamW and Lion: our own grid sweeps, using the starting grids in `notes/deep_read_C.md`.
2. **Best-of-4 static (oracle) baseline.**
3. **Static + LAWA/EMA tail averaging.** It is nearly free, so the baseline gets the same trick.
4. **Mechanical controllers at equal total compute:**
   - a PBT/greedy branch-and-select controller;
   - a rule-based controller (ReduceLROnPlateau, AdaLRS-style backtracking, AOS-style switching);
   - a **random-action controller** using the same action space and the same probe budget.
5. **Classical HPO at the same total compute:** TPE/ASHA. Harnesses exist in AgentHPOBench and autoresearch-automl.

## 5. Evaluation metrics

- **Final test accuracy** (CIFAR-10, with and without TTA) at a fixed total gradient-step/FLOP budget. **All** agent compute counts: discarded branches, probes, and BN recompute. Report mean ± 95% CI over ≥10–20 paired seeds, plus a paired t-test or Wilcoxon test.
- **Steps to a target accuracy** (AlgoPerf-style, e.g. 94% on airbench) as a secondary metric.
- **Robustness:** final accuracy when starting from a mis-specified or default recipe (LR ×10, no warmup, wrong optimizer).
- **LLM post-training:** GSM8K test exact-match accuracy (with a held-out val split for the agent), and val loss for SFT.
- **Agent cost:** number of decisions, tokens, wall-clock latency, and a breakdown of actions taken.
- **Selection must use val only.** Report test only for the final deployed checkpoint, scored as best-deployed rather than best-seen.

## 6. Datasets in the literature

- **CIFAR-10**: airbench, AlgoPerf WRN, AOS, SWA, AgentHPOBench.
- **GSM8K/MATH**: GRPO post-training (DeepSeekMath, AgentHPOBench's verl task).
- **FineWeb/C4/OpenWebText**: pretraining optimizer benchmarks.
- **Reasoning tasks**: LLMZero (ChemCoT, SSMR, WildSci, ...).

## 7. Gaps and opportunities

1. **No equal-compute, multi-seed test of an LLM agent against well-tuned static optimizers.** Nobody has run this on supervised vision.
2. **Optimizer switching as an agent action has not been studied.** Neither has checkpoint averaging as an agent action, nor rollback combined with a re-scheduled LR.
3. **The value of in-run control has not been separated from the value of search across runs.** In LLMZero and IT2 the gains could come from best-of-N selection.
4. **Little is known about when steering helps.** Evidence suggests ~0 headroom on tuned recipes and real headroom on mis-specified or new workloads. That makes "steering as a substitute for tuning", counting tuning compute in the budget, the most promising framing.

## 8. Research directions: scoring and pruning (DIRECTION BUDGET = 3)

Scores run 1–5 on four criteria: literature evidence (Lit), relevance to the hypothesis (Rel), expected information gain (Info) and feasibility (Feas).

| # | Direction | Lit | Rel | Info | Feas | Total | Decision |
|---|---|---|---|---|---|---|---|
| D1 | **In-run Claude steering on CIFAR-10 (airbench net), full action space, equal-step budget** vs tuned AdamW/SGD-M/Lion/Muon, LAWA-augmented static, and PBT/greedy/random-action controllers | 4 | 5 | 5 | 5 | **19** | **KEEP (primary)** |
| D2 | **Steering vs tuning ("self-tuning")**: the agent starts from a default or mis-specified recipe (wrong LR/optimizer, no warmup, a harder variant such as label noise or a smaller budget) and must recover in-run. Compared against static optimizers whose *tuning* compute is counted (AlgoPerf-style) | 4 | 5 | 5 | 4 | **18** | **KEEP** |
| D3 | **LLM post-training steering**: Qwen2.5-0.5B-Instruct on GSM8K (SFT and/or GRPO), agent steering vs tuned static AdamW/Muon at equal steps | 4 | 5 | 4 | 3 | **16** | **KEEP (stage 2; required by the hypothesis)** |
| D4 | Ablation of action types (LR-only vs + switch vs + rollback vs + averaging) | 3 | 4 | 4 | 4 | 15 | Pruned as a direction; fold a small ablation into D1 if budget allows |
| D5 | Centaur-style hybrid: Claude advising PBT/CMA-ES | 4 | 3 | 3 | 3 | 13 | Pruned: shifts the question to HPO across runs |
| D6 | LLM-as-HPO across fresh runs (no in-run control) | 5 | 2 | 2 | 4 | 13 | Pruned: well studied, and classical HPO already wins |
| D7 | Using a trained curve forecaster (TeaReader/LC-PFN) as the controller | 3 | 2 | 3 | 3 | 11 | Pruned: off-hypothesis (not Claude) |
| D8 | Steering LLM pretraining (GPT-2-small/FineWeb) | 4 | 3 | 4 | 1 | 12 | Pruned: compute-infeasible to do at fair scale with seeds |
| D9 | Learned optimizers (VeLO) as a baseline | 2 | 2 | 2 | 2 | 8 | Pruned |

## 9. Recommendations for our experiments

### Recommended datasets
- **CIFAR-10** via `datasets/cifar10_airbench`, with a 45k train / 5k val split (the agent sees val only).
- **GSM8K** for stage 2, with Qwen2.5-0.5B-Instruct (`models/`).

### Recommended training substrate
airbench94 network (`code/cifar10-airbench`). Runs take ~3–4 s each for an 8–10 epoch budget, which allows many seeds. Also consider a longer budget (e.g. 30–40 epochs, or a ResNet-18) so there is more room for in-run decisions.

Required code changes:
- resumable segments;
- fp32 master weights for AdamW/Lion;
- in-memory checkpoints that include RNG and loader state;
- BN recompute after averaging;
- `TORCHDYNAMO_DISABLE=1`.

### Agent action space and safeguards
- **Actions:**
  - `set_lr_schedule` (rescale, cooldown now, warm restart);
  - `set_wd`;
  - `switch_optimizer` among AdamW, SGD-M, Lion and Muon, with AOS-style state transfer plus an LR ramp;
  - `rollback(ckpt)`;
  - `branch(k probes, n steps)` — this costs budget;
  - `average(ckpts)`, followed by a BN update;
  - `stop`.
- **Control points:** every ~5–10% of the budget.
- **Observations:** dense train/val loss and accuracy, grad norm, update/param ratio, current hyperparameters, checkpoint list, remaining budget. Add plain-text metric descriptions (LLMZero showed these matter).
- **Branch comparisons** should come after a short cooldown, because raw mid-run loss is biased toward high LR.

### Compute accounting
Count every forward/backward step on every branch. The tuning compute of static baselines is reported separately (D1) or counted (D2).

### Statistics
- ≥10 paired seeds per arm for the agent; ≥20–50 for the cheap baselines.
- Report a 95% CI. Effects under ~0.1 pp are not detectable.

### Practical note on Claude's role
No `ANTHROPIC_API_KEY` is set in this environment. The experiment runner (itself Claude) can act as the agent directly. Training pauses at control points and writes a JSON/plot summary; Claude reads it and writes a decision file; training resumes. For cheaper controls and many seeds, also run a scripted heuristic controller and the random-action controller. Log Claude's decisions and rationales for transparency, and be explicit that decisions made by the runner agent are not blind to experiment design (a potential bias).
