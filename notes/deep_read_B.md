# Deep Read B: LLM agents vs. HPO, loss-curve prediction, and optimizer switching

Papers (all read chunk-by-chunk from `papers/pages/`, 3 pages per chunk):
1. 2608.01997 AOS: Adaptive Optimizer Switching (rule-based AdamW/Lion/SGD-M switching, CIFAR)
2. 2610.22650 The Ephemeral Cost of Switching Optimizers Across LLM Training Stages (AdamW <-> Muon)
3. 2603.24647 Classical HPO vs. LLM autoresearch agents
4. 2607.29626 AgentHPOBench
5. 2611.30141 Can LLMs predict LM training runs from logs?

---

## 1. AOS: Adaptive Optimizer Switching via Training-State Signals (Pandey et al., Qualcomm, arXiv 2608.01997, Aug 2026; 6 pp)

**Question.** Can a lightweight online controller that reads gradient-space signals switch among {AdamW, SGD-M, Lion} mid-training and beat each optimizer alone (faster convergence + better final accuracy)?

**Method (AOS-R, rule-based; AOS-L = small learned MLP).**
- Every T_eval=200 steps computes six signals: (S1) gradient-noise proxy GNS = ||g_a-g_b||^2/(||g_a||^2+||g_b||^2) from two micro-batches; (S2) Hutchinson Hessian-trace (m=5 Rademacher probes); (S3) loss stagnation dL over 200 steps < 1e-4; (S4) update-stability ratio ||dtheta||/||grad||; (S5) GSI = (EMA ||g||)^2 / EMA ||g||^2; (S6) LIR = current 200-step loss descent / initial descent.
- Policy: AdamW if high GNS or t/T<0.15; SGD-M if high curvature (>2x running median trace) or stagnation or rho>5 or t/T>=0.65 or LIR<0.05 (with t/T>=0.6); else Lion. Note the hard-coded fraction-of-run rules: much of the "adaptivity" is effectively a schedule.
- Anti-thrash: hysteresis H=3 consecutive evals; minimum dwell D_min (4,000 steps ~10 epochs; recommend D_min >= 2.5% of T); adaptive dwell, backoff, SGD-M grace period until t/T>=0.52.
- **State transfer at switch:** AdamW->SGD-M: velocity u = (eta_SGD/eta_Adam) * m_hat (bias-corrected first moment, LR-ratio scaled). AdamW<->Lion: Lion buffer c <- m_hat (and back). SGD-M->Lion: c = (eta_SGD/eta_Lion) u. Second moment is discarded when leaving AdamW.
- **LR continuity bridge:** if LR ratio between optimizers >8x, linear ramp of incoming LR over 400 steps. Each optimizer keeps its own private schedule step counter.
- Theory: convergence bound T <= 2(L0-L*)/(c_min eps) + S*D_min (S = #switches; empirically S<=4).

**Setup.** CIFAR-10: ResNet-32, DenseNet-BC-100, PyramidNet-110, SE-ResNet-32; CIFAR-100: ResNet-50 instead of ResNet-32 (+ WRN-28-10 for the headline/ablations). 200 epochs, batch 128, AutoAugment, **seed 42 only** for main table. Baselines: SGD-M, AdamW, Lion, SWATS with "published HPs validated by grid search". Metrics: best top-1; steps to 95% of each method's own best acc relative to AdamW.

**Key results.**
| Model/Data | AdamW | SGD-M | Lion | SWATS | AOS-R |
|---|---|---|---|---|---|
| ResNet-32 C10 | 91.8 | 93.2 | 92.5 | 92.6 | 94.1 |
| DenseNet-BC C10 | 94.8 | 95.0 | 94.8 | 94.8 | 95.3 |
| PyramidNet-110 C10 | 95.4 | **95.7** | 95.1 | 95.2 | 94.7 |
| ResNet-50 C100 | 81.1 | 81.9 | 80.7 | 81.3 | 82.0 |
| PyramidNet-110 C100 | 76.6 | **77.8** | 77.0 | 77.1 | 76.9 |
- Best on 6/8, mean +0.4 pp over best baseline (range +0.1 to +0.9); fails on PyramidNet (-1.0/-0.9 pp vs SGD-M) because the curvature trigger fires at epoch 35 instead of 130.
- Speed: 0.77-0.82x AdamW steps to 95%-of-own-best (mean 0.80x). WRN-28-10/C100: 78% top-1 at epoch 81 vs AdamW 109, SGD-M 143, SWATS 113, Lion 96. Trajectory on WRN-28-10: exactly 2 switches, AdamW->Lion at ep 30, Lion->SGD-M at ep 130.
- Ablations (WRN-28-10/C100, 3 seeds; full = 82.2+-0.2): naive optimizer-state reset (zero init) 81.3+-0.3 (-0.9 pp, 15% slower; 0.5-1.1 pp across all 8 benchmarks); no LR bridge 81.5 (-0.7 pp; 3.1x larger loss spike at Lion->SGD-M, ~16x LR ratio); D_min=1,000 81.2 (thrashing); no hysteresis 81.4; AdamW->SGD-M without Lion 81.7; learned AOS-L 82.3. Signal overhead <=2.5% wall-clock.

**Equal compute?** Same 200 epochs for all methods; but final-accuracy gains are tiny (0.1-0.9 pp) and single-seed, compared with seed noise of ~0.2-0.5 pp. Baselines are "published HPs + grid search", not a fresh per-architecture HPO with equal budget. The SGD-M baseline oscillating ~22 pp below AdamW at epoch 100 on WRN-28-10 suggests a poorly tuned/unscheduled SGD-M (a well-tuned SGD-M+cosine on WRN-28-10 CIFAR-100 normally reaches ~81-82%), so convergence-speed claims vs SGD-M are suspect.

**Limitations / red flags.** Single seed for main table; several internal inconsistencies (ablation "Bridge (R=8)" row shows 81.2 vs full 82.2; WRN-28-10 not in main table; ResNet-32 C10 AdamW at 91.8 is low). Thresholds hand-calibrated; ImageNet/GLUE "in progress". No code link given.

**Code.** None listed.

**Implications for our design.**
- The most useful content is the **switching mechanics**, which we should copy: carry over first-moment/momentum buffers with LR-ratio scaling (u = eta_old/eta_new * m_hat style), ramp LR over a short bridge (a few hundred steps) when the effective step size changes a lot, per-optimizer schedule counters, minimum dwell (>= ~2.5% of run) and hysteresis to prevent thrash. Their ablation suggests naive state reset costs ~1 pp and LR discontinuity ~0.7 pp on CIFAR-100 -- our agent's "switch optimizer" action must implement this or it is handicapped.
- The candidate signals (gradient noise scale, Hutchinson trace, LIR, GSI, update/grad ratio) are cheap to log; we can expose them to the agent as telemetry in addition to loss/accuracy curves.
- Their gains over baselines (~0.4 pp) are within the range that a properly tuned single optimizer + cosine schedule can erase. Our baseline must be a genuinely tuned SGD-M (nesterov, cosine/one-cycle, WD 5e-4) -- otherwise "switching helps" is an artifact. AOS-R is also a natural **non-LLM adaptive baseline** for our agent (rule-based switching controller).
- Hard-coded "t/T>=0.65 -> SGD-M" indicates much of the benefit could be reproduced by a fixed AdamW->SGD schedule (SWATS-like); include a "fixed-schedule switch" ablation to separate agent judgment from schedule.

---

## 2. The Ephemeral Cost of Switching Optimizers Across LLM Training Stages (Zhao, Wertheimer, Sharma, Panda, Liang; MIT / MIT-IBM; arXiv 2610.22650v2, Nov 2026)

**Question.** Is there a real performance penalty for using a different optimizer (AdamW vs Muon) in post-training (CPT/SFT/RLVR) than in pretraining, once hyperparameters are tuned and seeds are averaged?

**Method.** Pretrain 1.2B (non-embedding) Llama-3 models (32 layers, d=1536) from scratch at 1x Chinchilla (24B tokens, 23,042 steps, 1M tokens/step) and 8x Chinchilla (193B tokens), using HPs from Wen et al. 2026 ("Fantastic pretraining optimizers"). **Mixed optimizers:** at each step pick a Muon update with probability p in {0, .1, .25, .5, .75, .9, 1}, else AdamW; Muon update is RMS-matched (0.2*sqrt(max(m,n))*NS5(B)) so a common LR works for both. Then CPT (on PT data) and SFT (Tulu-3 mixture, 2 epochs) with independently varied p -> 7x7 grid, 3 seeds/cell. Two-way ANOVA-style decomposition X_ij = mu + alpha_i (PT) + beta_j (SFT) + gamma_ij (interaction). Also SFT of open-weight AdamW-pretrained models (Llama2-7B, Qwen2.5-7B, Qwen3-1.7/4/8/14B), and GRPO math RLVR (NuminaMath 35k problems, 256 prompts x 4 rollouts, 272 steps, veRL) on 1.2B 8x models and Qwen3-1.7B/4B. LR swept per (PT-opt, post-opt) cell, selected by held-out val loss (SFT/CPT) or held-out MATH-4500 accuracy (RL).

**Benchmarks.** MMLU, BBH, GSM8K, MATH, HumanEval, MBPP (SFT); MATH-500, OlympiadBench (RL); forgetting = change in held-out PT val loss / SFT val loss / 6-task avg (HellaSwag, TruthfulQA, MMLU, IFEval, Winogrande, HumanEval).

**Key results.**
- Pretraining C4 val loss (1x): AdamW 2.9426, any Muon mixing p>=0.1 ~2.902-2.907, Muon 2.8947; 8x: AdamW 2.8011 vs Muon 2.7375.
- SFT grid: interaction residuals gamma range -0.6..+0.3 (AdamW/AdamW diagonal -0.2, Muon/Muon +0.2), comparable to seed noise (~0.2-0.8), vs SFT-optimizer main effect -0.9..+0.7. Column effect increases monotonically with Muon fraction in SFT. Avg of 6 benchmarks (1x): AdamW-PT: AdamW-SFT 15.8+-0.4 vs Muon-SFT 17.2+-0.6; Muon-PT: 17.0 vs 18.8. At 8x: AdamW-PT 22.0 vs 21.9 (no gap); Muon-PT 24.7 vs 27.6.
- CPT: with a **fixed LR (5e-5)**, matched optimizers show favorable interaction; **once LR is tuned per cell the switching cost disappears** -> "switching costs, when they appear, may stem from hyperparameter mismatch". Optimal post-training LR depends on the PT optimizer (Muon-PT prefers 8e-4 vs 4e-4 for AdamW-SFT; CPT 1e-4 vs 5e-5).
- Forgetting: matched optimizers do reduce forgetting (PT val loss increase after SFT: AdamW/AdamW +0.49 vs AdamW-PT/Muon-SFT +0.73; Muon-PT ~+0.36-0.39 regardless) but this doesn't translate to benchmark scores.
- Open-weight SFT (3 seeds): Muon >= AdamW in 5/6: Llama2-7B 41.19 vs 38.21; Qwen2.5-7B 68.42 vs 67.76; Qwen3-1.7B 59.00 vs 58.17; 4B 71.24 vs 70.67; 8B 73.71 vs 74.14; 14B 78.40 vs 78.34 (Qwen gaps within noise).
- GRPO: comparable. Qwen3-1.7B MATH-500 AdamW 77.8+-1.6 vs Muon 78.2+-0.6; OlympiadBench 40.6 vs 43.1; Qwen3-4B MATH-500 85.2 vs 85.2. Muon needs 2-4x larger LR in GRPO (Qwen3-1.7B: 1.41e-6 vs 5.66e-6). Update RMS AdamW ~0.20-0.25 vs Muon ~0.17-0.18. Muon dW stable rank 359-656 vs AdamW 5-19. Forward KL from init predicts forgetting better than LR or ||dW||.

**Equal compute?** Yes within each comparison: same steps/tokens, per-optimizer LR sweep, 3 seeds. Note the "switch" here is at stage boundaries (fresh optimizer state, new warmup), not mid-run with state transfer.

**Limitations.** Only AdamW and Muon; 1.2B scale for the from-scratch grid; mixing is stochastic per-step interleaving rather than a hard switch; RL is short (272 steps) and math-only; benchmarks at 1.2B are near floor (MATH 2-5%).

**Code.** "Our code is released here" (hyperlink in PDF; URL not printed in text).

**Implications for our design.**
- For the LLM post-training phase: an agent's "switch AdamW->Muon" decision is low-risk *if* the LR is re-tuned at the switch; the main hazard of switching is **LR/hyperparameter mismatch**, not the optimizer per se. So the agent's switch action should come with an LR re-calibration (e.g., RMS-matched Muon with 0.2*sqrt(max(m,n)) scaling lets you reuse the AdamW LR; for GRPO expect Muon to want 2-4x larger LR).
- Seed noise on SFT benchmark averages is ~0.2-0.8 pts at 1-2B scale; any agent-vs-baseline claim in post-training needs >=3 seeds and must exceed that.
- Muon in SFT is a strong static baseline (often +0.5-3 pts over AdamW); our static-baseline set for LLM post-training should include tuned Muon SFT.
- Track forward KL / held-out PT loss as forgetting telemetry the agent can see.

---

## 3. Can LLMs Beat Classical Hyperparameter Optimization Algorithms? A Study on autoresearch (Ferreira, Wobbe, Krishnakumar, Hutter, Zela; ELLIS Tuebingen / Freiburg; arXiv 2603.24647v5, Apr 2026)

**Question.** On Karpathy's *autoresearch* task (tune a ~50M-param nanochat GPT trained for 5 min), do LLM-based HPO agents beat classical HPO under the same compute budget? Can a hybrid do better?

**Setup.** Optimizee: nanochat decoder (Muon+AdamW), FineWeb/climbmix, metric val_bpb (lower better); each trial = 5 min on one H200 (VRAM capped at 80 GB); every method gets **24 h cumulative training time x 3 seeds**; **LLM inference time excluded** from wall-clock. Starting config = Karpathy default (val_bpb ~0.991). Search space = 14 HPs auto-extracted by AST (DEPTH, ASPECT_RATIO, HEAD_DIM, batch sizes, 4 LRs (embedding/unembedding/matrix/scalar), WEIGHT_DECAY, WARMUP_RATIO, WARMDOWN_RATIO, FINAL_LR_FRAC, WINDOW_PATTERN). OOM trials scored val_bpb=100.
Methods (9): classical TPE, CMA-ES, SMAC, Random; LLM: LLAMBO (Optuna port), LLAMBO (Paper reimpl.), Karpathy Agent (14 HPs, JSON in fixed space), Karpathy Agent (Code; rewrites train.py freely); hybrid **Centaur** = CMA-ES that on 30% of trials hands the LLM its mean mu, step size sigma, covariance C, top-5 configs and last 20 trials; LLM may override (does so 95-100%), CMA-ES updates on all results. LLMs: Qwen3.5-0.8B/27B (self-hosted, thinking off, T=0.7), Gemini 2.5 Flash / 3.1 Flash-Lite / 3.1 Pro, Claude Opus 4.6.

**Key results (best val_bpb, mean+-std over 3 seeds; 27B unless noted).**
| Method | best val_bpb | OOM% |
|---|---|---|
| Centaur [Opus 4.6] | **0.9739+-0.0012** | 17 |
| Centaur [Qwen 27B] | 0.9763+-0.0005 | 15 |
| Centaur [Qwen 0.8B] | 0.9766+-0.0008 | 13 |
| TPE | 0.9768+-0.0019 | 11 |
| KA (Code) [Opus 4.6] | 0.9770+-0.0027 | 5 |
| SMAC | 0.9778+-0.0020 | 36 |
| CMA-ES | 0.9785+-0.0036 (best seed 0.9741, worst 0.9829) | 16 |
| KA (Code) [Qwen 27B] | 0.9814+-0.0046 | 12 |
| KA (Code) [Gemini 3.1 Pro] | 0.9826+-0.0004 | 3 |
| LLAMBO (Paper) | 0.9862 | 48 |
| Random | 0.9873 | 56 |
| LLAMBO (Optuna) | 0.9882 | 61 |
| KA (14 HPs) | 0.9904 (barely moves from default) | 1 |
| KA (Code) [Qwen 0.8B] | 0.9910 | 19 |
- **Within a fixed search space classical HPO beats all pure-LLM methods**; several LLM methods are worse than random search. LLM agents in the fixed space are overly conservative (KA-14HPs has lowest diversity, spread 0.035 vs TPE 0.196) or fail to learn OOM regions (LLAMBO 48-61% OOM ~ random 56%) -> "LLMs struggle to track optimization state across trials".
- Free code editing is the only competitive pure-LLM mode, and needs model scale (0.8B 0.9910 -> 27B 0.9814 -> Opus 4.6 0.9770, still short of TPE 0.9768). Classical methods reach a similar config ~4x faster than KA-Code(27B). Gemini 3.1 Flash-Lite crashes the training script in 87-94% of code edits.
- Hybrid wins: LLM trials were 32% of trials but contributed 25% of incumbent improvements; Centaur cuts CMA-ES cross-seed std 0.0036 -> 0.0005. LLM-ratio ablation: best at r=0.1-0.5 (0.9744-0.9748); r=0.8 collapses (0.9849 for 0.8B; 0.9902 for 27B, worse than CMA-ES alone). "The LLM is most effective as an occasional informed perturbation, not the primary search driver."
- Qualitative: LLM overrides inject domain knowledge (power-of-2 batch sizes, memory-efficient attention pattern, nudging LR into good region).
- Note: absolute differences are small (0.9739 vs 0.9768 = 0.003 bpb), comparable to 1-2 std.

**Equal compute?** Yes for training compute (24 h training per method, 3 seeds); LLM inference excluded (favours LLM methods). Per-trial HPO (each trial a full 5-min run) -- *not* intra-run control.

**Limitations.** Single task, small model, short 5-min runs; no multi-fidelity classical baselines (Hyperband/BOHB/ASHA excluded); LLMs have no tools; few seeds; frontier runs partially truncated.

**Code / prompts.** https://github.com/ferreirafabio/autoresearch-automl (prompts verbatim in App. A.11; demo https://ferreirafabio.github.io/autoresearch-automl).

**Implications for our design.**
- Strong warning: **well-tuned classical HPO (TPE/CMA-ES) is a hard baseline** and pure LLM agents often lose to it at equal training compute. Our static baselines must be tuned by a real HPO procedure (e.g., TPE/ASHA with a budget equal to or reported alongside the agent's budget), and the agent's own compute (including branches/rollbacks it explores) must be charged against the same budget.
- LLMs are weak at maintaining *quantitative state* across many trials but good at injecting priors. Design implication: give Claude **explicit, compact state** (summary tables of runs/branches, current best, LR/optimizer history, telemetry) rather than raw logs, and consider a hybrid arm (e.g., classical scheduler/PBT + Claude occasional overrides) as an ablation.
- Report both "LLM calls excluded" and "LLM wall-clock included" compute accounting; report crash/divergence rates of agent actions (analogous to OOM%).
- Frontier model (Opus 4.6) clearly better than open models in both code-edit and hybrid modes -> model choice matters; test at least two agent models / effort levels.
---

## 4. AgentHPOBench: A Benchmark for Evaluating LLM Agents as Sequential Hyperparameter Optimizers (Huai, Fan, Chen et al.; Fudan / OpenMOSS; arXiv 2607.29626, Jul 2026; 15 pp main + 54 pp appendix tables)
(Main text read fully; appendix read for task list, prompts, protocol, robustness, best-so-far, traces, final-intervention raw tables; remaining per-intervention tables skimmed via text extraction.)

**Question.** Can LLM agents turn metrics + logs from executed research-repo experiments into a better *next* hyperparameter configuration, over a short sequence of interventions?

**Method / protocol.** 30 executable tasks from 30 recent GitHub repos in 7 categories (NLP 3, CV 5, TS 7, Graph 2, RL 3, LLM 4, SL 6), e.g. llm.c FineWeb pretraining, **cifar10-airbench (CIFAR-10)**, ConvKAN CIFAR-10, HyperbolicCV CIFAR-100, ModernBERT MNLI, verl GRPO GSM8K, open-r1 MATH-500, SimpleRL. Each task: fixed reference baseline config x_0, constrained discrete intervention space (only fields from official scripts), repo/paper "anchor" score. Protocol: run baseline, then **K=5 sequential interventions** (full config each), each run at **~10% of original training budget** ("limited") or full budget (subset of agents). Agents see accumulated configs, target + auxiliary metrics, and execution logs. **Score uses the result after the 5th intervention, not best-so-far.** Metrics: MBNS = mean over tasks of clip((final-baseline)/(anchor-baseline), -1, 1); BWR = % tasks final > baseline; MAA = mean final/anchor. Baselines: random search, TPE, fixed-budget BOHB-style (no multi-fidelity), all with only 5 evaluations, 3 seeds. Open-weight agents: 3 seeds, temp 0; API agents: single run. Prompts: simple templates (local: "be conservative unless the run is clearly plateauing or unstable... keeping the current config is acceptable"; API: compact JSON prompt with config, search space, budget remaining, training history).

**Key results (limited budget, final-step).**
| Method | MBNS [95% task-bootstrap CI] | BWR % | MAA % |
|---|---|---|---|
| Claude Sonnet 4.6 | **0.407** [0.264, 0.541] | 76.7 | 79.5 |
| GPT-5.5 | 0.305 [0.174, 0.433] | 66.7 | 76.7 |
| DeepSeek-V4-Pro | 0.175 | 63.3 | 70.1 |
| Qwen3-32B | 0.148 [0.016, 0.283] | 60.0 | 69.1 |
| Phi-4-14B | 0.130 | 63.3 | 66.9 |
| BOHB variant | 0.018 | 45.6 | 65.3 |
| Random search | -0.034 | 48.9 | 62.6 |
| TPE | -0.113 | 40.0 | 62.4 |
- **Best-so-far view reverses much of this**: random 0.325, TPE 0.298, BOHB 0.291 > all open-weight agents (<=0.197); Claude Sonnet 4.6 0.469 (BWR 90%), GPT-5.5 0.347. GPT-5.5 vs random search best-so-far difference 0.022 [-0.116, 0.156] (not significant). So the headline "agents beat HPO" is largely an artifact of scoring the *last* trial (HPO baselines explore, agents exploit/retain).
- Full budget (3 agents): Claude 0.472 MBNS / 89.1% MAA; Qwen3-32B 0.191; DS-R1-14B 0.151; BWR does not uniformly improve.
- Feedback ablation (Qwen3-32B): removing intermediate metrics/logs drops MBNS 0.148 -> 0.052, BWR 60 -> 50%; worse in all 7 categories -> agents do use feedback.
- Harness matters: Claude Sonnet 4.6 native harness 0.407 vs Claude Code CLI 0.332; GPT-5.5 0.305 vs Codex CLI 0.266.
- Trajectories: Claude & Qwen3-32B gain most in first 2 interventions; weaker agents nonmonotonic, sometimes discard earlier gains (Llama found 85.0 then ended 81.0 on Cora).
- **CIFAR-10 AirBench task:** limited baseline 89.09% (anchor 94.01%); after 5 interventions Claude 89.25, GPT-5.5 89.27, Qwen3-8B 90.29 (best); full budget baseline 93.68 and agents end at 93.49-93.73 -> near-zero gains on an already well-tuned CIFAR pipeline. FineWeb pretraining (llm.c): **every** method ends worse than baseline (BNS -1).
- Many tasks show identical values across agents (no change / clamped), and per-task noise was not estimated ("no noise-based minimum meaningful difference").

**Equal compute?** Equal number of evaluations (5) and per-trial budget across agents and HPO; but 5 evals is far too few for TPE/BOHB to function (they are ~random for the first 2 trials), LLM tokens not charged, API agents single-run.

**Limitations.** Between-run (not within-run) HPO; tiny budgets; discrete clamped spaces; single API run; final-step scoring penalizes exploration; heterogeneous metrics with small baseline-anchor gaps; hidden test sets not separated (agents optimize the visible test metric on some tasks).

**Code.** https://github.com/OpenMOSS/AgentHPOBench

**Implications for our design.**
- Claude-family models are currently the strongest agents in this kind of log-reading HPO (Sonnet 4.6 top on every summary), and access to intermediate feedback measurably helps -> supports using Claude as the controller and feeding it rich per-interval logs.
- But the comparison against HPO is fragile: with a fair "return the incumbent" rule, random search ~ GPT-5.5. **We must score the agent by the checkpoint it would actually deploy, and give baselines the same incumbent-selection privilege** (e.g., best checkpoint by validation). Use a held-out test set separate from the validation signal the agent sees.
- Well-tuned CIFAR-10 pipelines (airbench) leave almost no headroom for HP changes (+0.0-0.2 pp); our CIFAR-10 testbed should be a setting with documented headroom (e.g., ResNet-18 at reduced epochs / mis-specified initial schedule) *and* we must report against a tuned baseline, or effects will be within noise.
- Measure seed noise (no-op repeats) to establish a minimum meaningful difference -- this benchmark's acknowledged gap.
- Harness design changes results by ~20% relative; fix and report the harness/prompt.
---

## 5. Reading the Tea Leaves, Again: Can LLMs Predict Language Model Training Runs? (Zhao, Li, Chen, Tian, Yu, Wu; CMU/UIUC/UW; arXiv 2611.30141, Nov 2026; 13 pp main + 50 pp appendix)
(Main text read fully; appendix read for main tables (D), observed-share/failure monitoring (F), reader recipe (G.1), prompts & full example (J), decision pilots (K.1-K.6), K.7 via text extraction; remaining appendix skimmed by headings.)

**Question.** Given a run's configuration, description, code and the **first 20%** of its training curve, can an LLM forecast the rest (and thereby decide which runs deserve compute)? This is exactly the "read the dynamics" skill an optimizer agent needs.

**Benchmark (TEA LEAVES).** 682 real public runs (5,456 forecast targets): 150 pretraining (Marin, DCLM, OLMoE sweeps over LR, size, batch, budget, data), 150 fine-tuning (Marin/Tulu-3, Open-R1), 150 RL (20+ repos, GRPO/PPO reward curves), 232 community "in the wild" HF Hub runs (sparse logs). Input: 10 window means of the prefix (2% windows) + config + description + code excerpt; output: p10/p50/p90 at x = 0.3..1.0. **Metric: skill S = 1 - geometric-mean(MAE / MAE of persistence "repeat last value")** (0 = last value, 1 = perfect). Lineage-aware splits, test sets hash-frozen. Forecasters: curve fitters (last value, power law, AIC ensemble, LC-PFN, FT-PFN), TS foundation models (Chronos-2, TimesFM-2.5), trained-on-past-runs (NeuNeu, NCPL), 6 closed LLMs (GPT-5.6 Sol/Luna, **Claude Opus 5**, Claude Haiku 4.5, Gemini 3.1 Pro, Gemini 3.8 Flash), 5+ open LLMs. Single zero-shot call with a strict JSON prompt (App. J.2).

**Key results.**
- Loss curves: PT skill Claude Opus 5 **0.70**, GPT-5.6 Luna 0.68, Sol 0.66 vs **LC-PFN 0.66** (best curve fitter; other zero-shot baselines <=0.46). FT: best LLMs 0.63-0.65 vs LC-PFN 0.55. Pooled PT+FT: Sol 0.66, Opus 0.65 vs LC-PFN 0.62. On common valid answers only Opus 5 (curve-only) beats LC-PFN with CI excluding 0 (dS=+0.08). LLM gains concentrate on runs where the fitter fails; LLMs are *worse* (1.35-1.71x error) on the quartile where LC-PFN is already excellent -> routing could raise skill 0.69-0.71 -> 0.74-0.79.
- RL reward curves: Claude Opus 5 **0.43**, Sol 0.35, best curve fitter 0.13; Gemini 3.1 Pro -0.15 (systematically over-optimistic). Semantics add 0.33 -> 0.43 for Opus on RL (a third of its lead); on loss curves semantics effect mixed (-0.19 to +0.11).
- In the wild (sparse logs, median 7 vs 59 raw points/window): Opus 0.31, Sol 0.30, LC-PFN 0.07; 95% of the gap is explained by log density/noise, not documentation -> **log densely**.
- Observed share: Opus/Sol reach 0.51-0.54 skill at 10% of budget and 0.61-0.62 at 20%; LC-PFN negative at 5% (-1.13), 0.18 at 10%. With 0% (config only) LLMs worse than last-value-at-20% but rank final values within a sweep with Spearman 0.61-0.82.
- **Failure prediction is weak** ("neural halting problem"): AUROC 2% before failure ~0.73 (Opus, Sol), 0.61-0.67 at 10% lead; online monitoring at 1 false alarm per 5 healthy runs: Opus catches 0.29, Sol 0.36 of failures with median lead 0.08-0.09 budget, vs boosted trees on curve statistics 0.41 (lead 0.60); grad-norm rule 0.30; loss-spike rule 0.17. LLM adds ~0 AUROC when stacked on numeric features.
- Matching (which of two anonymized settings produced which curve): strongest models 82-86%; 3 of 9 models at chance.
- Retrieval of 3 related runs (database of 1,726) cuts GPT-5.6 Sol's error by **39%**; agentic tool use (sandbox + search, 2-18x cost) changes skill by <=0.11 -> information, not effort, helps.
- Trained reader: Qwen3.5-2B LoRA on 918 runs (~1.2 GPU-h) matches Claude Opus 5 on loss curves (0.69/0.61 PT/FT); no trained reader beats last value on RL.
- **Decisions (closest to our use case):**
  - Controlled sweep (72 runs, 124M modded-nanogpt, Muon, FineWeb, 500 steps; LR x{1,2,4} x cooldown {0.2,0.6} x freeze-embeddings code change after cutoff; seed SD 0.006 nats): skill 0.86-0.90 for all LLM conditions, yet **no forecast-based promotion beats persistence in all 6 blocks**; keeping 3 runs, every LLM arm has regret >= persistence (0.004). LR pairs: persistence already 100% correct. **Cooldown pairs: GPT-5.6 Sol 24-45% correct (predicts longer cooldown hurts, +0.09 nats; truth -0.011); Claude Opus 5 73-77% correct but effect sizes overstated 3-7x.** With a text description of the post-cutoff code change, both order all 36 code-change pairs correctly (vs 46% persistence); Sol predicted +0.098 nats vs measured +0.116. K.7: with changes of both signs (freeze hurts / unfreeze helps), C+D gives 36/36 (Sol) and 35/36 (Opus); without the description both at chance.
  - Asking *directly* "which of two runs ends lower" beats deriving the ordering from the model's own per-run forecasts (Opus cooldown pairs 0.92 direct vs 0.42 derived).
  - Historical replay (Marin/DCLM pretraining sweeps): continuing 1 run/sweep by Sol's forecast ends within 1% of range from best with 33.5%/42.6% less budget than persistence; **but on FT and RL sweeps forecasts do not improve on keeping the current leader**, and pooled over all pools LLM forecasters beat persistence in only 26 of 533 forecaster-group comparisons (366 ties, 141 losses). Successive halving with persistence has regret <=0.007 nats. Direct pairwise comparison on 24 historical groups: regret 0.050 (keep leader) vs 0.033 (Sol) / 0.027 (Opus), n.s. (p=0.45/0.18).
  - Research-agent progress curves: single-run forecasting no better than last value (S ~ -0.05 to -0.11); fleets of runs per task allow ranking tasks by remaining headroom (Spearman 0.72).

**Equal compute?** N/A (forecasting benchmark); decision pilots compare budget at equal regret.

**Limitations.** LM runs only (no vision/CIFAR); scalar logs only; one-shot decision at 20%; curated sources likely overstate skill; prompt forbids chain of thought; RL and failures largely unsolved; decision pilots small (6-24 groups).

**Code / data.** https://github.com/colinzhaoust/read-tea-leaves (benchmark, scorer, trained readers released).

**Implications for our design.**
- **Yes, frontier LLMs (Claude Opus 5 among the best) can read smooth loss curves about as well as the best dedicated curve extrapolator (LC-PFN), and better on noisy reward curves (RL post-training).** But "good forecast skill" does not translate into better keep/stop/branch decisions than simple persistence/successive-halving in most sweeps. Our agent must be compared against **persistence-style and successive-halving/PBT baselines at equal compute**, not just static optimizers.
- LLMs are strongest at predicting the *direction of a described intervention* whose effect is not yet visible (36/36 pairs), weaker on magnitudes (3-7x overstated) and inconsistent on schedule effects (cooldown length: Sol mostly wrong). Implication: Claude's mid-run choices about **LR schedule/cooldown are the riskiest**; validate them by cheap branching (fork from checkpoint, run short probe, compare) rather than trusting prediction. Ask for direct pairwise comparisons rather than deriving decisions from absolute forecasts.
- Provide **dense logs, related-run curves (retrieval of past branches/runs gives -39% error), config and a description of what changed**; tools/longer agent loops add little forecasting value per dollar.
- Do not rely on the agent to anticipate divergence/instability from scalar loss alone (AUROC ~0.6-0.7, catches <40% of failures); add grad-norm/update-ratio/curvature telemetry and keep rollback-to-checkpoint as a safety action. Simple numeric monitors (boosted trees on curve stats, grad-norm rules) are competitive baselines.
- Seed noise reference: 0.006 nats final-loss SD on a 124M/500-step sweep -> any agent-induced gain must clear several x seed SD.
---

## Cross-paper synthesis: design checklist for "Claude as an Optimizer Agent"

1. **Baselines must be strong and compute-matched.** Classical HPO (TPE/CMA-ES) beats pure-LLM agents in fixed spaces at equal training compute (autoresearch); agent "wins" over HPO in AgentHPOBench largely vanish with incumbent (best-so-far) selection; AOS's +0.4 pp gains are within the range a well-tuned SGD-M + cosine erases. Include: tuned static AdamW / SGD-M(nesterov) / Lion / Muon (per-optimizer LR+WD sweeps), a fixed-schedule optimizer switch (SWATS-like AdamW->SGD at fixed fraction), a rule-based switcher (AOS-R), successive halving / PBT over the same budget, and "persistence" (keep current leader) for branch decisions.
2. **Charge all compute to the agent**: every branch, probe run, and rollback counts against the same GPU budget; report LLM tokens/wall-clock separately.
3. **Evaluate the deployed checkpoint on a held-out test split**; give baselines the same "pick the best validation checkpoint" privilege.
4. **Optimizer switching mechanics** (AOS): transfer first moment/momentum with LR-ratio scaling, short LR bridge (~400 steps) when effective step size changes >8x, per-optimizer schedule counters, min dwell >= ~2.5% of run, hysteresis. Naive reset ~-0.9 pp; no bridge ~-0.7 pp (CIFAR-100). For AdamW<->Muon, use RMS-matched Muon (0.2*sqrt(max(m,n))) so the LR transfers; switching cost is mostly LR mismatch (Ephemeral Cost paper) -> re-tune or re-calibrate LR at the switch.
5. **What Claude is good at**: reading smooth loss curves (skill ~0.65-0.70 ~ LC-PFN), noisy RL reward curves (0.43 vs 0.13), predicting direction of a described change (36/36). **Weak at**: magnitudes, cooldown/schedule effects, failure anticipation (<40% caught), tracking quantitative state across many trials (OOM-rate ~ random), preserving gains (late interventions discard earlier gains).
6. **Agent harness**: compact explicit state (table of runs/branches/checkpoints, metrics, optimizer & LR history), dense telemetry (loss, val acc, grad norm, update/param ratio, GNS, curvature proxy), retrieval of related past runs, direct pairwise "which branch ends better" queries, cheap empirical probes (branch-and-compare) instead of trusting forecasts. Harness choice moves scores by ~20% relative -> fix and report it.
7. **Noise floors**: CIFAR-scale seed noise ~0.1-0.3 pp acc; LM 124M seed SD 0.006 nats; SFT benchmark averages 0.2-0.8 pts at 1-2B. Use >=3 seeds (ideally 5) and paired comparisons; CIFAR-10 airbench-style tuned pipelines have ~0 headroom.
