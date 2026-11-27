# Deep Read A: Interactive Training v1, Interactive Training 2, LLMZero

Sources (all pages read via 3-page chunks in `papers/pages/`):
- `papers/2510.02297_interactive_training.pdf` (12 pp)
- `papers/2607.18314_interactive_training_2.pdf` (10 pp)
- `papers/2606.18388_llmzero_adaptive_rl_posttraining.pdf` (30 pp, main text + full appendix)

---

## 1. Interactive Training: Feedback-Driven Neural Network Optimization (Zhang, Lu, Deng; arXiv 2510.02297, EMNLP 2025 Demo)

**Research question.** Can neural-network training be made a live, two-way process in which a human expert or an LLM agent changes hyperparameters, data, or checkpoints mid-run, and does doing so beat static recipes? This is a systems/demo paper, not a controlled study.

**Method / system.**
- Built on the HF `Trainer`: `InteractiveTrainer = make_interactive(Trainer)`. A FastAPI **Control Server** with command queues talks to the trainer through callbacks (`InteractiveCallback`, `CheckpointCallback`, `LoggingCallback`, `RunPauseCallback`). There is a React dashboard, with WebSocket metrics streaming in and REST commands going out.
- Commands are JSON messages `{command, args, time, uuid, status}`. Supported commands: `update_optimizer` (lr, momentum, wd, ...), `save_checkpoint`, `load_checkpoint` (optionally **branching**: each branch keeps its own history and checkpoints), `pause/resume/stop_training`, `model_layer_operation` (e.g., reset params on NaN), `model_layer_parameter_update` (e.g., dropout), `update_dataset`, `update_dataset_runtime_hyperparameters` (mixing ratios), and `do_evaluate`. Gradient-clipping threshold can also be set live.
- Commands are applied **at the next gradient step** via callbacks. All interventions are logged so they can be replayed.

**LLM-in-the-loop case (Sec. 3.2, App. B prompt).**
- Agent: **o4-mini**. **Observation:** current step, current LR, LR history, train-loss history, val-loss history (as text). **Action space:** only 3 discrete actions, {Double, Half, Same} LR. Output is JSON with an explanation of at most 100 words.
- **Control frequency:** "at every step," per the text. The figure shows LR changes at roughly 100–700-step granularity.
- The agent does **not use checkpoints** at all.

**Models/data.** GPT-2 fine-tuned on WikiText-2 (cases 1–2). The NeuralOS diffusion model gets live data updates (746 real user sequences, 88K frame transitions, 14 days) in case 3.

**Baselines and results (figures only; the paper reports no numeric table).**
- Human-in-the-loop vs. static linear-decay LR. The text says the static LR starts at 1e-5, but the Fig. 5b axis shows ~2e-4, an internal inconsistency. The human version ends at a lower val loss, roughly 3.4 vs. 3.6 read off the plot over ~7K steps. The human cut LR quickly after seeing oscillation.
- LLM-in-the-loop vs. static **constant LR = 5e-3 (deliberately broken, no scheduler)**. The agent halves LR repeatedly (5e-3 → 2.5e-3 → 1.25e-3 → ~6e-4 → ~3e-4, with oscillation late). Final val loss is about 5.1 vs. 5.5 for the static run at ~3.2K steps (read from the plot).
- NeuralOS: qualitative improvements only (Firefox launch, folder creation).

**Compute handling.** Same number of steps as baseline. Agent overhead is not accounted for. **One run each, no seeds, no tuned baseline.** The LLM baseline is a strawman (broken LR, no schedule).

**Limitations (theirs + ours).** Theirs: reproducibility, since different agents and humans intervene differently, and LLMs may lack expertise and training-intervention demos. Ours: single seed, no well-tuned baselines, a 3-action LR-only agent, no checkpoint use by the agent, and no quantitative tables.

**Code.** github.com/yuntian-group/interactive-training; demo at interactivetraining.ai.

**Implications for our design.**
- *Already done:* the infrastructure exists for live intervention in HF Trainer (LR/optimizer hyperparameter updates, checkpoint save/load/branch). An LLM can rescue a *broken* LR.
- *Gap:* nobody has shown that an agent beats a **well-tuned** static schedule. Our core experiment fills that gap: tuned AdamW/SGD/Lion/Muon at equal compute, multiple seeds, and a richer action space (optimizer switch, rollback/branch, averaging, early stop).
- *Pitfall to avoid:* "recovering from a bad init LR" is not evidence of optimizer-agent value. If we include a "bad start" condition, it must be framed as a robustness test, separate from the main tuned comparison.
- The command schema (update_optimizer / save / load+branch / evaluate / stop) is a good template for our tool API. We could reuse their library directly for the CIFAR-10 HF-style loop or the LLM post-training loop.

---

## 2. Interactive Training 2: Auditable Control Plane for Live Model Training (Zhang, Pan, Zhou, Lu, Deng; arXiv 2607.18314, Jul 2026)

**Research question.** How can live steering be made a reusable, trainer-agnostic protocol shared by humans, scripts, heuristics, and LLM agents, with a full audit journal? The paper is explicitly **not** a controlled comparison of optimization algorithms ("Scores provide context ... they are not controlled comparisons").

**Method / system.**
- `TrainingSession`: the application registers typed **knobs** (`register_knob(name, get, set, min, max, step, description)`; values are clamped and type-checked) and **actions** (`set_knob`, `evaluate`, `save_checkpoint`, `load_checkpoint`, `pause`, `stop`, module reset, plus custom actions such as freezing embeddings).
- **Control points:** at each `session.step(metrics)` call the session (1) records metrics, (2) runs attached controllers on schedule (e.g., every 100 steps), (3) drains one queue shared by human and agent requests, (4) applies and clamps each request and records an `action_result`, and (5) handles pause. The call returns a `StepControl` (stop / eval / save / load / reset / update).
- Integration paths: HF callback, optimizer patching (`optimizer.step()` becomes a control point), or a direct loop.
- HTTP endpoints: `/state`, `/actions`, `/events?since=`, plus WebSocket. The UI is an Aim workspace with a JSONL journal. Only humans may invoke destructive actions or change the agent's own config.
- **LLM agent (GPT-5.5, high reasoning):** three phases.
  - **Plan** sees task, goal, knobs, remaining rounds, and a summary of earlier rounds. It outputs an initial config and strategy.
  - **Act** (within a run) sees recent metrics, current settings, earlier decisions this round, prior reflections, and tools generated from the registered actions. It may issue multiple tool calls or none.
  - **Reflect** writes a lesson and the next variation.
  - **Across rounds:** each round starts a **fresh model and optimizer**. At most the 10 latest journal rows go into the prompt.

**Workflows, models, and results (Table 1/4; R0 = original config without LLM, then best over 10 LLM rounds unless noted).**

| Workflow | Model/data | Budget per round | eval/controller freq | Knobs | R0 → best |
|---|---|---|---|---|---|
| Sentiment cls | BERT-base, IMDB 16k/1k | 1,000 steps | 50/100 | schedule, AdamW LR/β1/ε, clip, eval, ckpt, stop | val loss 0.354 → 0.220 |
| Sentiment mixing | 3 sources → SST-5 (3k) | 2,000 | 100/100 | 3 source weights, 3 class weights, LR | macro-F1 0.568 → 0.656 |
| Layerwise GPT | 24×512 Qwen3-style, FineWeb-Edu | 3,000 | 100/300 | 27 per-group LRs; layerwise grad norms | val loss 5.346 → 5.055 |
| **Muon–AdamW GPT** | 12×768 Qwen3-style, FineWeb-Edu | 3,000 | 100/300 | Muon & AdamW LRs, Muon momentum, decay; grad norm, weight RMS | **val loss 4.797 → 4.429** |
| RLVR Countdown | Qwen3-0.6B LoRA, 16×8 rollouts | 100 iters (8 rounds) | 10/10 | LR, KL, temp, clip, entropy, difficulty | hardest acc 0.032 → 0.232 |

- New-best counts: BERT 3, mixing 5, layerwise 7, Muon 4 (none after R5), Countdown 3. Total: 47 LLM rounds, 1,207 actions, 3.23M input / 0.68M output tokens, **$36.54**.
- Reflection examples: the Muon R4 reflection says "momentum not tried yet," so R5 lowers Muon momentum 0.95 → 0.90 and val loss goes 4.4591 → 4.4291. Countdown R5 starts at the hardest curriculum and stalls (0.154). R6/R7 widen clipping and add early exploration, reaching 0.208 and 0.232.
- Separate public Muon video: 5 rounds × 1,000 steps, 5.44 → 5.13.

**Compute handling.** **Not equal compute.** "Best" is the best of 10 fresh full-length runs vs. a single R0 run. That is effectively a 10× budget HPO loop with LLM-driven proposals, and there is **no tuned-static or random-search baseline at matched budget**. No hardware or wall-clock figures are reported. Single seed (seed 42 for the paper trace).

**Limitations (stated).** The training loop **blocks while the LLM responds**, and late responses are not handled. Value bounds and permissions cannot guarantee safe or optimal actions. Production use would need approval gates, resource budgets, and rollback policies.

**Code.** github.com/yuntian-group/interactive-training (tag v2.0.2; `tests/run_tests.py` runs without a GPU). Live demo at interactivetraining.ai/live. JSONL journals and a SHA-256 manifest are released.

**Implications for our design.**
- *Already done:* a reusable control plane, including a **Muon+AdamW GPT knob set** and within-run LLM actions (LR, momentum, decay, eval, checkpoint) with gradient-norm and weight-RMS diagnostics. Plan/Act/Reflect is a strong agent template. Cross-round memory is shown to change plans.
- *Gap:* (a) no equal-compute comparison against tuned static optimizers; (b) improvements mix across-round HPO with within-run control, so the paper never isolates the value of **within-run** intervention; (c) no optimizer *switching* (AdamW→SGD/Lion/Muon), **no checkpoint averaging**, and rollback/branching is not evaluated; (d) no CIFAR/vision.
- *Pitfalls:*
  - Count every fresh-round restart and every rolled-back step against the agent's compute budget.
  - Report agent wall-clock and token cost.
  - If the loop blocks during LLM calls, GPU wall time is wasted. Either measure in steps/FLOPs, or pause the clock during calls and report that choice.
  - Clamp knob ranges so the agent cannot blow up the run.
- A clean ablation follows from this: **agent-within-run (one run, no restarts)** vs. **agent-across-runs (k fresh runs)** vs. **tuned static with the same total FLOPs**.

---

## 3. LLMZero: Discovering Adaptive Training Strategies for RL Post-Training via LLM Agents (Fang, Zhu, Han, ..., Karypis, Wang; Amazon; arXiv 2606.18388v2, Sep 2026)

**Research question.** Can an LLM agent that reads training dynamics at checkpoints and proposes coordinated multi-hyperparameter transitions (with branching from checkpoints) beat static configs and HPO for GRPO post-training? A secondary question is what structural patterns appear in the adaptive schedules it finds.

**Formalization.** The paper distinguishes three strategy types:
- static: one config θ;
- multi-stage: a pre-set sequence ⟨(θℓ, kℓ)⟩;
- **adaptive:** a policy picks (θℓ, kℓ, jℓ), where jℓ is which prior phase checkpoint to resume from, conditioned on history. This allows backtracking and branching.

The objective is to maximize validation score subject to #iterations ≤ B, with B typically 4–16 iterations of hours each.

**Method.**
- **Tree search (modified MCTS/UCT).** Each node is a *training phase*. The root is the default config. Children are created by *evolve* (resume from the parent checkpoint at step k with new hyperparameters), *debug* (fix a failed run), or *from-scratch*. The final strategy is the scratch-to-leaf path with the best validation score.
- UCT details: C=1.414 with a "virtual new child" that competes against existing children (Q_prior = parent score, N_fair = N(p)/(k+1)). The Q term applies exponential shaping (T=0.3) and penalties for failures (w_f=0.5 after o_f=2 forgiven failures) and early stops (w_e=0.3). Max evolve children = 2, max debug children = 3, max debug depth = 5. Subtree pruning on terminal nodes.
- **Checkpoint use:** resume **model (LoRA adapter) weights only**. **Optimizer state and dataloader position are reset**, which allows arbitrary changes (batch size, LR, *optimizer type*) and avoids stale momentum. Siblings share parent checkpoints. LoRA rank is fixed within a strategy. Storage grows linearly with depth.
- **Forced from-scratch injection:** ρ_min = 0.2, and the checkpoint info is hidden from the proposer for these nodes. It was not triggered in the main runs, where the best strategy always came from the root. Under a bad default (KL=1e-2) it lifts test accuracy from 51.5% to 56.1%.
- **Proposer agent (Claude Opus 4.5 in main results).** Inputs:
  - the parent config as YAML;
  - **text summaries of step-level metrics**;
  - **per-metric plots** (multimodal);
  - best validation score;
  - human-written **metric descriptions** (12: entropy, kl_loss, ppo_kl, pg_loss, pg_clipfrac(±), grad_norm, rewards/mean, response_length/mean and clip_ratio, timing, memory);
  - a **hyperparameter guide** (weight decay, grad clip, micro-batch, clip_ratio low/high, kl_loss_coef, entropy_coeff=0 for GRPO, adv norm, rollout.n, temperature, max_response_length, max_num_seqs, TP size, epochs).

  It works in 4 ordered steps: (1) diagnose, (2) propose coordinated changes (it may change *any* config value), (3) choose a checkpoint step or from-scratch, (4) compute epochs explicitly to fit the budget.
- **Agentic early stopper.** Every **900 s** it receives overlay plots (current run vs. best run) and outputs CONTINUE/STOP. The default is CONTINUE. STOP requires step ≥ 10 and "no realistic chance" for the validation trajectory, and **only the validation score may justify STOP**. It stopped **62.1%** of nodes (56–70% per task), saving an estimated 40–60% of GPU time.
- **Error analyzer** for failed runs, e.g., autonomous recovery from an OOM on 8B: gpu_mem_util 0.4→0.6, TP 1→2, enforce_eager, and so on.

**Models/data.**
- Qwen3-4B with LoRA r=64 as the primary model. Scaling runs use 0.6B / 1.7B / 4B / 8B. GRPO via a modified VeRL.
- Four tasks, each subsampled to 5k train / 500 val / 500 test: ChemCoTBench, PaperSearchQA, SSMR-Bench (music), WildSci.
- Hardware: 32–64 A100-40G.

**Baselines.**
1. **Practitioner** static GRPO recipe: LR 5e-5, KL 1e-3, T 1.0, clip_high 0.28, bs 128, r 64, n=8, 1 epoch, resp 6144, gclip 1.0, wd 0.01.
2. **Random search**, 8 full runs. Ranges: LR LogU[1e-5,1e-4], KL LogU[1e-5,1e-3], T U[0.6,1.2], clip U[0.15,0.35], bs {64,128,256}, rank {16,...,128}, n {6,8,12}, epochs {3,5}.
3. **Grid search**, 8 runs: LR {1e-5,3e-5,5e-5,1e-4} × rank {64,128}, with epochs 5 and resp 8192.
4. **Skill-based Claude Code agent** (Claude Opus 4.6): 8 skills, polls metrics every 5–30 min, does a 14-parameter KEEP/INCREASE/DECREASE diagnosis, and may continue / early-stop / tune-and-resume from the best checkpoint / restart. It has no tree and no plots, and tends to build linear chains.
5. Two fixed multi-stage transfers: the SSMR schedule, and a "Capacity Guidebook" (resp 4096/6144/8192, n 6/8/12 over steps 0–60/60–120/120–180).

**Key results (test %, at the best-validation node within 16 iterations, Qwen3-4B; Table 1).**

| Method | ChemCoT avg | PaperSearchQA | SSMR avg | WildSci |
|---|---|---|---|---|
| Base Qwen3-4B | 16.9 | 31.6 | 51.4 | 53.6 |
| Practitioner | 33.0 | 39.0 | 65.8 | 53.2 |
| Random search (8) | 39.4 | 37.6 | 74.4 | 55.8 |
| Grid search (8) | 35.2 | 39.0 | 77.6 | 53.0 |
| Skill agent (Opus 4.6) | 37.0 | 40.2 | 80.0 | 56.6 |
| **LLMZero** | **40.5** | **42.6** | **82.2** | **58.5** |

- **Margins over random search and the skill agent are small:** ChemCoT +1.1 over random, PaperSearchQA +2.4 over the skill agent, SSMR +2.2, WildSci +1.9. All are **single seed**. Margins in the ±1–3 pp range sit within plausible noise on 500 test examples.
- Matched to 8 iterations against the skill agent (Table 12): ChemCoT 37.4 vs. 37.0 (random search is better at 39.4), PSQA 42.6 vs. 40.2, SSMR 82.2 vs. 80.0, WildSci 58.6 vs. 56.6.
- The best strategy is found within the first 12 iterations on 3 of 4 tasks.
- **Ablations (SSMR, Table 2):**
  - full system: 82.2 at 1.0× compute efficiency;
  - without visual reasoning: 82.4 at 0.6×;
  - **without multi-stage composition (no checkpoint resume): 72.8 at 0.22× (−9.4 pp)**;
  - without early stopping: 82.8 at 0.29×.

  So plots and the early stopper buy compute efficiency, not accuracy, while checkpoint-based multi-stage composition is the main accuracy driver.
- **Public VeRL 0.7.1 suite** (Qwen3-0.6B, SSMR 2.5k/200/200, 16 iterations, 1 node; Table 14): base 30.5, default GRPO 44.0, full (Opus 4.8) **61.5**, **reward-only signals 49.5 (−12)**, Sonnet 4.6 55.5, **Haiku 4.5 39.5 (below no-search default)**. Diagnostics and backbone strength both matter a lot.
- Scaling on SSMR (practitioner → LLMZero): 0.6B 53.0 → 72.4; 1.7B 52.2 → 62.4; 4B 65.8 → 82.2; 8B practitioner OOM → 83.6.
- Transfer of fixed schedules (Table 3, average over 3 held-out tasks): practitioner 41.7, random 44.3, SSMR transfer 45.3, Capacity Guidebook 44.3, LLMZero 47.2. SSMR transfer nearly matches on WildSci (58.3 vs. 58.5) and *beats* LLMZero on ChemCoT (41.3 vs. 40.5).
- **Pattern found:** capacity parameters (response length, rollouts) only increase, with 0 reversals. Regularization parameters (LR, temperature) reverse 1–2× per task, and KL reverses on 3 of 4 tasks. KL was changed in 12 of 13 transitions. The highest-gain transitions change 3+ hyperparameters at once. 11 of 13 non-initial transitions improved validation. All diagnoses were human-verified as correct.
- Example (SSMR): an over-tightening of 5 parameters dropped validation 70.0 → 67.2. Reversing it (LR 5e-5, KL 1e-3, clip 0.30, T 1.1) lifted it to 83.0, then re-tightening plus resp 7168 reached 87.0 val / 82.2 test.
- **Val/test divergence warning (WildSci):** during an entropy collapse, validation rose while test fell (val 64.0 vs. test 58.5 at the end).

**Compute budget handling.**
- Matched by *total GPU-hours* only loosely. LLMZero used 4,159–10,013 GPU-hours (per task: SSMR 4,159, PSQA 6,646, WildSci 7,370, ChemCoT 10,013) vs. 4,543–16,846 for HPO baselines (8 full runs each).
- The skill agent was capped at under 700 GPU-hours (6–9 iterations, 488–709 GPU-hours) because of **API cost of $635–1,146 per task vs. $8–15 for LLMZero (73× overall; $3,545 vs. $48 in total)**. So the agent comparison is **not** GPU-matched; the authors say so explicitly.
- Within a node, compute varies a lot: 113–2,566 GPU-hours.

**Limitations.**
- Nodes are expanded sequentially (no PBT-style population).
- The 5k-example subsamples may not reflect production scale.
- Single seed throughout.
- Selection-on-validation over 16 nodes vs. 8 runs adds winner's-curse optimism.
- LLMs confuse metrics (e.g., PPO clip vs. response-length clip_ratio), so injected human descriptions are required.
- Capability ceiling: 9 ChemCoT subtasks score 0% for every method.
- Internal VeRL build for the main results.
- Code is "to be released."

**Code.** github.com/amazon-science/LLMZero (pending at time of the paper). Prompts are in Appendix I (proposer and early-stopper templates reproduced in full) and Appendix H (metric and hyperparameter descriptions).

**Implications for our design.**
- *Already done (for LLM post-training):*
  - an LLM agent with checkpoint branching/rollback, multi-hyperparameter transitions, agentic early stopping, and a **Claude-based** proposer;
  - a **Claude Code skill-agent baseline** (essentially our "Claude as optimizer agent" idea in RL post-training) that already beats grid and random search on 3 of 4 tasks;
  - evidence that a stronger backbone gives better results (Haiku < default < Sonnet < Opus).

  Our LLM-post-training phase must therefore be positioned relative to LLMZero, not as a first.
- *Gap that remains:*
  1. **Supervised/vision training (CIFAR-10)** with **optimizer switching** among AdamW / SGD-momentum / Lion / Muon. LLMZero allows an optimizer-type change in principle but never studies it, and it only varies GRPO hyperparameters.
  2. **Checkpoint averaging** (SWA/EMA/model soups) as an agent action. It is absent here.
  3. **Strict equal-compute** comparison against *well-tuned* static optimizers, where every step on every branch (including abandoned ones) counts toward the budget. LLMZero compares against an 8-run HPO with loose GPU-hour matching.
  4. **Multiple seeds and confidence intervals.**
  5. Separating within-run control value from search/selection value.
- *Pitfalls and design lessons to adopt:*
  - **Optimizer-state handling on resume or switch:** LLMZero resets it. For optimizer switches we must decide (reset vs. map moments) and ablate.
  - **Ground the agent:** inject metric and knob descriptions (they found LLMs misread metrics without them). Give a **reward-only/loss-only** ablation, since diagnostics added 12 pp there.
  - **Plots vs. text:** plots mostly bought efficiency, not accuracy. Text summaries may suffice at our scale, which makes plots a cheap ablation.
  - **Early stopping saves 40–60% of compute.** Under equal compute this is where an agent can gain: reallocating saved budget to promising branches. Budget accounting must be explicit (total optimizer steps or FLOPs across all branches).
  - **Validation overfitting:** with many branches selected on validation, report held-out test only. Consider a separate validation split for agent decisions vs. final model selection. WildSci shows validation can rise while test falls.
  - **API cost** of free-form agentic orchestration is large (73×). A fixed-workflow harness with structured prompts is far cheaper. Track and report tokens and dollars.
  - **Baselines must be strong:** random search beat the skill agent on ChemCoT. Include random search / ASHA / PBT-lite at equal compute, not just a single default.
  - Strong default configs anchor search: the best strategy always came from the root. If our tuned static baseline is the root, the agent's job is refinement, so expect small gains and power the experiment (seeds) to detect ~0.2–0.5 pp on CIFAR-10.
