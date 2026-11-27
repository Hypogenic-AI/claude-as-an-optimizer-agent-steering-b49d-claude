# Research State

- Current phase: `None`
- Pipeline completed: `True`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (succeeded)

## Current phase context

- Phase: `scorer`
- Status: `completed`
- Started: `2026-11-27T16:36:18.336106Z`

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/claude-as-an-optimizer-agent-steering-b49d-claude`
- Directory usable: `True`

## Output validation

- Valid: `True`
- Expected: `scoring/results.json`
- Missing: None
- Outside workspace: None

## Agent notes

<!-- NEURICO_AGENT_NOTES_START -->
### resource_finder
<!-- NEURICO_AGENT_NOTES_START:resource_finder -->
**Phase:** resource_finder. COMPLETE (2026-11-27).

**Done**
- 42 papers in `papers/`, listed in `papers/README.md`.
- 15 papers deep-read; quantitative notes in `notes/deep_read_{A,B,C}.md`.
- Synthesis and direction ranking in `literature_review.md`; full catalog in `resources.md`.
- Datasets:
  - CIFAR-10: `datasets/cifar10` (HF) and `datasets/cifar10_airbench/{train,test}.pt` (airbench format).
  - GSM8K: `datasets/gsm8k`.
  - Alpaca: `datasets/alpaca`.
  - Model: `models/Qwen2.5-0.5B-Instruct`.
- 10 repos in `code/` (see `code/README.md`): airbench, Muon, lion-pytorch, schedule_free, swa, interactive-training v2.0.2, LLMZero, AgentHPOBench, autoresearch-automl, read-tea-leaves.
- Smoke test passed. `scripts/airbench94_muon_smoketest.py` via `srun -p general --gres=gpu:1` with `TORCHDYNAMO_DISABLE=1` gives **94.04 ± 0.06%, ~3.4 s/run**. torch.compile breaks on torch 2.15.

**Key findings**
- Closest prior work, and its gap:
  - Interactive Training v1/v2 use a narrow action space and no equal-compute comparison.
  - LLMZero (Claude Opus + checkpoint-resume tree search, GRPO) gains only +1–3 pts, single seed. Its biggest win is multi-stage checkpoint resume (−9.4 pts when ablated). Weak backbones (Haiku) fall below the default config.
- Nobody has tested optimizer switching, checkpoint averaging and rollback as agent actions against tuned static optimizers at equal compute.
- Cautions:
  - Classical HPO (TPE/CMA-ES) beats LLMs at equal compute.
  - A tuned airbench recipe leaves ~0–0.2 pp headroom (AgentHPOBench).
  - Run std is ~0.13 pp, so we need many paired seeds.
  - Optimizer rankings flip during LR decay, so compare branches only after a cooldown.
  - LLMs forecast curves well but overestimate effect sizes 3–7×, and good forecasts don't make better stop decisions.
  - Switching optimizers needs state transfer plus an LR ramp (AOS).

**Directions kept (top 3; scoring table in `literature_review.md` §8)**
- D1: in-run Claude steering on CIFAR-10 airbench, full action space, equal total steps (every branch counted), vs tuned AdamW/SGD-M/Lion/Muon, static+LAWA, PBT/greedy, rule-based and random-action controllers.
- D2: steering vs tuning. Start from a default or mis-specified recipe and count the static baselines' tuning compute (AlgoPerf "self-tuning").
- D3: LLM post-training, Qwen2.5-0.5B-Instruct on GSM8K (SFT/GRPO).

Pruned:
- D4: action-type ablation (fold into D1 if budget allows).
- D5: Centaur hybrid.
- D6: LLM-HPO across runs.
- D7: trained forecaster as controller.
- D8: LLM pretraining (infeasible).
- D9: VeLO.

**Next phase (experiment_runner): concrete steps**
1. Build a resumable airbench trainer with:
   - a 45k/5k train/val split;
   - fp32 master weights for AdamW and Lion;
   - in-memory checkpoints holding RNG and loader state;
   - BN recompute after averaging;
   - optimizer switching with momentum transfer and an LR ramp.
   Consider a longer budget (20–40 epochs) for more decision points.
2. Tune the static baselines per optimizer at the same step budget. Starting grids are in `notes/deep_read_C.md` "Suggested CIFAR-10 hyperparameters".
3. Run the agent loop. Training pauses at control points and writes a JSON summary plus plot; Claude (the runner) writes a decision JSON. Also run scripted controllers for the many-seed controls.
4. Stage 2 needs `uv add --project . transformers accelerate trl`.

**Risks and uncertainties**
- No `ANTHROPIC_API_KEY` is set, so the agent must be the runner itself (Claude Code) or a scripted proxy. Disclose this.
- There is little headroom on tuned recipes, so D2 is likely where the agent's value appears.
- Selection-on-val bias.
- The paper-finder service was down, so search was manual (arXiv API and web search). A relevant 2026 paper may have been missed.
<!-- NEURICO_AGENT_NOTES_END:resource_finder -->

### rule_maker
<!-- NEURICO_AGENT_NOTES_START:rule_maker -->
**Phase:** rule_maker attempt 2 (2026-11-27). COMPLETE.
- Cause of the scorer failure: a 600 s timeout. Single-process CPU inference over 100 checkpoints needed about 21 min.
- Fix: eval.py v2.
  - Uses CUDA if visible; otherwise an 8x5-thread CPU process pool with channels-last.
  - Evaluates required arms first and deduplicates identical checkpoints by sha256.
  - Internal deadlines: 380 s (stop starting optional arms) and 500 s (stop collecting).
  - Freshness anchor is now `.resource_finder_complete`.
- Properties, targets and interface.md are unchanged, so the existing results/ artifacts conform.
- Preflight on the real artifacts: exit 0, 289 s, 100/100 checkpoints ok, no evaluator errors. The preflight results.json was removed.
<!-- NEURICO_AGENT_NOTES_END:rule_maker -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
**Phase:** experiment_runner v2 (second session, 2026-11-27 16:19–16:45 UTC). COMPLETE. No jobs are left running.
- Every scored artifact was regenerated in this session. v1 checkpoints were deleted, and v1 logs/analysis were archived
  in `results/v1_previous/`.
- v2 changes, pre-registered in `planning.md` §v2:
  - 6 decision points instead of 4;
  - 3 probes per decision instead of 2;
  - a prompt that says `continue` everywhere = frozen and asks for hypothesis-plus-probe testing;
  - Muon grid {0.05, 0.1, 0.2, 0.4}.
  The tuned LRs were unchanged: AdamW 4e-3, SGD 0.2, Lion 4e-4, Muon 0.2.
- Jobs:
  - tune: 2342402;
  - main: 2342441 (10 arms x 10 seeds);
  - D2a SGD-low: 2342451;
  - D2b AdamW-default: 2342456;
  - verify: 2342463 (100/100 ok);
  - cancelled: 2342418/2342419 (decision-mark alignment bug, fixed in `run_arms.py`).
- Findings (val):
  - Tuned start: Claude 70/70 `continue`, 0 probes, so the scored claude_agent nondefault fraction is 0 and the gain vs
    frozen is 0.
  - D2b: +0.98 pp vs frozen (5/5).
  - D2a v2: +0.37 pp (n.s.), because short switch probes misled the agent. v1 gained +3.5 pp without probes.
- D3 (LLM post-training) was not run, and `results/posttrain_runs.json` was not produced.
- Artifacts: `results/cifar10_runs.json`, `results/ckpt/`, `results/agent_logs/`, `results/analysis.json`, `figures/`,
  `REPORT.md`, `README.md`.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
Update this section at the end of the `scorer` phase.
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
