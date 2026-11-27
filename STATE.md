# Research State

- Current phase: `None`
- Pipeline completed: `False`

## Previous phases

resource_finder (succeeded), rule_maker (succeeded), experiment_runner (succeeded), scorer (failed)

## Current phase context

- Phase: `scorer`
- Status: `failed`
- Started: `2026-11-27T15:45:29.586692Z`

## Workspace check

- Root: `/net/spaces/scratch/chenhao/NeuriCo/workspaces/claude-as-an-optimizer-agent-steering-b49d-claude`
- Directory usable: `True`

## Output validation

- Valid: `False`
- Expected: `scoring/results.json`
- Missing: `scoring/results.json`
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
Update this section at the end of the `rule_maker` phase.
<!-- NEURICO_AGENT_NOTES_END:rule_maker -->

### experiment_runner
<!-- NEURICO_AGENT_NOTES_START:experiment_runner -->
**Phase:** experiment_runner. COMPLETE (2026-11-27). All phases are done; no jobs are left running.
- Plan and direction ranking are in planning.md. D1 (main) and D2 (mis-specified start) ran. D3 (LLM post-training) was deferred
  because of the 1 h limit, so posttrain_runs.json was not produced.
- Tuning job 2342374: AdamW 4e-3, SGD 0.2, Lion 4e-4, Muon 0.2 (grid edge). Main array 2342378: 10 arms x 10 seeds.
  D2 array 2342388: 5 seeds. All jobs COMPLETED. Ckpt sanity job 2342395: all 100 reloaded OK on CUDA and CPU.
- Finding: on the tuned start Claude chose continue at 50/50 decisions (identical to frozen and static AdamW). From the
  mis-specified start it intervened in 5/5 seeds (switch to Muon; one rollback+branch) for +3.5 pp val over frozen.
- Artifacts: results/cifar10_runs.json, results/ckpt/*.pt (fresh, git-ignored, ~7.5 MB each), results/agent_logs/,
  results/analysis.json, figures/, REPORT.md, README.md.
- Uncertainty: the scored test metrics are unknown to us (val only). The non-default fraction for the scored claude_agent
  arm is 0.
<!-- NEURICO_AGENT_NOTES_END:experiment_runner -->

### scorer
<!-- NEURICO_AGENT_NOTES_START:scorer -->
Update this section at the end of the `scorer` phase.
<!-- NEURICO_AGENT_NOTES_END:scorer -->

<!-- NEURICO_AGENT_NOTES_END -->
