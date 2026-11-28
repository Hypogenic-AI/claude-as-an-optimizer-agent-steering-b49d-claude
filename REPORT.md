# Claude as an Optimizer Agent: Steering Training from Dynamics and Checkpoints

> **Note on numbers.** This run is in scoring mode. The scored metric (held-out CIFAR-10 *test* accuracy) is measured
> independently by the post-run scorer from `results/cifar10_runs.json` and the checkpoints in `results/ckpt/`. We never
> touched the test split. Every accuracy in this report is on the **5,000-image validation split carved from the
> training set**. These are the same numbers the agent and controllers saw when deciding. They are not the scored metric.

> **v5–v7 setup, read first.** In v5, v6 and v7, `frozen_agent` and every controller arm (`claude_agent`, `claude_agent_no_ckpt`,
> `rule_based`, `random_controller`, `best_val_checkpoint`) start from a **transferred recipe**: AdamW lr 4e-3. That LR was
> tuned at the old 15-epoch budget and is reused unchanged at the 30-epoch budget. They do **not** start from the 30-epoch
> optimum. The `static_*` arms are tuned at the 30-epoch budget (AdamW 8e-3, Muon 0.4, SGD 0.2, Lion 4e-4). So
> `claude − frozen` measures what Claude's decisions recover from a realistic, slightly mis-tuned start, and
> `claude − best static` is still measured against the strongest tuned baseline. v6 keeps this setup exactly. It adds
> one agent-only action, `set_regularization` (cutout / label smoothing), and a free train-subset generalisation-gap
> readout. v7 additionally shows the Claude arms an offline regularisation pilot table (§5.v7). v8 replaces it with a 3-seed pilot
> covering combinations and documents compound actions (§5.v8). v9 adds a charged, paired multi-epoch branch-race tool (§5.v9). The static arms and the tuning table are unchanged from v5 and were not tuned over augmentation strength.

## G. Generalization study: the frozen v9 agent on new tasks (CIFAR-100, SVHN, GSM8K SFT, 4×4-digit multiplication SFT)

> Run after AutoResearch and before the paper. The CIFAR-10 AutoResearch results (`results/cifar10_runs.json`, `results/ckpt/`,
> `results/agent_logs/`, `src/cifar_model.py`, `scoring/`) are **unchanged**. Every number in this section is a **test**
> score, computed once per finished run by a final-scoring step: `src/gen/vision.py score` for vision, and `test_em` for
> SFT, computed after a run's final model is fixed. All decisions, tuning and pilots used validation data only. Pre-registration:
> `planning.md`, "Generalization study pre-registered". Aggregates: `results/generalization/summary.{json,md}`; figure:
> `figures/generalization_gains.png`.

### G.1 Frozen agent design (v9 agent at commit b275b7e, used unchanged)
The agent was not tuned for the new tasks. `src/harness.py` and `src/run_arms.py` are imported as they are. All new code is
in `src/gen/` and only swaps the task adapter and the factual task strings.

| component | frozen setting (identical on every task) |
|---|---|
| Model / CLI | Claude Opus 5.5, `claude -p --output-format json --model claude-opus-5-5`, stateless calls, 240 s timeout |
| Prompt | `run_arms.SYSTEM` + `PROBE_HELP` / `FINAL_HELP` + `ANSWER`: practitioner framing, "a 'continue' at every decision reproduces the baseline", hypothesis-then-test instruction, short-horizon-bias caveat, full action/probe/race documentation |
| Information per decision | run state (compute used / remaining, optimizer, LR, base LR, wd, schedule, regularisation); provenance line ("recipe = best LR of a half-budget sweep, reused"); tuned static table; **offline pilot table** (pilot v2: 3 tuning seeds, mean ± sd, compound action at 5 %); per-epoch curve (train/val loss/acc, LR, grad norm); **generalisation-gap readout** (fixed train subset vs val, per epoch); per-layer weight norm / relative update / grad norm; actions applied so far; running-average status; checkpoint table; race budget line; **decision memory** (its own previous actions, rationale, probes and the val change since each) |
| Tools (probes, ≤ 3 per decision, all charged) | look-ahead ≤ 40 steps (any optimizer/LR/wd/regularisation, optionally from a checkpoint); `average_eval`; `averaging_eval`; paired branch race (H ∈ {1,2,3} epochs, ≤ 2 candidates, 15–75 % decisions, ≤ 2 per run, discard cap 10 % of budget, keep-best `adopt_race`) |
| Actions | continue, set_lr (base_lr / lr_scale / lr), set_wd, set_schedule (shape, end_frac), switch_optimizer, rollback, branch, average, set_averaging (EMA / SWA), set_regularization (cutout, label smoothing, + compound base_lr / wd), stop, adopt_race; final: current / ckN / checkpoint average / running average |
| Cadence | decisions at 5, 15, 30, 45, 60, 75, 90 % of the budget + final selection; one round of probes then a decision |
| Compute accounting | budget in training examples (forward+backward), including probes, discarded race branches and BN recomputation; LR schedule compressed after discarded compute so it still ends at the budget |
| Start | recipe transferred from a shorter budget: AdamW at the LR that was best at half the budget |

Task-specific factual substitutions (asserted verbatim; full list in `results/generalization/<task>/tuning/meta.json`):
- task name;
- steps per race branch;
- augmentation and test-time-view description (SVHN: no flips);
- the size of the output layer;
- half-budget length in the provenance line.

GSM8K additionally gets:
- batch size and "epoch" unit;
- BatchNorm statements (no BatchNorm, so recomputation costs 0);
- "cutout not applicable";
- the label-smoothing default;
- the exact-match evaluation description;
- the optimizer list (adamw|lion);
- the numbers in the compound-action syntax example, which were CIFAR-scale (base_lr 0.008).

### G.2 Tasks and protocol (same as CIFAR-10 v9)
- **Tuning (seed 1000, validation).**
  - Each static family is swept at the **full** budget with the same LR grids as CIFAR-10. An optimum on the grid edge is
    extended up to twice (CIFAR-10: once).
  - The **transferred start** of the agent, frozen, rule and random arms is AdamW at the LR that was best in the same sweep
    at **half** the budget.
  - The **pilot** shown to Claude uses the CIFAR pilot-v2 structure: tuning seeds 1000–1002, the transferred start, then one
    compound action at 5% (base_lr = full-budget AdamW optimum + setting).
- **Arms per paired seed.**
  - claude_agent and frozen_agent;
  - tuned statics: vision AdamW / SGD-m / Lion / Muon; SFT AdamW / Lion;
  - rule_based and random_controller;
  - unscored diagnostic `scripted_pilot_best`: transferred start + pilot argmax at 5%.

| task | data / split | model | budget (examples) | transferred start → full-budget AdamW optimum | seeds |
|---|---|---|---|---|---|
| CIFAR-100 | 45k train / 5k val (from train) / 10k test | CIFAR-10 CNN, 100-way head | 1,350,000 (30 ep) | AdamW 2e-3 → 4e-3 | 10 |
| SVHN (cropped digits) | 68k / 5k / 26,032 test; no flips | same CNN, 10-way | 1,360,000 (20 ep) | AdamW 2e-3 → 8e-3 | 10 |
| GSM8K SFT | 6,973 train / 500 val (from train) / 1,319 test | Qwen2.5-0.5B **base**, full FT | 21,120 seq (~3 passes) | AdamW 1e-5 → 2e-5 | 5 |
| 4×4-digit multiplication SFT | 20k train / 500 val / 1,000 test (synthetic, disjoint) | Qwen2.5-0.5B base, full FT | 21,120 seq (~1 pass) | AdamW 8e-5 → 8e-5 (no mis-tuning) | 5 |

**Why two SFT tasks.**
- GSM8K was run as specified. But the **starting model is already strong**: the untouched base scores 34.1% test EM with the
  same prompt and decoding, and 44.2% on the val split. The 10 pp val/test gap suggests the base model saw GSM8K-train
  problems during pretraining.
- Tuned SFT reaches only 34.8–35.4% test. So GSM8K does **not** meet the "training clearly improves" requirement (+1.3 pp at
  best).
- I therefore added a post-training task where training does clearly improve: 4-digit × 4-digit multiplication with a
  place-value scratchpad, same model and harness. The base scores 0.4% test EM and SFT reaches ~89%.
- Both SFT tasks are reported.

### G.3 Results (test; paired by seed)
Mean ± sd over seeds (vision n = 10, SFT n = 5):

| arm | CIFAR-100 acc | SVHN acc | GSM8K EM | 4×4 mult EM |
|---|---|---|---|---|
| **claude_agent** | **73.58 ± 0.41** | **97.44 ± 0.06** | 35.41 ± 1.09 | 88.84 ± 0.82 |
| frozen_agent | 71.86 ± 0.26 | 97.06 ± 0.04 | 33.84 ± 0.78 | 88.86 ± 1.30 |
| static_adamw | 72.25 ± 0.36 | 97.13 ± 0.07 | 34.83 ± 0.47 | 88.90 ± 1.24 |
| static_sgd_momentum | 73.55 ± 0.43 | 96.95 ± 0.08 | — | — |
| static_lion | 66.77 ± 0.30 | 96.49 ± 0.10 | 35.44 ± 0.51 | 86.04 ± 0.75 |
| static_muon | 72.02 ± 0.15 | 97.10 ± 0.08 | — | — |
| rule_based | 71.86 ± 0.27 | 97.03 ± 0.04 | 35.41 ± 0.76 | 88.86 ± 1.00 |
| random_controller | 61.27 ± 15.85 | 96.07 ± 1.64 | 34.03 ± 1.40 | 49.78 ± 43.42 |
| scripted_pilot_best (diag.) | 73.52 ± 0.32 | 97.44 ± 0.06 | 35.06 ± 1.05 | 89.10 ± 0.85 |
| starting model (untouched) | — | — | 34.12 | 0.40 |

Paired gains of claude_agent in pp, with 95% t-CI and W/T/L. "Best static" is the static arm with the highest mean test
score, as in the CIFAR-10 scorer. On every task it coincides with the static arm chosen by validation.

| task | vs best static | per-seed (pp) | vs frozen_agent | per-seed (pp) | vs scripted_pilot_best |
|---|---|---|---|---|---|
| CIFAR-10 (main study, unchanged) | +0.40 [+0.25, +0.55] 10/0/0 (adamw) | see §5 | +0.48 [+0.36, +0.61] 10/0/0 | see §5 | +0.03 (val, §5.v9) |
| CIFAR-100 | **+0.03 [−0.36, +0.42]** 7/0/3 (sgd_momentum) | .40 .18 −.26 −1.33 .26 −.35 .37 .28 .30 .43 | **+1.73 [+1.45, +2.00]** 10/0/0 | 1.71 1.52 1.37 1.35 2.48 1.28 2.09 1.64 1.74 2.07 | +0.07 [−0.02, +0.15] |
| SVHN | **+0.31 [+0.24, +0.38]** 10/0/0 (adamw) | .14 .22 .38 .37 .29 .32 .31 .50 .27 .32 | **+0.38 [+0.34, +0.43]** 10/0/0 | .32 .30 .45 .34 .42 .40 .38 .50 .36 .40 | +0.01 [−0.01, +0.02] |
| GSM8K SFT | −0.03 [−1.33, +1.26] 2/0/3 (lion) | −.38 −1.44 −.30 .76 1.21 | +1.56 [+0.00, +3.12] 4/0/1 | 1.29 −.46 1.82 2.73 2.43 | +0.35 [−0.45, +1.15] |
| 4×4 mult SFT | −0.06 [−1.91, +1.79] 3/1/1 (adamw) | 0.0 .3 −2.6 1.2 .8 | −0.02 [−1.80, +1.76] 3/1/1 | 0.0 .9 −2.5 .6 .9 | −0.26 [−1.97, +1.45] |

### G.4 What the agent did: actions, tools, cost

| task | non-default frac. | action types (all decisions incl. final) | tool use (probe calls / share of decisions) | races (available / run / adopted) | Claude tokens per run | Claude latency per run | run wall-clock (Claude arm) |
|---|---|---|---|---|---|---|---|
| CIFAR-10 | 0.31 | set_regularization 10, set_averaging 10, average(final) 5, continue 55 | none | 50 / 0 / 0 | 254k | 60 s | not recorded |
| CIFAR-100 | 0.31 | set_regularization 10, set_averaging 9, average(final) 6, continue 55 | none | 50 / 0 / 0 | 255k | 70 s | 3.4 min |
| SVHN | 0.34 | set_regularization 10, set_averaging 10, average(final) 7, continue 53 | none | 50 / 0 / 0 | 249k | 66 s | 3.4 min |
| GSM8K | 0.43 | switch_optimizer 5, set_averaging 5, average 7 (4 mid-run checkpoint averages + 3 final), continue 23 | average_eval 18 (20% of decisions), averaging_eval 2 (5%), lookahead 2 (2.5%) | 25 / 0 / 0 | 312k | 88 s | 14.5 min |
| 4×4 mult | 0.25 | set_averaging 5, average(final) 4, adopt_race 1, continue 30 | race 1 (2.5%) | 25 / 1 / 1 ("continue" kept) | 261k | 71 s | 12.0 min |

Claude cost overall: 40 runs, 7.9M tokens. Most of these are cache reads of the ~15–25k-token prompt; one call takes ~8 s. No
call failed or returned empty in any task (`empty_or_failed_responses` = 0). The agent's own latency is ≤ 15% of the
Claude arm's wall-clock on SFT, and about a third on vision.

**Behaviour, per task.**
- **CIFAR-100 and SVHN: the same policy as on CIFAR-10.**
  - At the first (5%) decision, in 10/10 seeds, Claude applied one compound action: the pilot-table argmax plus
    `base_lr` = the full-budget AdamW optimum (CIFAR-100: cutout 16, ls 0, wd 0.2, 4e-3; SVHN: cutout 16, ls 0.2, 8e-3).
  - It then turned on an EMA at 15–60% and mostly returned the EMA as the final model.
  - It never probed or raced: 0 of 100 available race decisions.
  - claude − scripted_pilot_best is +0.07 / +0.01 pp, so nearly the whole gain is the pilot argmax applied early.
- **GSM8K.**
  - At 5%, in 5/5 seeds, Claude switched to **Lion at the tuned-table LR (2.5e-7)**. Its reason: "the tuned static table
    suggests Lion beats AdamW at this budget (0.488 vs 0.450) … the regularisation pilot shows no effect above seed noise".
  - It is the only task where Claude used its evaluation tools: 18 `average_eval` probes, then 4 mid-run checkpoint
    averages. One example: "val loss has crept up … the main line is starting to overfit; the free checkpoint averages are
    better on both metrics".
  - The result equals static Lion (−0.03 pp). The base model already gets 34.1%, so 2.5e-7 is almost no training. This is
    the static sweep's own answer to "SFT barely helps", and Claude copied it.
- **4×4 multiplication.**
  - The transferred LR equals the tuned LR, so there was nothing to repair. Claude declined every pilot row as within noise
    and left the recipe unchanged.
  - Its only experiment was a real one. After a loss spike at epoch 8 (val 0.51 → 0.20), it ran a paired 2-epoch race:
    "continue" vs LR × 0.75. The cut had lower loss but lower accuracy (0.50 vs 0.53), so it kept "continue" and lost
    1,408 examples.
  - Final: tie with frozen and the statics.

### G.5 Where the agent helps, ties or hurts (honest reading)
- **Helps (robustly): when its first-decision repair fixes something real and the statics did not tune that dimension.**
  - CIFAR-100 vs frozen: +1.73 pp, 10/10. SVHN vs frozen: +0.38, 10/10, and vs the best static: +0.31, 10/10.
  - The mechanism is the same as on CIFAR-10. The offline pilot finds strong augmentation (cutout 16) and the full-budget LR,
    and Claude applies the argmax in one compound action at 5%.
  - Two caveats:
    - the scripted rule "apply the pilot argmax at 5%" does the same (claude − scripted = +0.01–0.07 pp);
    - part of the gap over the statics comes from augmentation the static arms were never tuned over. This is the same
      caveat as on CIFAR-10.
  - So the *agent's* contribution here is reading the information it is given and acting on it at the right time. It does
    not discover anything new.
- **Ties with the best static.**
  - CIFAR-100: +0.03 [−0.36, +0.42]. A well-tuned SGD-momentum (lr 0.4) without cutout already reaches what AdamW + cutout
    16 + wd 0.2 reaches, and frozen is −1.70 pp below it.
  - GSM8K: −0.03. Claude chose the static-Lion recipe.
  - 4×4 multiplication: −0.06. There was no mis-tuning to repair, so all controller arms land within GPU-nondeterminism
    noise of each other. frozen and static_adamw are the same recipe run in different jobs and still differ by up to
    ±0.6 pp per seed.
- **Hurts: no statistically supported loss on any task.**
  - Single-seed losses exist: CIFAR-100 seed 3 −1.33 pp vs SGD; 4×4 seed 2 −2.6 pp vs frozen, the seed whose loss spike the
    race inspected.
  - The SFT CIs are ±1.3–1.9 pp with 5 seeds, so effects below ~1.5 pp cannot be detected there.
- **Tools, races and other actions stay largely unused.**
  - Across 40 Claude runs, races were used once.
  - Look-ahead / average probes were used only on GSM8K, where the val curve showed overfitting.
  - The agent's distinctive actions (optimizer switch, mid-run checkpoint averaging, race adoption) appear only where the
    dynamics were visibly non-stationary (GSM8K overfitting, 4×4 loss spike). Even there they did not change the final
    score beyond noise.
  - The prediction "probes/races < 10% of decisions" held on every task.
- **Pre-registered predictions** (`planning.md`):
  - compound pilot action at 5% in ≥ 8/10 seeds: held on CIFAR-100/SVHN (10/10). On GSM8K the 5% action was an optimizer
    switch instead.
  - non-default fraction 0.25–0.4: held, except GSM8K at 0.43.
  - CIFAR-100 gain vs frozen with a CI excluding 0: held.
  - SVHN vs frozen 0 to +0.3: **exceeded** (+0.38).
  - SVHN tie vs best static: **wrong**, it was a win (+0.31).
  - GSM8K within ±1.5 pp of frozen: borderline (+1.56, CI touching 0).
  - "SFT clearly above the untouched base": **failed** for GSM8K, which is why the multiplication task was added.
  - claude ≈ scripted_pilot_best: held.

### G.6 Limitations of the generalization study
- **Prompt changes.** The prompt is frozen except for the asserted factual substitutions. The GSM8K/4×4 substitutions are
  more extensive: no BatchNorm, cutout n/a, batch/epoch unit, and the syntax example's LR.
- **SFT epoch unit.** The SFT "epoch" is a harness unit (1/30 of the budget), not a data pass. The look-ahead cap (40 steps)
  is a larger share of the SFT budget (6%) than of CIFAR's (1.5%).
- **GSM8K validation split.** The base model appears to have been trained on GSM8K-train problems (val EM 44% vs test 34%),
  so the val split carved from train is optimistic and biased for decisions.
- **SFT run-to-run noise.** SFT runs of the same recipe are not bit-identical across jobs or GPU types (A100 / H100 / H200
  were used). This adds ~±0.5 pp per-seed noise to the SFT paired differences. Vision arms of a seed run in one job on one GPU.
- **Seeds.** SFT has 5 paired seeds (≥ 3 required). Vision has 10.
- **Not done.** DPO was not run.

### G.7 Reproduction (all on DSI Slurm, `general` partition, untyped GPUs for vision, `--constraint=a100|h100|h200` for SFT)
- **Data.** `scripts/gen/get_gen_data.py` writes `datasets/{cifar100,svhn}/{train,test}.pt` (one file per split) and
  `models/Qwen2.5-0.5B/`. The download cache is deleted. The multiplication data is generated deterministically in
  `src/gen/sft.py` and is never stored.
- **Code.**
  - `src/gen/vision_model.py`: CNN with a k-way head, dataset normalisation, flip / no-flip TTA.
  - `src/gen/vision.py`: task adapter + tune / pilot / seed / score.
  - `src/gen/sft.py`: LM task adapter; `SFT_TASK=gsm8k|arith`.
  - `src/gen/taskcommon.py`: asserted prompt substitutions.
  - `src/gen/analyze.py`: summary, tables and figure.
- **Job script.** Generic array script `scripts/slurm/gen/array.sbatch`: line *i* of a command list runs as task *i*. The
  command lists are `scripts/slurm/gen/*.txt`.
- **Vision jobs.**
  - 2343431: sweeps, 10 tasks.
  - 2343432: merge.
  - 2343442: pilot, 22 tasks.
  - 2343443: pilot merge.
  - 2343463: seeds, 20 tasks.
  - 2343464: test scoring.
- **SFT jobs.**
  - 2343444: smoke, protected QoS.
  - GSM8K: 2343455 (sweeps + base), 2343456, 2343457 (pilot), 2343458.
  - GSM8K seeds: 2343459 (odd tasks = statics/rule/random/scripted). Its even tasks OOM'd or were cancelled because claude
    and frozen ran concurrently; they were rerun sequentially as 2343557.
  - 4×4 multiplication: 2343562 → 2343563 → 2343564 → 2343565 → 2343566.
- **Job records.** Every job has `dsi-slurm-artifacts/<JOB_ID>/job.json`.

## 1. Executive Summary
**Generalization study (§G, test scores, frozen v9 agent).**
- **Helps.** The agent's gain over its frozen twin carries over to CIFAR-100 (+1.73 pp, 10/10 seeds) and SVHN (+0.38, 10/10).
- **Vs the best tuned static.** Ties on CIFAR-100 (+0.03) and wins on SVHN (+0.31, 10/10).
- **SFT.** On GSM8K (Qwen2.5-0.5B base) and on 4×4-digit multiplication it ties both frozen and the statics within ±1.6 pp.
- **Mechanism.** Almost all of the gain comes from applying the offline pilot's argmax plus an LR repair at the first
  decision. Probes and races are rarely used (1 race in 40 runs).
- **GSM8K starting model.** SFT on GSM8K barely improves over the untouched base (34.1% → ≤ 35.4% test EM).

**Question.** At equal total training compute, can Claude (Opus 5.5 via `claude -p`) steer a CIFAR-10 training run better
than tuned static AdamW / SGD-momentum / Lion / Muon? At each decision point it reads the training dynamics and the
checkpoint list, may run budgeted look-ahead probes, and then chooses the next segment's configuration.

**v9 (this execution; pre-registered in `planning.md` before any v9 result, including the smoke).** v9 changes one T4
axis, TOOLS. It adds a **charged, paired, multi-epoch branch race with keep-best adoption**. Everything else in the v8
agent is unchanged: the pilot-v2 table, compound actions, decision memory, gap readout, cadence and start.
- **Tool.** At the 15–75% decisions the agent may put `{"probe":"race","epochs":H,"candidates":[A,B]}` in its probe list.
  - H ∈ {1, 2, 3} epochs. Each of the 1–2 candidates is `"continue"` or a `set_regularization` / `set_wd` / `set_lr`
    action.
  - `Trainer.fork()` copies the full trainer state, so all branches see byte-identical batches.
  - In round 2 the agent may answer `adopt_race`. The adopted branch's epochs count as main-line progress; the other
    branch is discarded and charged.
  - Limits: discarded race compute is capped at 135,000 examples per run (10%), and at most 2 races per run.
  - Discarded compute compresses the remaining schedule, so the LR still reaches 0 exactly at the budget.
  - With no race, the harness is bit-identical to v8.
- **Smoke (job 2342959; all checks passed, `results/smoke_v9/smoke_checks.json`).**
  - No-race runs are bit-identical to v8 (frozen on seeds 1000 and 0; `scripted_pilot_best` on 1000).
  - Branches see identical batches and generator states.
  - `adopt_race` gives exactly the same weights, optimizer state and EMA shadow as applying that candidate on the main
    line for H epochs (H = 1 action branch, H = 2 continue branch).
  - The compressed LR follows the time-compressed plan (max error 1e-18) and reaches 0 at exactly 1,350,000.
  - The cap, availability, maximum-races and discard-all-fallback rules hold.
  - A mocked Claude race decision parses end to end.
- **Finding (v9): pre-registered negative outcome (a). Claude never raced.**
  - No race requests in 0/30 Claude runs (`claude_agent`, `claude_agent_no_ckpt`, `claude_tuned_start`), and no probes
    of any kind.
  - It was not an oversight. Claude explicitly addressed the race in **50/50** `claude_agent` mid-run decisions where a
    race was available (49/50 in `no_ckpt`), and declined each time. Typical reasons:
    - "A race would cost compute to test effects the pilot already measured."
    - "These effects build up over many epochs, and 1–3 epochs would mostly measure short-horizon noise."
    - "The pilot rows are all within noise of each other, so … a race isn't worth its compute."
  - Its behaviour is otherwise identical to v8: the pilot argmax plus `base_lr` 8e-3 at 5% in 10/10 seeds, then an EMA.
- **Validation results** (10 paired seeds):
  - `claude_agent` **93.86 ± 0.16**; paired v9 − v8 **−0.002 pp** (9 ties, 1 loss from a different EMA decay choice);
  - vs `frozen_agent`: **+0.63 [+0.48, +0.78]**, 10/0/0;
  - vs `static_adamw`: **+0.70 [+0.53, +0.87]**, 10/0/0;
  - vs `scripted_pilot_best`: **+0.03 [−0.01, +0.06]**, 3/7/0 (prediction +0.05–0.15: **not met**);
  - non-default fraction **0.31** (prediction ≥ 0.4: **not met**).
- **Is Claude's caution justified? The cost of exploration** (new unscored diagnostic `scripted_pilot_best_short`:
  the same rule with 90,000 examples discarded at 15%).
  - `scripted_pilot_best_short − scripted_pilot_best` = **−0.05 [−0.23, +0.12]**, 3/0/7 (seed 1000 in the smoke: −0.24).
  - So a race that ends up adopting "continue" costs about 0.05 pp in expectation. The pilot's top rows sit within
    ±0.03 pp of each other, so the information they could add is no bigger than that cost.
  - Claude's refusal is consistent with this, though it never measured it.
- **Other arms.**
  - 70/70 values for `frozen_agent`, `static_*`, `rule_based` and `best_val_checkpoint` are bit-identical to v8, and
    30/30 for `scripted_table_lr`, `frozen_cutout_diag` and `scripted_pilot_best` (`analysis.json: bit_identity_vs_v8`).
  - `random_controller` raced in 5/10 seeds (H = 1, random adoption; 22,500 discarded per run on average).
  - Its new RNG sequence also produced 3 seeds with late SGD/Lion switches that collapse to ≈0.76. Its mean fell to
    87.75 (v8 92.67). This is the random baseline's known fragility, not a race effect; the 2 seeds whose collapse
    involved a race adopted a wd-only branch before a later switch.

**v8 (previous execution, archived in `results/v8_previous/`; pre-registered in `planning.md` before any v8 result, including the pilot).** v8 makes two
changes: one on the INFORMATION axis and one on the ACTIONS axis (T4).
- **Information: pilot v2** (`results/tuning/reg_pilot_v2.json`).
  - 3 tuning seeds (1000–1002), validation only, mean ± sd with n = 3 per row, framed neutrally.
  - 11 configs: cutout {0, 8, 12, 16} × ls {0, 0.2}; cutout 16 / ls 0 with wd {0.1, 0.2}; and cutout 8 / ls 0.2
    applied at 15% (v7's timing).
  - Each run applies the setting together with `base_lr 8e-3` in one action at 5%.
- **Actions: compound actions.** The prompt now documents that one `set_regularization` object may also carry
  `base_lr` and `wd`. `Trainer.apply` already honoured both, so `harness.py` is unchanged. One factual sentence was
  added: an `end_frac` reserve only matters for a `bn: recompute` final.
- **What was not changed.** Everything else is as in v7.
  - `frozen_agent`, `static_*`, `rule_based`, `best_val_checkpoint`, `scripted_table_lr` and `frozen_cutout_diag` are
    **bit-identical to v7** (73/73 and 20/20 val values match).
  - `random_controller` may now add a `wd` (×0.5 or ×2) to its regularisation draws.
  - New unscored control `scripted_pilot_best`: `base_lr 8e-3` + the pilot-v2 argmax (cutout 16, ls 0.2) in one action
    at 5%, final `current`.

**Finding (v8): with a reliable pilot and a compound action, Claude applies the pilot argmax at 5% in every seed.**
- **Behaviour.** In 10/10 seeds both Claude arms applied `{"type":"set_regularization","cutout":16,"label_smoothing":0.2,
  "base_lr":0.008}` at the **first, 5% decision**. In 7 seeds the action also restated wd 0.05.
  - Later: an EMA (decay 0.99–0.995), then the EMA with averaged BN as the final in 5/10 seeds, `current` in 5.
  - No probes, and no `end_frac` reserves (v7: 4 seeds wasted 5k examples).
  - Claude's stated reason (seed 0): "the best row is cutout 16 with label smoothing 0.2 and wd 0.05 (0.9392 ± 0.0011
    …) … waiting until the 15% decision is worse (0.9358 vs 0.9385)".
- **Validation results** (10 paired seeds):
  - `claude_agent` **93.87 ± 0.16** (v7 93.75; paired v8 − v7 **+0.12 pp [+0.01, +0.23]**, 7/1/2);
  - vs `frozen_agent`: **+0.63 pp [+0.48, +0.78]**, 10/0/0 (v7 +0.51);
  - vs the best static arm `static_adamw`: **+0.70 pp [+0.53, +0.87]**, 10/0/0 (v7 +0.58 [0.41, 0.75]);
  - vs `frozen_cutout_diag` (cutout 8 at 5%): +0.21 [+0.06, +0.35], 9/0/1 (v7 +0.09 n.s.);
  - vs `scripted_pilot_best`: **+0.03 [−0.01, +0.07]**, 4/6/0. The main line is identical to the scripted rule in every
    seed, so the whole residual is the EMA final.
- **Information vs judgement.** `scripted_pilot_best` gains +0.60 vs frozen and +0.18 [+0.01, +0.34] over
  `frozen_cutout_diag` (6/2/2). So the pilot-best config transfers to the eval seeds (negative outcome (b) did not
  occur).
  - Almost all of v8's improvement comes from the information: the better-evidenced config, applied earlier.
  - Claude's contribution is to read the table correctly and act at the first opportunity. It adds no value beyond the
    table's argmax except the averaging final (+0.03).
- **Non-default fraction 0.31** (25/80), below the predicted ≈0.45. The LR and regularisation changes merged into one
  decision, the `end_frac` actions disappeared and fewer finals chose the EMA. It is still above 0.2.
- **`claude_agent_no_ckpt`** behaved the same: 93.85, +0.62 vs frozen; its main line also equals the scripted rule.
- **Diagnostic `claude_tuned_start`**: cutout 16 / ls 0.2 at 5% in 10/10 seeds; 93.79, +0.62 [+0.44, +0.80] vs
  `static_adamw`.
- **Predictions vs outcome.** Met:
  - adoption by 5% in ≥ 8/10 seeds: 10/10, at the argmax;
  - `claude − frozen` ≥ +0.51: +0.63;
  - gain over v7 +0.05 to +0.15: +0.12;
  - `claude − scripted_pilot_best` 0 to +0.1: +0.03;
  - static CI low rises: +0.53, up from +0.41.

  Not met: the non-default fraction (predicted ≈0.45, observed 0.31).
- **Caveat.** As in v5 and v7, Claude is applying offline tuning evidence (here 33 extra tuning runs). The static arms
  were not tuned over cutout. The agent's contribution beyond following the table is now ≈0.03 pp.

**v7 (previous execution, archived in `results/v7_previous/`; pre-registered in `planning.md` before any v7 result).** v7 makes one change, on the INFORMATION
axis (T4). Every Claude arm's report now shows a pre-computed, **validation-only regularisation pilot table** from tuning
seed 1000. For cutout and label smoothing it plays the role the 30-epoch static LR table plays for the LR.
- **What was not changed.**
  - Actions, tools, probes, start, budget, cadence, memory and the gap readout are as in v6.
  - So is the prompt wording ("`continue` is right when the evidence does not favour a change", provenance, static
    table). The pilot is stated neutrally as a single-seed pilot, with no recommendation.
  - Every non-Claude arm and both v6 diagnostics are **bit-identical to v6**: 100/100 val values match to the digit.
- **Pilot.** Nine 30-epoch runs (≈45 s each), all on the trajectory Claude controls: transferred start → `base_lr 8e-3`
  at 5% → the setting below. Validation accuracy (`results/tuning/reg_pilot.json`):
  - by cutout size, applied from 5% with ls 0.2: 0 → .9342, 4 → .9374, 8 → .9376, 12 → .9358, 16 → .9390;
  - by timing, cutout 8 with ls 0.2: from 30% → .9372, from 60% → .9358;
  - by label smoothing, cutout 8 from 5%: ls 0.1 → .9364, ls 0.0 → .9390.

**Finding (v7): with offline full-horizon evidence, Claude adopts the slow lever early, in every seed.**
- **Pre-registered hypothesis confirmed.**
  - `claude_agent` set cutout **8 at the 15% decision in 10/10 seeds**, after the LR repair at 5% (also 10/10). In v6
    it used cutout in 3/10 seeds, at 45–60%.
  - It chose ls 0.0 (the pilot's best row) in 7/10 seeds and kept 0.2 in 3.
  - `claude_agent_no_ckpt`: 10/10 at 15%, cutout 8 in 9 seeds and 16 in 1.
- **Validation results** (10 paired seeds):
  - `claude_agent` **93.75 ± 0.20** (v6 93.43);
  - vs `frozen_agent`: **+0.51 pp [+0.33, +0.70]**, 9/1/0 W/T/L (v6 +0.20);
  - vs the best static arm `static_adamw`: **+0.58 pp [+0.41, +0.75]**, 10/0/0 (v6 +0.26);
  - vs the scripted cutout rule `frozen_cutout_diag`: **+0.09 pp [−0.11, +0.28]**, 5/0/5 (v6 −0.23). Claude now
    matches the trivial rule, so the v6 decision gap is closed;
  - vs `scripted_table_lr`: +0.40 [+0.22, +0.59];
  - non-default fraction **0.54** (v6 0.375).
- **Predictions vs outcome.**
  - `claude − frozen_cutout_diag` predicted −0.1 to 0: observed **+0.09**, above the range, within noise.
  - `claude − frozen` predicted +0.30 to +0.45: observed **+0.51**, above the range.
  - Adoption predicted ≥8/10 seeds at 5% or 15%: observed **10/10**.
  - The extra ≈+0.05 pp over the cutout rule comes from Claude's EMA final (final − last main-line val +0.05 pp; T9).
- **Where the gain comes from.** Mostly the information: the same lever, the same actions and the same rule-level gain
  that Claude ignored in v6 were adopted once an offline full-horizon table showed it.
- **Single action per decision.** The harness still takes one action `type` per decision, so Claude spent 5% on the LR
  and 15% on regularisation. The pilot shows that cutout from 30% costs only 0.04 pp vs from 5%, and Claude cited this.
- **Diagnostic `claude_tuned_start`** (unscored; pilot labelled as run from the transferred trajectory): it applied
  cutout at **5%** in 10/10 seeds (8 in 6, 16 in 4) and reached 93.63, **+0.47 pp [+0.25, +0.68] vs its frozen twin
  `static_adamw`, 10/10**.

**v6 (previous execution, archived in `results/v6_previous/`; pre-registered in `planning.md` before any v6 result).** v6 changes the agent's ACTIONS and
INFORMATION (T4) and leaves everything else as in v5: start, budget, TTA, decisions, prompt, memory, tuned table.
- **New action.** `set_regularization`: cutout 0/4/8/12/16 px and label smoothing 0–0.3. It costs 0 compute and applies
  from the next step. Cutout uses its own random generator, so with the defaults a run is bit-identical to frozen
  (smoke-checked).
- **New information.** A free per-epoch readout of accuracy and loss on a fixed 5k training subset, next to validation.
- **New controls** (unscored diagnostics). `scripted_table_lr` applies Claude's v5 action (base_lr 8e-3 at 5%) and
  nothing else. `frozen_cutout_diag` applies the same LR repair plus cutout 8, both from 5%.
- All 100 scored checkpoints and the Claude logs were regenerated; v5 is archived in `results/v5_previous/`.

**Finding 1 (v6): cutout is a strong lever, but Claude used it rarely and late.**
- **Validation gains.** `claude_agent` reaches **93.43 ± 0.30**:
  - +0.196 pp vs `frozen_agent` [+0.04, +0.35] (8/1/1 W/T/L; v5: +0.144);
  - +0.264 pp vs the best static arm `static_adamw` [0.00, +0.53] (7/0/3);
  - non-default fraction **0.375** (v5 0.312).
- **The tool is worth a lot.** The scripted rule "LR repair + cutout 8 from 5%" (`frozen_cutout_diag`, 93.66) beats:
  - `frozen_agent` by **+0.43 pp [+0.27, +0.58], 10/10 seeds**;
  - `scripted_table_lr` by **+0.31 pp [+0.11, +0.52], 9/10**;
  - `static_adamw` by +0.49 pp, 10/10.
- **Claude's decision captured little of it.**
  - `claude_agent` used `set_regularization` in only **3/10 seeds**: cutout 8 at 45% in 2 seeds and at 60% in 1.
  - It never changed label smoothing.
  - It ends **−0.23 pp [−0.43, −0.04] below the scripted cutout rule**.
  - Claude − `scripted_table_lr` = +0.08 pp [−0.02, +0.19] (4/5/1): +0.23 in the 3 seeds that used cutout, +0.02 in the
    other 7.
- **Without checkpoint access, it used the lever more.** `claude_agent_no_ckpt` used cutout 8 in 6/10 seeds (30–60%):
  93.55, +0.31 vs frozen, +0.20 vs `scripted_table_lr`, −0.11 vs the cutout rule.
- **Why Claude held back.** Its stated reasons are that the train–val gap of +4–7 pp is "normal for this stage" and
  "not yet a clear overfitting signal", that a ≤40-step look-ahead "can't measure regularisation changes", and that
  turning cutout on mid-run is risky. It is conservative for a lever it cannot verify within the run, even though the
  readout showed train-subset accuracy at ≈99.7% by 60%.
- **The pre-registered premise was partly wrong.** The gap does **not** widen in the second half. Frozen's acc gap is
  8.0 pp at mid-run and 6.8 pp at the end, because train-subset accuracy saturates at ≈100% while validation keeps rising
  during the LR decay. Cutout from 5% narrows it (6.9 → 6.3 pp) and gains 0.3–0.4 pp. "Gap widening" was the wrong cue;
  "train accuracy saturated" was the right one.
- **Predictions vs outcome.**
  - `claude − scripted_table_lr` predicted +0.1 to +0.3: observed +0.08, so at the low edge and n.s.
  - `claude − frozen` predicted +0.25 to +0.45: observed +0.20, so below the range.
  - Non-default fraction predicted ≥0.35: observed 0.375, so met.

**Earlier execution: v5.** v5 was pre-registered in `planning.md` before any v5 result was seen. All 100 scored
checkpoints, all 20 Claude logs and the diagnostics were regenerated in this session. v3 results are archived in
`results/v3_previous/` and the rejected v4 attempt's JSON results in `results/v4_previous/`. Changes from v3:
- **Shared recipe (from v4).** The budget is 30 epochs = 1,350,000 examples per run, and the static LRs are re-tuned at
  that budget. Claude's prompt includes a decision-memory block.
- **4-view TTA** (identity, hflip, and a 1-px-shifted copy of each). On CPU it costs **2.0×** flip-only; v4's 6-view TTA
  cost 3.0× and made the scorer time out.
- **Manifest order.** Required arms are listed first, so a time-limited scorer always evaluates them.
- **One earlier decision point.** Decisions are at 5/15/30/45/60/75/90% of the budget plus a final one, so 8 per run.
- **`set_lr` fixed.** `base_lr` and `lr_scale` now rescale the remaining warmup/linear-decay schedule.
- **Transferred start** (above).

**Finding 1 (v5): from the transferred start, Claude fixes the LR right away and beats frozen on validation.**
- **Same LR fix in every seed.** In **10/10 seeds** (and 10/10 in `claude_agent_no_ckpt`), Claude applied
  `{"type":"set_lr","base_lr":0.008}` at the first, 5% decision. It requested no probe for this. Its stated reasons: the
  30-epoch table puts AdamW's optimum at 8e-3, longer runs tolerate a higher peak LR, and a ≤40-step probe would be biased
  towards the lower LR.
- **Later actions.** It then enabled an EMA (d=0.99, or 0.995 in one seed) at the 15–45% decision. At the final
  decision it returned the EMA in 4/10 seeds and the last iterate in 6/10.
- **Non-default fraction: 0.31** (25/80 decisions). It ran 1 probe in 80 decisions.
- **Validation gains vs `frozen_agent`:** **+0.144 pp** (95% CI +0.015 to +0.273, p = 0.03, 7/1/2 W/T/L).
- **Validation gains vs the best static arm** (`static_adamw` at 8e-3): **+0.212 pp** (CI 0.000 to +0.424, p = 0.05, 7/1/2).
- **Where the gain comes from (validation).** The main line contributes +0.18 pp vs `static_adamw` (per-seed sd 0.32). It
  ran 5% of the budget at 4e-3, then 8e-3 for the rest. The final EMA-vs-current pick adds +0.03 pp.
- **Caveat on the cause.** On these evaluation seeds, pure 8e-3 (`static_adamw`) is itself −0.07 pp *below* pure 4e-3
  (`frozen_agent`) on validation, although it was +0.10 pp better on the tuning seed. So the gain is not simply
  "8e-3 is better". The 4e-3→8e-3 path beat both pure recipes on these seeds, and with sd 0.3 pp per seed this could
  partly be noise. Test accuracy, from the scorer, is the arbiter.
- **Validation selection bias.** The final pick is made on the same 5k validation split we report, so the +0.03 pp is
  biased upward. The main-line part (+0.18) has no selection bias.

**Finding 2 (v5 diagnostic, unscored): from the tuned start, the same agent leaves the recipe alone.**
`claude_tuned_start` starts at AdamW 8e-3 under the same prompt, with the honest provenance "the current recipe is the
best tuned static recipe". It never changed the LR (0/10 seeds; 9/10 continued at 5%). It only enabled an EMA and picked
EMA-vs-current at the end, giving +0.068 pp vs its frozen twin `static_adamw` (CI +0.025 to +0.111). So Claude does not
change the LR by reflex; it acts on the provenance and the table.

**Finding 3 (v1–v4, carried over).**
- From a start that is already tuned, no lever Claude can check from evidence was worth more than ≈0.05 pp.
- In-run averaging with averaged BN is a cheap, safe lever. BN recompute on non-augmented images hurts here.
- From untuned starts (v2 D2), Claude repairs the LR (D2b: +0.98 pp vs frozen). Short look-ahead probes can mislead it
  about optimizer switches (D2a).

**Implication.** The value of in-run steering here is mostly *repairing a recipe that does not fit the run*. When the start
is a carried-over recipe, a realistic situation, Claude uses the information it is given (the provenance and the table)
to make one early, decisive change and keeps the rest of the plan. That change is enough to beat both the frozen harness
and the tuned static arms on validation. When the start is already optimal, it correctly does little.

| Variant | Information | Tools | Actions | Start (frozen = this) | Claude non-default | Claude − frozen (val) |
|---|---|---|---|---|---|---|
| v1 | curves, layer stats, ckpt table, tuned table | ≤2 look-aheads/decision | LR/WD/schedule/switch/rollback/branch/average/stop; 4 decisions | tuned 15-ep AdamW 4e-3 | 0.00 | 0.00 |
| v2 | + explicit "continue = baseline", hypothesis/probe framing | ≤3 probes | same; 6 decisions | same | 0.00 | 0.00 |
| v3 | + free running-average readout | + `averaging_eval` | + `set_averaging`, final averaging (BN averaged) | same | 0.27 | +0.03 (n.s.) |
| v4 (rejected) | + decision memory; 30 ep, 6-view TTA | same | same | tuned 30-ep AdamW 8e-3 | 0.23 | +0.05 (n.s.; scorer +0.002) |
| **v5** | + provenance line ("15-ep LR reused at 30 ep"); 4-view TTA | same | same + `base_lr` rescale; **8 decisions (adds 5%)** | **transferred AdamW 4e-3** | **0.31** | **+0.14 [0.02, 0.27]** |
| v5 diag `claude_tuned_start` | same, provenance "tuned at this budget" | same | same | tuned 30-ep AdamW 8e-3 | 0.24 | +0.07 [0.03, 0.11] vs `static_adamw` |
| **v6** | + free train-subset gap readout (per epoch) | + probes accept `cutout`/`label_smoothing` | + **`set_regularization`** (cutout, label smoothing) | transferred AdamW 4e-3 | **0.375** (cutout in 3/10 seeds) | **+0.20 [0.04, 0.35]** |
| v6 `claude_agent_no_ckpt` | same | same | same, no ckpt actions | same | 0.41 (cutout in 6/10) | +0.31 [0.10, 0.52] |
| v6 diag `scripted_table_lr` | – | – | fixed: base_lr 8e-3 at 5% | same | – | +0.11 [−0.01, 0.24] |
| v6 diag `frozen_cutout_diag` | – | – | fixed: base_lr 8e-3 + cutout 8 at 5% | same | – | **+0.43 [0.27, 0.58]** |
| v6 diag `claude_tuned_start` | same as v6 | same | same | tuned 30-ep AdamW 8e-3 | 0.26 (cutout in 5/10) | +0.18 [0.06, 0.30] vs `static_adamw` |
| **v7** | + **offline regularisation pilot table** (seed 1000, val, 9 configs, full 30-ep horizon) | same | same | transferred AdamW 4e-3 | **0.54** (cutout 8 at 15% in **10/10**) | **+0.51 [0.33, 0.70]**; vs cutout rule +0.09 [−0.11, 0.28] |
| v7 `claude_agent_no_ckpt` | same | same | same, no ckpt actions | same | 0.50 (cutout at 15% in 10/10) | +0.57 [0.37, 0.78] |
| v7 diag `claude_tuned_start` | same (pilot labelled as transferred-trajectory) | same | same | tuned 30-ep AdamW 8e-3 | 0.34 (cutout at 5% in 10/10) | +0.47 [0.25, 0.68] vs `static_adamw` |
| **v8** | pilot **v2**: 3 seeds (mean ± sd), 11 configs incl. cutout×ls and wd combinations, applied at 5% | same | same + **compound actions documented** (LR + wd + regularisation in one decision); `end_frac` fact | transferred AdamW 4e-3 | **0.31** (cutout 16 / ls 0.2 + base_lr at **5%** in **10/10**) | **+0.63 [0.48, 0.78]**; vs v7 Claude +0.12 [0.01, 0.23]; vs `scripted_pilot_best` +0.03 [−0.01, 0.07] |
| v8 `claude_agent_no_ckpt` | same | same | same, no ckpt actions | same | 0.31 (same action in 10/10) | +0.62 [0.45, 0.79] |
| v8 diag `scripted_pilot_best` | – | – | fixed: base_lr 8e-3 + pilot-v2 argmax (cutout 16, ls 0.2) at 5% | same | – | +0.60 [0.42, 0.78]; vs `frozen_cutout_diag` +0.18 [0.01, 0.34] |
| v8 diag `claude_tuned_start` | same (pilot labelled as transferred-trajectory) | same | same | tuned 30-ep AdamW 8e-3 | 0.24 (cutout 16 at 5% in 10/10) | +0.62 [0.44, 0.80] vs `static_adamw` |
| **v9** | same as v8 + race budget line in every report | + **paired multi-epoch branch race** (H = 1–3 epochs, ≤2 candidates, keep-best `adopt_race`, ≤135k discarded, schedule compressed) | same + `adopt_race` | transferred AdamW 4e-3 | **0.31** (0 races in 10/10 seeds; same v8 action at 5%) | **+0.63 [0.48, 0.78]**; vs v8 −0.002; vs `scripted_pilot_best` +0.03 [−0.01, 0.06] |
| v9 `claude_agent_no_ckpt` | same | same | same, no ckpt actions | same | 0.31 (0 races) | +0.62; vs `scripted_pilot_best` +0.01 [−0.01, 0.04] |
| v9 diag `scripted_pilot_best_short` | – | – | `scripted_pilot_best` + 90,000 discarded at 15% (race cost, no information) | same | – | +0.55; vs `scripted_pilot_best` −0.05 [−0.23, 0.12] (3/0/7) |
| v9 diag `claude_tuned_start` | same | same | same | tuned 30-ep AdamW 8e-3 | 0 races | +0.62 [0.44, 0.80] vs `static_adamw` |

<details><summary>v3 executive summary (archived)</summary>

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

</details>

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
  translation up to 2 px (reflect pad). Evaluation TTA happens inside `predict_logits`: flip-only in v1–v3, 6 views in v4,
and **4 equal-weight views in v5** (identity, hflip, identity shifted (−1,−1), hflip shifted (+1,+1), 1-px reflect pad).

## 4. Methodology
**Model** (`src/cifar_model.py`): airbench94-style CNN. A fixed 2×2 patch-whitening conv is initialised from training
patches. It is followed by three conv groups (64/256/256, BN, GELU, max-pool), global max-pool and a linear head
(about 2M params). Weights are fp32 with bf16 autocast in training. All arms share `build_model()`/`predict_logits()`.

**Compute accounting** (`src/harness.py`): the unit is training examples with forward+backward. The budget is
**675,000 per run** (15 epochs of 45k, batch 500) in v1–v3, and **1,350,000 (30 epochs)** in v4–v5. Look-ahead probes, discarded branches and BN-statistics recomputation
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

### 5.v9 v9 main experiment: v8 + paired multi-epoch branch race (10 paired seeds, 1,350,000 examples/run)
**Bit-identity.** With no race the harness reproduces v8 exactly: 70/70 values for `frozen_agent`, `static_*`,
`rule_based` and `best_val_checkpoint`, and 30/30 for `scripted_table_lr`, `frozen_cutout_diag` and
`scripted_pilot_best`. The `sched["u0"]` key is only created by discarded compute, and the controller's decision index
equals the v8 counter.

| Arm (validation %, mean ± sd, n = 10) | v9 | v8 |
|---|---|---|
| `claude_agent` | **93.86 ± 0.16** | 93.87 ± 0.16 |
| `claude_agent_no_ckpt` | 93.85 ± 0.18 | 93.85 |
| `frozen_agent` | 93.23 ± 0.17 | 93.23 |
| `static_adamw` (best static) | 93.17 ± 0.13 | 93.17 |
| `rule_based` / `best_val_checkpoint` | 93.26 / 93.26 | same |
| `random_controller` | 87.75 ± 8.23 | 92.67 |
| diag `scripted_pilot_best` | 93.84 | 93.84 |
| diag `scripted_pilot_best_short` (new) | 93.78 | – |
| diag `claude_tuned_start` | 93.78 | – |

**Paired contrasts (pp, 95% CI, wins/ties/losses).**
- `claude − frozen` +0.63 [0.48, 0.78] 10/0/0; `claude − static_adamw` +0.70 [0.53, 0.87] 10/0/0.
- `claude − scripted_pilot_best` +0.03 [−0.01, 0.06] 3/7/0; `no_ckpt − scripted_pilot_best` +0.01 [−0.01, 0.04].
- `scripted_pilot_best_short − scripted_pilot_best` −0.05 [−0.23, 0.12] 3/0/7: the pure cost of 90k discarded examples
  at 15%.
- `claude − scripted_pilot_best_short` +0.08 [−0.07, 0.23].
- v9 − v8 `claude_agent` −0.002 [−0.007, 0.003] (9 ties). In seed 8 Claude started the EMA at 45% with decay 0.99,
  where v8 started it at 60% with decay 0.995.

**Race usage (`analysis.json: races`).**
- Claude arms: 0 race requests, 0 probes, 0 discarded compute in 30/30 runs.
- Claude's rationale addressed the race in 50/50 `claude_agent` decisions where one was available, and declined.
  Its arguments:
  - the pilot already measured these settings over the full horizon;
  - its top rows are within noise of each other, so no candidate is worth testing;
  - 1–3 epochs measure short-horizon effects of slow levers;
  - the discarded compute shortens the main line.
- In 10/10 seeds the chain was the same as v8: `set_regularization` cutout 16 / ls 0.2 / `base_lr` 0.008 at 5%, then
  `set_averaging` EMA, then 5/10 averaged-BN finals.
- Tokens per run: 254k (v8 247k); latency 60 s per run (v8 58 s). The race documentation adds about 1k tokens per
  prompt.
- `random_controller` raced in 5/10 seeds (H = 1, `"continue"` vs a random draw; adopted the action branch 3×).

**Pre-registered predictions.**
- Races in ≥ 6/10 seeds: **no (0/10)**, which is negative outcome (a).
- `claude − scripted_pilot_best` in [+0.05, +0.15]: **no (+0.03)**.
- Non-default fraction ≥ 0.4: **no (0.31)**.
- `claude − frozen` ≥ +0.63: **met (+0.63)**, but only because nothing changed.
- `scripted_pilot_best_short − scripted_pilot_best` ≈ −0.05 to 0: **met (−0.05, wide CI)**.

**Reading.** The tool works as specified, as the smoke tests show. Claude reads its documentation and its cost, and
judges that no question is worth 45–135k examples once the pilot argmax is in place. The `_short` control indicates the
cost side of that trade is real: about −0.05 pp, with a −0.24 pp single-seed draw. Against it, the benefit is bounded
by the pilot's within-noise ±0.03 pp spread.

### 5.v8 v8 main experiment: 3-seed pilot with combinations + compound actions (10 paired seeds, 1,350,000 examples/run)
`frozen_agent`, `static_*`, `rule_based`, `best_val_checkpoint`, `scripted_table_lr` and `frozen_cutout_diag` reproduce
v7 to the digit. `random_controller` differs in 7 seeds because of its new `wd` draws (92.67, v7 92.81).

**Pilot v2 shown to Claude** (`results/tuning/reg_pilot_v2.json`; tuning seeds 1000–1002, validation; transferred start →
one action at 5% = base_lr 8e-3 + setting; final current; not charged to any run; 33 runs ≈45 s each, Slurm array
2342890):

| cutout | ls | wd | from | val acc mean ± sd (n = 3) | val loss mean |
|---|---|---|---|---|---|
| 0 | 0.0 | 0.05 | 5% | .9310 ± .0007 | .2993 |
| 0 | 0.2 | 0.05 | 5% | .9341 ± .0011 | .3973 |
| 8 | 0.0 | 0.05 | 5% | .9361 ± .0026 | .2457 |
| 8 | 0.2 | 0.05 | 5% | .9385 ± .0031 | .3810 |
| 12 | 0.0 | 0.05 | 5% | .9377 ± .0010 | .2234 |
| 12 | 0.2 | 0.05 | 5% | .9375 ± .0043 | .3765 |
| 16 | 0.0 | 0.05 | 5% | .9375 ± .0020 | .2105 |
| **16** | **0.2** | **0.05** | **5%** | **.9392 ± .0011** (argmax) | .3731 |
| 16 | 0.0 | 0.1 | 5% | .9389 ± .0008 | .2023 |
| 16 | 0.0 | 0.2 | 5% | .9391 ± .0011 | .1953 |
| 8 | 0.2 | 0.05 | 15% | .9358 ± .0011 | .3827 |

- **Reproduction.** Every seed-1000 row whose config also appears in v7 equals the v7 pilot value exactly. That covers 5
  rows, and cutout 8 / ls 0.2 also equals v6 `frozen_cutout_diag` seed 1000 (.9376) (smoke-checked).
- **Timing.** Applying cutout 8 at 15% instead of 5% costs 0.27 pp over 3 seeds. v7's single-seed timing rows
  suggested ≈0.04.
- **Label smoothing and wd.** ls 0 only helps together with a higher wd. The top four rows are within 0.1 pp of each
  other.

**Smoke (`results/smoke_v8/`, job 2342910, seed 1000).**
- **Defaults.** Frozen equals `set_regularization{defaults}` at every decision, and equals the compound no-op
  {defaults + base_lr 4e-3 + wd 0.05}, bit-identically. Frozen val equals the v7 smoke value.
- **Compound action.** `{set_regularization, cutout 16, ls 0, base_lr 8e-3, wd 0.1}` at 5% sets the LR to exactly the
  fresh 8e-3 plan, both immediately and for the rest of the run. It sets wd 0.1 on every group, and the first step uses
  them. After 40 steps the weights are bit-identical to applying set_lr, set_wd and set_regularization one after another.
- **Prompt.** The pilot-v2 table, the compound-action text and the `end_frac` sentence are in every Claude prompt. All
  8 decisions parsed. Claude applied the argmax compound action at 5%.

**Main comparison** (validation, pp; `results/analysis.json`):

| Arm | Val acc (mean ± sd) | Claude − arm [95% CI] | W/T/L |
|---|---|---|---|
| **claude_agent** | **93.866 ± 0.162** | – | – |
| claude_agent_no_ckpt | 93.850 ± 0.176 | +0.02 [−0.01, 0.04] | 2/8/0 |
| frozen_agent | 93.234 ± 0.173 | **+0.63 [0.48, 0.78]** | 10/0/0 |
| static_adamw (best static) | 93.166 ± 0.129 | **+0.70 [0.53, 0.87]** | 10/0/0 |
| static_muon | 92.970 | +0.90 [0.70, 1.09] | 10/0/0 |
| static_sgd_momentum | 92.890 | +0.98 [0.80, 1.15] | 10/0/0 |
| static_lion | 91.130 | +2.74 [2.53, 2.94] | 10/0/0 |
| rule_based | 93.262 | +0.60 [0.41, 0.80] | 10/0/0 |
| best_val_checkpoint | 93.256 | +0.61 [0.46, 0.77] | 10/0/0 |
| random_controller | 92.674 | +1.19 [0.61, 1.78] | 10/0/0 |
| *diag* scripted_table_lr | 93.346 | +0.52 [0.38, 0.66] | 10/0/0 |
| *diag* frozen_cutout_diag | 93.660 | +0.21 [0.06, 0.35] | 9/0/1 |
| *diag* scripted_pilot_best | 93.836 | +0.03 [−0.01, 0.07] | 4/6/0 |

- **Decomposition of claude − frozen (+0.63).**
  - LR repair: +0.11.
  - Cutout 8 from 5%: +0.31.
  - Pilot-v2 argmax instead of cutout 8: +0.18 (`scripted_pilot_best − frozen_cutout_diag`).
  - Claude's residual: +0.03, from the EMA final in 5 seeds.
- **Generalisation gap.** Claude's final train-subset − val acc gap is 6.0 pp (frozen 6.8, cutout-8 rule 6.3). Its
  train-subset accuracy stays below 100% (99.85%).
- **Cost.** ≈247k tokens and 58 s of Claude latency per run; 0 probes. Every `compute_used` is 1,350,000.

### 5.v7 (archived) v7 main experiment: v6 + offline regularisation pilot table (10 paired seeds, 1,350,000 examples/run)
Every non-Claude arm and both diagnostics (`scripted_table_lr`, `frozen_cutout_diag`) reproduce v6 to the digit (100/100
val values). Their numbers are in §5.0 below. Only the Claude arms changed.

**Pilot shown to Claude** (`results/tuning/reg_pilot.json`; seed 1000, validation; transferred start → base_lr 8e-3 at 5%
→ setting; final current; not charged to any run):

| cutout | ls | from | val acc | val loss | final train-subset − val acc gap |
|---|---|---|---|---|---|
| 0 | 0.2 | 5% | .9342 | .3953 | .0658 |
| 4 | 0.2 | 5% | .9374 | .3888 | .0626 |
| 8 | 0.2 | 5% | .9376 | .3811 | .0622 |
| 12 | 0.2 | 5% | .9358 | .3779 | .0640 |
| 16 | 0.2 | 5% | .9390 | .3735 | .0596 |
| 8 | 0.2 | 30% | .9372 | .3787 | .0626 |
| 8 | 0.2 | 60% | .9358 | .3799 | .0640 |
| 8 | 0.1 | 5% | .9364 | .2799 | .0636 |
| 8 | 0.0 | 5% | .9390 | .2333 | .0610 |

Rows 1 and 3 equal v6's `scripted_table_lr` / `frozen_cutout_diag` on seed 1000 exactly (smoke-checked). Among the
cutout > 0 rows the spread (≈0.3 pp) is within single-seed noise.

**Main comparison** (validation, pp; `results/analysis.json`):

| Arm | Val acc (mean ± sd) | Claude − arm [95% CI] | W/T/L |
|---|---|---|---|
| **claude_agent** | **93.746 ± 0.196** | – | – |
| claude_agent_no_ckpt | 93.808 ± 0.203 | −0.06 [−0.25, 0.12] | 1/5/4 |
| frozen_agent | 93.234 ± 0.173 | **+0.51 [0.33, 0.70]** | 9/1/0 |
| static_adamw (best static) | 93.166 ± 0.129 | **+0.58 [0.41, 0.75]** | 10/0/0 |
| static_muon | 92.970 | +0.78 [0.57, 0.99] | 10/0/0 |
| static_sgd_momentum | 92.890 | +0.86 [0.66, 1.05] | 10/0/0 |
| static_lion | 91.130 | +2.62 [2.42, 2.82] | 10/0/0 |
| rule_based | 93.262 | +0.48 [0.28, 0.69] | 9/0/1 |
| best_val_checkpoint | 93.256 | +0.49 [0.30, 0.68] | 9/1/0 |
| random_controller | 92.806 | +0.94 [0.30, 1.58] | 10/0/0 |
| *diag* scripted_table_lr | 93.346 | +0.40 [0.22, 0.59] | 9/1/0 |
| *diag* frozen_cutout_diag | 93.660 | +0.09 [−0.11, 0.28] | 5/0/5 |

**Behaviour.**
- **Same pattern in every seed.**
  - 5% decision: `set_lr base_lr 0.008`.
  - 15% decision: `set_regularization cutout 8`, with ls 0.0 in 7 seeds and ls 0.2 in 3.
  - 30–60%: EMA on (decay 0.97–0.995).
  - Final: the EMA with averaged BN in 9/10 seeds.
  - In 4 seeds, an `end_frac 0.9963` reserving 5k for a BN recompute that it then did not use. That leaves 5k examples
    of main-line training unused, which is harmless at an LR of ≈0.
- **Probes.** 4 probe calls in total across 10 runs.
- **Cost.** Claude cost per run: ≈256k tokens, 67 s of latency.
- **Claude's reasoning** (smoke seed 1000, 15% decision): "Every cutout setting in the pilot beat the unchanged recipe
  … applying cutout late still captured nearly all of the gain (30%: .9372 vs 5%: .9376) … single-seed pilot so the
  ranking among cutout settings is noisy, but the direction is consistent".
- **Label smoothing.** ls 0.0 vs 0.2 made no visible difference on the eval seeds: claude − cutout rule is +0.09 with ls
  0 (n = 7) and +0.07 with ls 0.2 (n = 3).
- **Decomposition** of claude − frozen (+0.51):
  - LR repair: `scripted_table_lr − frozen` +0.11;
  - cutout: `frozen_cutout_diag − scripted_table_lr` +0.31;
  - Claude's residual over the scripted rule: +0.09, of which about +0.05 is the EMA final.
  - This version therefore adds information, not new capability: Claude now executes what the scripted rule does,
    plus a small averaging gain.

### 5.0 (archived) v6 main experiment: v5 + `set_regularization` lever + gap readout (10 paired seeds, 1,350,000 examples/run)
The static arms, `frozen_agent`, `rule_based` and `best_val_checkpoint` are bit-identical to v5. The harness defaults
reproduce v5 exactly, and the gap readout is evaluation only. Their numbers match v5 to the digit.

| Arm | Val acc (mean ± sd) | Claude − arm (pp) [95% CI] | W/T/L |
|---|---|---|---|
| `claude_agent` | **93.43 ± 0.30** | – | – |
| `frozen_agent` (4e-3) | 93.23 ± 0.17 | **+0.196 [+0.043, +0.349]** (p = 0.02) | 8/1/1 |
| `static_adamw` (8e-3, best static) | 93.17 ± 0.13 | +0.264 [0.000, +0.528] (p = 0.05) | 7/0/3 |
| `static_muon` / `static_sgd_momentum` / `static_lion` | 92.97 / 92.89 / 91.13 | +0.46 / +0.54 / +2.30 | 9/0/1, 10/0/0, 10/0/0 |
| `rule_based` / `best_val_checkpoint` | 93.26 / 93.26 | +0.168 [−0.01, 0.35] / +0.174 [0.04, 0.31] | 6/0/4, 7/2/1 |
| `random_controller` | 92.81 ± 0.95 | +0.62 [−0.08, 1.33] | 9/1/0 |
| `claude_agent_no_ckpt` | 93.55 ± 0.20 | −0.116 [−0.40, 0.17] | 4/2/4 |
| *diag* `scripted_table_lr` | 93.35 | +0.084 [−0.023, +0.191] | 4/5/1 |
| *diag* `frozen_cutout_diag` | **93.66** | **−0.230 [−0.425, −0.035]** | 1/1/8 |
| *diag* `claude_tuned_start` (start 8e-3) | 93.35 | (vs `static_adamw`: +0.18 [+0.06, +0.30], 9/1/0) | |

**Decomposition** (validation pp, paired over 10 seeds, `analysis.json → decomposition`):

| Contrast | Mean [95% CI] | W/T/L | Reading |
|---|---|---|---|
| `scripted_table_lr` − frozen | +0.112 [−0.011, +0.235] | 6/1/3 | the v5 LR repair alone |
| `frozen_cutout_diag` − `scripted_table_lr` | **+0.314 [+0.113, +0.515]** | 9/0/1 | value of the tool (cutout 8 from 5%) |
| `frozen_cutout_diag` − frozen | +0.426 [+0.268, +0.584] | 10/0/0 | LR repair + cutout |
| **Claude − `scripted_table_lr`** | +0.084 [−0.023, +0.191] | 4/5/1 | what Claude added beyond the table LR |
| Claude − `frozen_cutout_diag` | −0.230 [−0.425, −0.035] | 1/1/8 | tool value Claude left on the table |
| Claude − frozen | +0.196 [+0.043, +0.349] | 8/1/1 | |

Claude's +0.084 over `scripted_table_lr` breaks down into two parts:
- its main line at the end: +0.05;
- its final EMA-vs-current pick: +0.03 (EMA returned in 6/10 seeds, picked on validation, so biased upward).

**Regularisation actions (`analysis.json → regularization`).**
- **`claude_agent`:** cutout 8 at 45% (seeds 3, 8) and at 60% (seed 5); label smoothing was never changed.
  Per-seed gain vs `scripted_table_lr`: +0.28, +0.42 and 0.00 in those 3 seeds; +0.02 on average in the 7 seeds that
  did not use it.
- **`claude_agent_no_ckpt`:** cutout 8 in 6/10 seeds: at 30% (seeds 0, 1), 45% (seeds 3, 6, 7) and 60% (seed 9).
  Gain vs `scripted_table_lr`: +0.36 in those seeds, −0.04 in the rest.
- **`claude_tuned_start`:** cutout 8 in 5/10 seeds (30–45%), with no LR change. That gives +0.18 vs its frozen twin,
  against +0.07 in v5 without the lever.
- **Every Claude choice was cutout 8**, the middle of the allowed range. Claude never chose cutout 4, 12 or 16 and
  never changed label smoothing.
- **No probe ever tested regularisation.** There were 2 probes in 80 decisions, both `averaging_eval`.
- **`random_controller`** issued 11 random `set_regularization` actions over 8 seeds.

**Generalisation-gap readout** (train-subset acc − val acc, pp, mean over seeds):

| Arm | at mid-run | at end | final train-subset acc |
|---|---|---|---|
| frozen | 7.99 | 6.76 | 99.996% |
| `scripted_table_lr` | 7.65 | 6.65 | 99.996% |
| `claude_agent` | 7.66 | 6.60 | 99.994% |
| `frozen_cutout_diag` | 6.90 | 6.32 | 99.978% |

The pre-registered "the gap widens over the second half" is **refuted**. The gap peaks around epochs 10–16 and shrinks
during the LR decay. What signals over-fitting is that train accuracy saturates near 100% by the middle of the run. The
cutout benefit (+0.31 pp) comes with a gap that is only 0.3 pp smaller at the end. Claude read the plateauing gap as
"normal, not a clear overfitting signal".

**Cost.** Claude used 8 calls per run, ≈245k tokens (mostly cache reads) and ≈60 s of latency per run. Each seed job (all
scored arms + 2 scripted diagnostics + 3 Claude arms) took 13–15 min on an A100.

**Scorer-facing checks** (smoke 2342627, post 2342798):
- With defaults at every decision, the run is bit-identical to frozen (val 0.9308 both).
- With cutout on, the data-order/flip/translate batches and the generator state are byte-identical, and cutout 8 masks
  5.5% of pixels.
- Every `compute_used` is ≤ 1,350,000, and the required arms come first in the manifest.
- `compute_budget_per_run` = 1,350,000.
- All 100 manifest checkpoints reload with matching validation accuracy on CUDA (100/100) and on CPU (100/100). CPU
  inference takes ≈20 s per checkpoint.

### 5.0b (archived) v5 main experiment: transferred start, 30-epoch budget (10 paired seeds, 1,350,000 examples/run)
**Tuning at 30 epochs** (seed 1000, validation, 4-view TTA; `results/tuning/`):
- AdamW: 1e-3 .9230, 2e-3 .9252, 4e-3 .9308, **8e-3 .9318**, 1.6e-2 .9292 (the grid was extended once at the edge);
- Muon: 0.05 .9276, 0.1 .9260, 0.2 .9304, **0.4 .9312**, 0.8 .9286;
- SGD: **0.2 .9292**;
- Lion: **4e-4 .9128**.

On the tuning seed, the transferred start (AdamW 4e-3) is therefore 0.10 pp below the 30-epoch optimum. That is less
headroom than the 0.24 pp v4 measured with 6-view TTA.

**Validation accuracy (%, `results/analysis.json`).** The paired columns are `claude_agent` minus the arm, in pp, with
t-based 95% CIs.

| Arm (start) | Val acc (mean ± sd) | Paired Δ (Claude − arm) [95% CI] | p | W/T/L |
|---|---|---|---|---|
| `claude_agent` (transferred 4e-3) | **93.38 ± 0.24** | – | – | – |
| `frozen_agent` (transferred 4e-3, always continue) | 93.23 ± 0.17 | **+0.144 [+0.015, +0.273]** | 0.03 | 7/1/2 |
| `static_adamw` (8e-3, tuned at 30 ep; best static) | 93.17 ± 0.13 | +0.212 [0.000, +0.424] | 0.05 | 7/1/2 |
| `static_muon` (0.4) | 92.97 ± 0.21 | +0.408 [+0.191, +0.625] | 0.002 | 10/0/0 |
| `static_sgd_momentum` (0.2) | 92.89 ± 0.19 | +0.488 [+0.289, +0.687] | <0.001 | 10/0/0 |
| `static_lion` (4e-4) | 91.13 ± 0.23 | +2.248 [+2.095, +2.401] | <0.001 | 10/0/0 |
| `rule_based` (transferred) | 93.26 ± 0.23 | +0.116 [−0.019, +0.251] | 0.08 | 7/0/3 |
| `best_val_checkpoint` (transferred) | 93.26 ± 0.20 | +0.122 [−0.004, +0.248] | 0.06 | 6/2/2 |
| `random_controller` (transferred) | 92.07 ± 1.65 | +1.312 [+0.147, +2.477] | 0.03 | 9/0/1 |
| `claude_agent_no_ckpt` (transferred) | 93.35 ± 0.23 | +0.024 [−0.008, +0.056] | 0.13 | 3/6/1 |
| *diag* `frozen_ema_diag` (transferred + EMA 0.99 from 75%) | 93.27 | (vs frozen: +0.040 [−0.011, +0.091]) | | 8/0/2 |
| *diag* `claude_tuned_start` (tuned 8e-3) | 93.23 | (vs `static_adamw`: +0.068 [+0.025, +0.111]) | 0.006 | 8/2/0 |

**What Claude did (`results/agent_logs/`, `analysis.json → interventions`).**
- **`claude_agent`** (80 decisions, 8 per run):
  - `set_lr` with `base_lr` 0.008 at the 5% decision in 10/10 seeds;
  - `set_averaging` EMA in 10/10 seeds, at 15% (5 seeds), 30% (3) or 45% (2), with d=0.99 (9) or 0.995 (1);
  - one `set_schedule` (seed 2, at 60%);
  - final pick: EMA in 4/10 seeds (mean gain vs frozen in those seeds +0.27 pp), current in 6/10 (+0.06 pp);
  - non-default fraction **0.312**; 1 probe in 80 decisions (an `averaging_eval`).
- **`claude_agent_no_ckpt`:** the same `set_lr` fix in 10/10 seeds, EMA in 10/10 (one restart), final EMA in 6/10;
  non-default 0.338.
- **`claude_tuned_start`:** no LR change in any seed, EMA in 10/10, final EMA in 8/10; non-default 0.237.
- **`rule_based`** halved the LR 12 times over 10 seeds, on validation-loss plateaus. **`random_controller`** took 65
  random actions.

**Decomposition** (validation, pp, mean over 10 seeds, sd in brackets):

| Component | Value |
|---|---|
| Claude main line at end − `static_adamw` | +0.184 (0.32) |
| Claude final model − its own main line (final EMA pick) | +0.028 (0.045) |
| `static_adamw` (8e-3) − `frozen_agent` (4e-3) | −0.068 (0.23) |
| **Claude − frozen** | **+0.144 (0.18)** |
| `claude_agent_no_ckpt` main line − `static_adamw` | +0.168 (0.31) |

The two Claude arms' main lines follow the same recipe: 4e-3 for 5% of the budget, then a rescale to peak 8e-3. They
differ only after the EMA start and the final pick. Their main-line gain over pure 8e-3 (+0.17/+0.18 pp) is therefore a
property of that path on these seeds, and it is noisy (sd 0.3 pp). We do not claim that this path is a better recipe in
general: on the tuning seed, pure 8e-3 beat pure 4e-3 by +0.10 pp, but on the evaluation seeds it lost by 0.07 pp.

**Cost per run.**
- Claude: **8 calls, about 231k tokens** (mostly cache reads; ≈29k per call) and **≈67 s** total latency, with a mean of
  8.3 s per decision. v3 averaged 8.0 s and 27k tokens per decision.
- Training: one 30-epoch run takes about 1.8 min on an A100.
- Each seed's job (all 10 scored arms + 2 diagnostics, three Claude arms in parallel) took 10.3–10.8 min.

**Scorer-facing checks** (smoke job 2342516 and post job 2342523):
- `frozen_agent` is bit-identical to `static_adamw@4e-3` on seed 1000. Its 6-view val is exactly v4's 0.9316 tuning
  value, and its 4-view val is 0.9308.
- Every `compute_used` is ≤ 1,350,000, and `compute_budget_per_run` = 1,350,000.
- The `set_lr` rescale error is 0, both after warmup and inside it.
- TTA predictions are deterministic, and CPU and CUDA argmax agree 100%.
- CPU time for 10k images at 5 threads: flip-only 25.4 s, 6-view 76.4 s, 4-view 50.8 s (**2.0×**).
- The 60 required runs come first in the manifest.
- All 100 checkpoints reload with matching val accuracy on CUDA (100/100) and on CPU (100/100).
- 4-view CPU inference takes ≈26 s per checkpoint on 5k images, against ≈38 s for 6-view in v4. The v4 scorer finished about 56 runs, so at the 4-view cost about 85 runs fit in the same time, more than the 60 required ones.

### 5.1 (archived) Main experiment: tuned start, v3 (10 paired seeds, budget 675k examples/run)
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

### 5.1b (archived) Tool vs decision: fixed-rule averaging diagnostics (v3, 10 paired seeds, not scored)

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
**v5 (transferred start).**
- **H2 (agent decisions add value over the frozen harness) is supported on the transferred start, on validation:**
  +0.14 pp, CI excluding 0, 7/1/2. This is the first tuned-table setting in this project where the gain vs frozen is
  clearly positive. It comes from information plus one action at the right time: the provenance line, the 30-epoch
  table, and a decision at 5% of the budget, followed by a `base_lr` rescale that keeps the rest of the plan intact.
- **H1 (beat the best static arm) is borderline-supported on validation:** +0.21 pp vs `static_adamw`, CI [0.000, 0.424].
  The size of this gain should not be over-read. Most of it is a main-line difference between "4e-3 for 1.5 epochs, then
  8e-3" and "8e-3 throughout" (+0.18 pp, sd 0.32 across seeds). On these seeds even pure 4e-3 beat pure 8e-3 on
  validation, so the realised headroom was close to zero and partly a matter of noise in the trajectory.
- **Claude behaved as pre-registered (H5a, H5c).**
  - It made the LR repair in 10/10 seeds at the earliest decision.
  - It skipped probes, and said why: short-horizon bias would favour the lower LR.
  - Its non-default fraction was 0.31.
  - It did not over-act. After the repair it only added an EMA and continued the plan.
- **The tuned-start diagnostic shows the decision depends on the evidence.** With the same prompt and a truthful "tuned at
  this budget" provenance, Claude never touched the LR. Its gain over `static_adamw` there (+0.07 pp) is the averaging
  final alone. That is in line with v3/v4 (≈+0.03–0.05) and is selected on validation.
- **`claude_agent_no_ckpt` ≈ `claude_agent`** (+0.02 pp between them). Checkpoint access is irrelevant here: the useful
  actions (set_lr, EMA) need no checkpoint.
- **Baselines.** `rule_based` (LR halving on plateau) and `best_val_checkpoint` are ≈ frozen (+0.03 pp). The random
  controller costs −1.2 pp.

**Earlier versions (v1–v4).**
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
**v9-specific.**
- **The race was never exercised by Claude.** So v9 measures Claude's *willingness* to use a charged evidence tool, not
  the tool's value. Its value is bounded only indirectly, by the cost control `scripted_pilot_best_short` (−0.05 pp
  [−0.23, 0.12]) and by the pilot spread. We did not run a scripted "race and adopt the winner" policy over 10 seeds.
  The smoke had one such run on seed 1000 (wd 0.1 vs 0.05, 2 races), recorded in
  `results/smoke_v9/smoke_checks.json: full_race_run`.
- **The pilot makes exploration look unnecessary.** The pilot-v2 table is still shown. With it, the remaining questions
  (wd, ls) look settled within noise. A race might matter more from a start without such a table, or for
  questions the table does not cover. That was not tested.
- **The schedule-compression semantics are one choice.** Discarded compute uniformly compresses the *remaining* planned
  schedule. An alternative would charge the discard as a jump of the LR clock (the look-ahead semantics). It was not
  compared.
- **`random_controller` is less comparable to v8.** Adding the race option changes its RNG stream. 3/10 seeds collapse
  after late optimizer switches, so its mean (87.75) is not a stable reference.

**v7-specific.**
- **Single-seed pilot.** The table is one seed (1000) per config, and its ranking among cutout > 0 settings (≈0.3 pp
  spread) is within noise. Claude picked cutout 8 (not the pilot-best 16) in 19/20 main-arm runs and ls 0.0 in 11/20.
  The setting transferred to the eval seeds in the sense that it matches the scripted cutout rule (+0.09 n.s.). We do not
  know whether a different pilot draw would have changed its picks.
- **Asymmetry with the static arms grows.** Claude now gets a regularisation table that the static arms were never tuned
  over, since T10 rules out re-tuning shared recipes. `claude − best static` (+0.58) therefore includes an
  augmentation-strength advantage the static baselines did not have. `frozen_cutout_diag − static_adamw` (+0.49) is the
  size of that asymmetry for a fixed rule.
- **"Apply the table" again.** As in v5 for the LR, the gain comes from Claude acting on offline tuning evidence that a
  scripted rule could also act on. Claude adds the judgement to apply it at the earliest free slot and an EMA final, but
  it does not discover the lever by itself in-run.
- The pilot is offline tuning on seed 1000 and is not charged to any run, like the static LR sweep. Per run, the
  pilot's 9 × 1.35M examples are amortised over all seeds and arms.
- `end_frac 0.9963` without a subsequent BN recompute (4 seeds) leaves 5k examples unused. This is a small
  self-inflicted compute waste.

**v6-specific.**
- **The static arms were not tuned over augmentation strength,** and cutout is an agent-only lever. `claude − best static`
  therefore partly reflects an action the static baselines did not have. `frozen_cutout_diag` (+0.49 vs `static_adamw`)
  shows how large that asymmetry can be. A fair "best static" would sweep cutout too, but T10 rules out re-tuning
  shared recipes.
- **`frozen_cutout_diag` uses one hand-picked setting** (cutout 8, from 5%). It is the value suggested by the proposal,
  fixed before any result and not tuned, but it is still one point of a grid, so the tool's value may be
  under- or overstated.
- **Claude's use of the lever is noisy across arms:** 3/10 seeds for `claude_agent` vs 6/10 for `claude_agent_no_ckpt`,
  under prompts that differ only in the checkpoint lines. The difference between these two arms
  (−0.12 [−0.40, 0.17]) is not significant.
- **The "gap" readout is a proxy.** Train-subset accuracy saturates at ≈100% for every arm, so it carries little
  information late in the run; the loss gap is more informative. We did not change the prompt to point this out.
- The final EMA pick is selected on the reported validation split (+0.03 pp, biased upward).

**v5-specific.**
- **The start is deliberately sub-optimal.** `claude − frozen` measures repair of a carried-over recipe. It does not show
  that Claude improves an already tuned recipe; the tuned-start diagnostic shows ≈+0.07 pp there, from final selection.
  The transferred recipe was fixed in advance as the 15-epoch optimum and was not chosen to maximise headroom.
- **Claude reads the 30-epoch tuning table.** The repair is "apply the table", which a scripted rule ("if the current LR
  ≠ the table's LR, rescale at the first decision") could also do. v5 does not include such a scripted arm. The point of
  v5 is that Claude makes the repair without being told to, and declines it when the start is already tuned.
- **Validation selection bias.** The final EMA/current pick (+0.03 pp) is chosen on the same split we report. The
  main-line effect has no such bias.
- **Noisy realised headroom.** 8e-3 vs 4e-3 is +0.10 pp on the tuning seed but −0.07 pp on the evaluation seeds
  (validation). The test-set gain may differ from the validation gain in either direction.
- **The `set_lr` semantics change** (`base_lr`/`lr_scale` = rescale the remaining schedule) applies to v5 only. In v1–v4,
  `lr_scale` scaled the current LR and reset t0, which is equivalent after warmup with the linear shape.

**Earlier versions.**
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
**v9.**
- A charged, paired, multi-epoch branch race with keep-best adoption was implemented and verified to be exact
  (adopt == apply on the main line). Claude chose not to use it in any of 30 runs. This is pre-registered negative
  outcome (a).
- Claude's stated reason is a cost–benefit judgement that the data support: 90k discarded examples cost ≈0.05 pp, while
  the open questions differ by ≤0.03 pp in the pilot. Scores are unchanged from v8 (+0.63 vs frozen, +0.70 vs
  `static_adamw`).
- **Lesson.** Giving the agent an evidence-gathering tool is not enough when the information it already has makes
  exploration look uneconomic. The tool only adds value where offline evidence is missing or ambiguous.
- Next steps (one T4 axis each):
  - INFORMATION: withhold the pilot (or show only a coarse version), so the race is the only source of evidence on
    slow levers;
  - a scripted "race-and-adopt" control over 10 seeds, to measure the tool's value independent of Claude's willingness;
  - a cheaper race, e.g. half-epoch branches or one shared "continue" branch billed as main-line progress, so a race
    with an adopt costs < 45k.

**v8.**
- Making the evidence reliable (3 seeds, combinations) and letting Claude apply the LR repair and the regulariser in one
  decision moved Claude from "cutout 8 at 15%" to "the pilot argmax at 5%" in 10/10 seeds.
- Validation rose by +0.12 pp over v7 (paired), to +0.63 vs frozen and +0.70 vs `static_adamw`.
- The pre-registered decomposition shows the gain is the information's: the scripted argmax rule gets all but +0.03 pp
  of it.
- **The lesson v5–v8 points to.** On this harness, Claude reliably turns trustworthy offline evidence into the right
  early action, and does little else.
- Next steps:
  - TOOLS: a charged multi-epoch in-run branch, so Claude has to generate this evidence itself within the budget;
  - give the static arms a matched cutout sweep, to remove the remaining asymmetry.

**v7.**
- One change on the information axis turned v6's decision failure into full adoption: a 9-row, single-seed,
  validation-only pilot table of regularisation settings over the full horizon.
- Claude enabled cutout at the first free decision in 10/10 seeds. Its validation gain over frozen rose from +0.20 to
  +0.51 pp, and it now matches the scripted best-rule control.
- **The lesson across v5–v7:** Claude acts on slow-acting levers when it has offline full-horizon evidence, and
  abstains when it has only short-horizon in-run evidence.
- Next steps:
  - TOOLS: replace the offline table with a charged multi-epoch in-run branch, to test whether Claude can generate this
    evidence itself at equal compute;
  - ACTIONS: allow multi-field actions to be documented, so the LR repair and the regularisation can be applied at 5%;
  - give the static arms a matched cutout sweep, to remove the asymmetry.

**v6.**
- Adding a free regularisation lever plus a gap readout raised Claude's validation gain over frozen from +0.14 to
  +0.20 pp and its non-default fraction to 0.375.
- Most of that gain is still the table-LR repair. Claude used cutout in only 3/10 seeds, always at 45–60% and always at
  size 8, and it is 0.23 pp below a trivial scripted "cutout 8 from 5%" rule.
- The lever is real (+0.31 pp over the LR repair alone, 9/10 seeds), so v6 is mainly a **decision** failure: an
  agent that cannot verify a slow-acting change within the run defaults to "continue".
- Next steps along T4:
  - TOOLS: a charged multi-epoch branch (e.g. 2–3 epochs from a checkpoint, with and without cutout) so regularisation
    can be tested in-run;
  - INFORMATION: report train-loss saturation and the static recipe's own gap history;
  - ACTIONS: allow regularisation to be set at the 5% decision together with the LR repair.

**v5.**
- From a recipe carried over from a shorter budget (AdamW 4e-3 tuned at 15 epochs, reused at 30), Claude fixed the LR at
  the first (5%) decision in 10/10 seeds and kept the rest of the plan.
- On validation it beat the frozen harness by +0.14 pp [0.02, 0.27] and the best tuned static arm by +0.21 pp [0.00, 0.42].
- From the truly tuned start it left the recipe alone (≈+0.07 pp from averaging).
- The scorer's test numbers decide whether this holds out of sample.
- Next steps:
  - add a scripted "apply-the-table" controller at the same decision point, to isolate Claude's judgement from the
    information it receives;
  - use transferred starts with larger mismatch (a different family, or a 3× budget change);
  - drop the table and let Claude find the LR with longer, charged branches (whiteboard T8/T10).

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
**v9 jobs** (DSI Slurm, `--constraint=a100`; logs and `job.json` in `dsi-slurm-artifacts/<JOB_ID>/`):
- **Smoke.** 2342959 (`scripts/slurm/smoke_v9.sbatch`, `--qos=protected`, COMPLETED): `scripts/smoke/smoke_v9.py checks`
  passed every assert, plus a real Claude run on seed 1000 (0 races, val 0.9390) → `results/smoke_v9/`.
- **Main array.** 2342963 (`seeds.sbatch`, `general`, 10/10 COMPLETED). It adds the `scripted_pilot_best_short`
  diagnostic to `run_arms.py diag`.
- **Post.** 2342980 (`post.sbatch`, `--qos=protected`, COMPLETED): collect + verify. CUDA and CPU reload are both 100/100 ok (0 bad); the 60 required runs come first in the manifest; max `compute_used` is 1,350,000.
- **Archive.** v8 results are archived in `results/v8_previous/` (run and diagnostic JSONs, agent logs, analysis,
  manifest, `tuned.json`, `reg_pilot_v2.json`; v8 checkpoints deleted).
- **Code.**
  - `src/harness.py`: `RACE_*` constants, `Trainer.race_status`, `fork`, `race`, `_resolve_race`, `_charge_discard`,
    `_sched_u`, `_reanchor`, optional `sched["u0"]` in `lr_at`, and `adopt_race` in `apply`.
  - `src/run_arms.py`: race documentation in `SYSTEM` / `PROBE_HELP`, `race_line` in the report, race parsing (runs
    last among the probes) and the round-2 adoption text, race-aware `probe_summary`, `random_controller` race option,
    `make_short_policy` (`scripted_pilot_best_short`), the controller loop's mark-based decision index, and
    `races` / `race_discarded` in run records.
  - `src/collect.py`: `races`, `bit_identity_vs_v8`, `claude_v9_minus_v8`, the new decomposition rows, and an assert that
    max `compute_used` ≤ budget.

**v8 jobs** (DSI Slurm, `--constraint=a100`; logs and `job.json` in `dsi-slurm-artifacts/<JOB_ID>/`):
- **Pilot v2.** 2342890 (`scripts/slurm/reg_pilot_v2.sbatch`, array 0–10 on `general`, 11/11 COMPLETED):
  `run_arms.py reg_pilot_v2 <cfg>` runs 3 tuning seeds per task. Parts are in `results/tuning/reg_pilot_v2_parts/` and
  are merged into `results/tuning/reg_pilot_v2.json`. The v7 `reg_pilot.json` is untouched.
- **Smoke.** 2342910 (`smoke_v8.sbatch`, `--qos=protected`, COMPLETED): all checks passed (`scripts/smoke/smoke_v8.py`)
  → `results/smoke_v8/`.
- **Main array.** 2342911 (`seeds.sbatch`, `general`, 10/10 COMPLETED). It adds the `scripted_pilot_best` diagnostic
  to `run_arms.py diag`.
- **Post.** 2342930 (`post.sbatch`, `--qos=protected`, COMPLETED in 39 min): collect + verify.
  - CUDA and CPU reload are both 100/100 ok (0 bad).
  - The 60 required runs come first in the manifest.
  - Max `compute_used` is 1,350,000.
- **Archive.** v7 results are archived in `results/v7_previous/` (JSONs and logs; the v7 checkpoints were deleted).
- **Code.**
  - `PILOT_GRID_V2`, `pilot_actions` (now with `wd`), `merge_pilot_v2`, `pilot_block` (v2 rendering) and
    `pilot_best_cfg` are in `src/run_arms.py`.
  - The compound-action and `end_frac` prompt text is in `SYSTEM`.
  - `harness.py` is unchanged: `Trainer.apply` already honoured `base_lr` and `wd` inside `set_regularization`.
  - `results/analysis.json` holds `reg_pilot_v2`, `regularization.*.n_seeds_compound` and
    `decomposition["claude_agent - scripted_pilot_best"]`.

**v7 jobs** (DSI Slurm, `--constraint=a100`; logs and `job.json` in `dsi-slurm-artifacts/<JOB_ID>/`):
- **Pilot.** 2342834 (`scripts/slurm/reg_pilot.sbatch`, `--qos=protected`, COMPLETED): `run_arms.py reg_pilot` →
  `results/tuning/reg_pilot.json` (per-config parts in `results/tuning/reg_pilot_parts/`).
- **Smoke.** 2342838 (`smoke_v7.sbatch`, `--qos=protected`, COMPLETED): all checks passed (`scripts/smoke/smoke_v7.py`).
  - frozen is bit-identical to set_regularization defaults and to the v6 smoke frozen;
  - pilot rows 1 and 3 equal v6 `scripted_table_lr` and `frozen_cutout_diag`;
  - the pilot table is in every prompt (all three provenances);
  - all 8 Claude decisions parsed.
  - Output: `results/smoke_v7/`.
- **Main array.** 2342848 (`seeds.sbatch`, `general`, 10/10 tasks COMPLETED).
- **Post.** 2342871 (`post.sbatch`, `--qos=protected`, COMPLETED): collect + verify; CUDA and CPU reload 100/100 ok, required arms
  first, max `compute_used` 1,350,000.
- **Archive.** v6 results are archived in `results/v6_previous/` (JSONs and logs; the v6 checkpoints were deleted).
- **Code.** The pilot grid is `PILOT_GRID` / `pilot_actions` and its rendering is `pilot_block` (both in
  `src/run_arms.py`). The v7 usage and timing summary is `regularization.*` in `results/analysis.json`, and the
  contrasts are in `decomposition`.

**v6 jobs** (DSI Slurm, `--constraint=a100`; logs and `job.json` in `dsi-slurm-artifacts/<JOB_ID>/`):
- **Smoke.** 2342585 (`smoke_v6.sbatch`) was preempted on `general` and cancelled. It was rerun as 2342627 under
  `--qos=protected`: all checks passed → `results/smoke_v6/`.
- **Main array.** 2342653 (`seeds.sbatch`): seeds 0–6 COMPLETED, while tasks 7–9 were cancelled before starting to
  ease queue congestion. They were resubmitted as 2342664 (seeds 7–8, `general`, COMPLETED) and 2342663 (seed 9,
  `--qos=protected`, COMPLETED). Each task runs the scored arms + `scripted_table_lr` + `frozen_cutout_diag` +
  `claude_tuned_start`.
- **Post.** 2342798 (`post.sbatch`, `--qos=protected`, COMPLETED in 35 min): collect + verify, 100/100 reload on CUDA and CPU.
- **Archives and diagnostics.** v5 results are archived in `results/v5_previous/`. The v6 diagnostics are in
  `results/diagnostics/` (not in the manifest).

**v5 jobs** (DSI Slurm, `--constraint=a100`; logs and `job.json` in `dsi-slurm-artifacts/<JOB_ID>/`):
- smoke 2342516 (`scripts/slurm/smoke_v5.sbatch` → `results/smoke_v5/`): all checks passed (§5.0);
- tuning sweep 2342517 (`tune.sbatch`, 4 families) and merge 2342521 (`tune_merge.sbatch`) → `results/tuning/`;
- main array 2342522 (`seeds.sbatch`, seeds 0–9): all scored arms + `frozen_ema_diag` + `claude_tuned_start`;
  10/10 tasks COMPLETED;
- post 2342523 (`post.sbatch`): collect, then reload of all 100 checkpoints (CUDA 100/100 ok) and the CPU pass
  (CPU 100/100 ok, 2,596 s; COMPLETED);
- CPU reload check 2342546 (`verify_cpu.sbatch`, 4 shards): 100/100 ok on CPU, COMPLETED.

**v5 outputs:**
- `results/cifar10_runs.json` (100 runs, required arms first, `compute_budget_per_run` = 1,350,000);
- `results/ckpt/*.pt`, `results/agent_logs/*.jsonl`, `results/runs/` and `results/analysis.json` (includes
  `versions` v3/v4/v5, `interventions`, `best_static` and `claude_tuned_start`);
- `results/diagnostics/` (`frozen_ema_diag_seed*.json`; `claude_tuned_start` in `runs/`, `agent_logs/` and `ckpt/`);
- `results/smoke_v5/`;
- `results/v3_previous/` (v3 archive, including checkpoints) and `results/v4_previous/` (v4 JSONs from commit f99c4fc).

The shared start is `START_TRANSFERRED` in `src/run_arms.py`. The `set_lr` semantics are in `Trainer.apply` in
`src/harness.py`.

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
