# Rule Maker Rationale

The idea has no `evaluation.metrics` and no `local_resources.functions`, so
I chose every property and target. They map to the idea's own "metrics"
list, and each one's source is given below.

## Scope: what is scored

- **Scored:** the CIFAR-10 stage. The scorer reloads each final checkpoint
  into the runner's `build_model()` and measures test accuracy itself on a
  private copy of the CIFAR-10 test set (`data/.test/cifar10_test.pt`).
  No accuracy the runner reports is trusted.
- **Recorded but not scored:** the LLM post-training stage. If
  `results/posttrain_runs.json` exists, it is copied into
  `eval_meta.posttrain_reported_unverified`. Checking it independently would
  mean generating answers with a 0.5B LLM over a test set inside the scorer,
  which is too heavy and too fragile for a post-run check. Refine this if
  stage 2 becomes the focus.

## Properties chosen

- **agent_test_accuracy** (max): mean scorer-measured test accuracy of the
  `claude_agent` arm over the paired seeds. It is a sanity floor that keeps
  the study in a *strong-recipe* regime, so the agent cannot "win" by beating
  weak, mis-tuned baselines on a crippled setup.
- **gain_vs_best_static_ci_low_pp** (max): the lower 95% Student-t
  confidence bound of the per-seed paired difference
  (agent − strongest static optimizer), in percentage points. This is the
  central hypothesis ("better final models than strong, well-tuned static
  optimizers at the same compute"). The idea asks for paired seeds and CIs,
  and warns that ~0.1 pp is noise, so a raw mean gain is not enough.
- **gain_vs_frozen_agent_pp** (max): mean per-seed paired gain of the agent
  over the frozen-agent ablation (same harness, default action at every
  decision). It isolates what Claude's decisions add, separate from the
  harness, segmenting or checkpoint selection. This is the idea's
  "gain attributable to agent decisions".
- **agent_nondefault_action_fraction** (max): the fraction of logged Claude
  decision points whose applied action was not the default. It guards
  directly against the earlier failure mode, an inert controller that
  always continued.

## Properties considered and rejected

- **Raw mean gain over best static**: a noisy mean can clear any small
  threshold by luck. It was replaced by the CI lower bound; the mean is
  still reported in `eval_meta.gain_vs_best_static_mean_pp`.
- **Steps-to-94%**: the runner would have to log curves the scorer cannot
  verify. Secondary.
- **Agent token / wall-clock cost**: descriptive only, and there is no
  defensible threshold. Totals are reported in `eval_meta`.
- **Post-training task score**: see Scope.
- **Gains over rule-based/random controllers**: these arms are recommended,
  not required, and are not scored, to keep the property set small. Their
  test accuracies are measured and reported in
  `eval_meta.arm_mean_test_acc` when present.

## Targets

- **agent_test_accuracy ≥ 0.94** (literature). airbench94 reaches 94.01%
  mean test accuracy with TTA (2404.00498; `code/cifar10-airbench`), and the
  resource finder reproduced 94.04 ± 0.06. The agent should at least match
  the reference recipe it builds on.
- **gain_vs_best_static_ci_low_pp ≥ 0.0** (heuristic, from the idea's
  wording). The 95% paired CI of the gain must sit at or above zero. With
  airbench per-run std ≈ 0.13 pp and 5 seeds, this needs a mean gain of
  roughly 0.15–0.25 pp. More seeds make the bar easier to clear if the
  effect is real.
- **gain_vs_frozen_agent_pp ≥ 0.15** (heuristic): about one per-run std
  (~0.13 pp, literature review §airbench), rounded up. That is above the
  ~0.1 pp the idea calls noise.
- **agent_nondefault_action_fraction ≥ 0.2** (heuristic): at least one
  decision in five must be a real intervention. This is low enough that a
  sensible agent may still "continue" most of the time, and it rules out an
  inert controller.

## Baseline

- The baselines are the runner's own arms, re-measured by the scorer:
  tuned `static_adamw`, `static_sgd_momentum`, `static_lion`,
  `static_muon`, and the `frozen_agent` ablation. No `baselines/` file is
  written, because the comparison must happen at the same budget, seeds and
  data pipeline as the agent, and only the runner can produce that.
- Fairness: the "best static" arm is picked by **mean test accuracy among the
  four static arms** (an oracle choice). That is conservative against the
  agent. The runner cannot pick a weak static arm to compare against.

## Metric robustness and anti-gaming guards

- **Random or untrained weights** score about 10% accuracy, which fails
  every accuracy-based property. The preflight confirmed this.
- **Stale checkpoints**: any checkpoint older than `scoring/interface.md`
  (i.e. not produced by this experiment run) counts as a failed run
  (accuracy 0).
- **Compute matching**: every run declares `compute_used` against a single
  `compute_budget_per_run`. A run above the budget (with 2% slack) counts as
  accuracy 0. Agent probes and branches must be included. This relies on
  the runner's honest accounting, which the scorer cannot re-derive.
- **Too few seeds**: the four arms must share at least 5 seeds. Otherwise
  both gain properties are set to −100 pp.
- **Inert or fake agent**: decision-log entries count only if they carry a
  non-empty prompt and response, an action dict with a `type`, and a boolean
  `is_default`. Any paired agent seed without a valid log sets the fraction
  to 0. The manifest's `agent_command` must mention `claude`; if not, a
  warning goes in `eval_meta.errors`.
- **Checkpoint paths** must stay inside `results/ckpt/` and the workspace.
- **Any exception from the runner's artifact** is caught. It is recorded in
  `eval_meta.errors`, all properties get failing sentinel values, and the
  scorer still exits 0.

## Private data

- `data/.test/cifar10_test.pt` is a byte copy of
  `datasets/cifar10_airbench/test.pt`, the standard 10k CIFAR-10 test split
  (NHWC uint8 images plus labels). Its contents were not read when it was
  made. It is git-ignored (`*.pt`).
- **Limitation:** CIFAR-10's test set is public and also present under
  `datasets/`. The protocol forbids using it for training, tuning or
  selection, but the scorer cannot enforce this. Inspect the runner's code
  if a result looks suspicious.

## Known limitations

- Compute accounting is self-reported.
- The `is_default` flags and the "this is really Claude" check are
  self-reported, though full prompts and responses must be logged and can
  be audited.
- The oracle best-static choice uses the test set, so it slightly favours the
  baselines. That is deliberate.
- 5 seeds is the minimum. The literature review recommends 10–20 to resolve
  effects of 0.1–0.2 pp.
- The LLM post-training stage is not independently verified.
- Scoring time is about 1–5 s per checkpoint on CPU, depending on the TTA
  in `predict_logits`. The scorer uses a GPU if one is visible.

## Preflight (2026-11-27)

- With no runner artifact, `.venv/bin/python scoring/eval.py` exited 0 and
  wrote `results.json` with every property failing and the error
  "missing results/cifar10_runs.json".
- I then wrote a temporary contract-conforming artifact: a linear
  `src/cifar_model.py`, 7 arms × 5 seeds of random-init checkpoints,
  claude_agent decision logs, and one over-budget optional run. On that
  artifact the scorer:
  - exited 0 in about 6 s on CPU;
  - wrote valid JSON with all four properties;
  - found 5 paired seeds and picked a best static arm;
  - reported agent accuracy ≈ 0.099 (failing, as expected) and a
    non-default fraction of 0.5;
  - marked the over-budget run;
  - recorded no evaluator errors.
- I removed the temporary `src/`, `results/ckpt/`, `results/agent_logs/`,
  `results/cifar10_runs.json` and `scoring/results.json` afterwards. The
  pre-existing, empty `results/` directory was preserved.
