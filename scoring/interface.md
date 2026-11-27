# Artifact Protocol

The experiment_runner must produce the artifacts below. Conform exactly to
paths, signatures, and schemas. Any deviation will cause the post-run
scorer to fail.

The scored study is the **CIFAR-10 stage**. For every arm and seed, the
scorer reloads your final model weights and measures held-out accuracy
itself. Accuracies you report are not used for scoring. The LLM
post-training stage is still part of the research plan. Its summary file
(below) is recorded but not scored.

## Files to produce

| Path | Purpose | Required |
|---|---|---|
| `src/cifar_model.py` | Model constructor and inference function shared by every CIFAR-10 arm | yes |
| `results/cifar10_runs.json` | Manifest listing every CIFAR-10 run (arm, seed, checkpoint, compute, decision log) | yes |
| `results/ckpt/` | Directory of final-model `state_dict` files, one per (arm, seed), named as in the manifest (e.g. `results/ckpt/claude_agent_seed0.pt`) | yes |
| `results/agent_logs/` | Directory of per-run Claude decision logs (JSONL), one per `claude_agent*` run | yes |
| `results/posttrain_runs.json` | Summary of the LLM post-training stage (same arm names; per-seed task scores, starting-model score) | recommended |

## Entry points

### `src/cifar_model.py`

Must define two top-level functions:

```python
def build_model() -> "torch.nn.Module":
    """Return a freshly constructed, untrained CIFAR-10 network (10 outputs)."""

def predict_logits(model: "torch.nn.Module", images: "torch.Tensor") -> "torch.Tensor":
    """Return class logits of shape [N, 10] for a batch of raw CIFAR-10 images."""
```

- `build_model()`: takes no arguments. It must return the architecture used by
  **all** arms, so that `model.load_state_dict(torch.load(ckpt))` succeeds for
  every checkpoint in the manifest. It must not read data files or need a GPU.
- `predict_logits(model, images)`:
  - `images` is a `torch.uint8` tensor of shape `[N, 32, 32, 3]` (NHWC, values
    0–255), the same layout as `datasets/cifar10_airbench/*.pt["images"]`.
    The tensor is on the same device as `model`. N ≤ 1000.
  - Normalization, dtype casts, channel permutation and any test-time
    augmentation happen inside this function. The same function is applied
    to every arm.
  - Returns a float tensor `[N, 10]` (any device).
  - Must run on **CPU and on CUDA**. If the model uses half precision on GPU,
    cast it as needed so CPU inference also works; casting the model to
    float32 is fine.
  - The scorer calls this function under `torch.no_grad()` after `model.eval()`.
    No side effects and no file I/O. Deterministic given its inputs.
- The module must be importable via `importlib.util` without command-line
  arguments, and must not run training at import time.

### `results/cifar10_runs.json`

```json
{
  "compute_unit": "training examples processed (forward+backward), incl. probes and discarded branches",
  "compute_budget_per_run": 400000,
  "agent_command": "claude -p --output-format json --model <model-id>",
  "runs": [
    {"arm": "claude_agent", "seed": 0,
     "checkpoint": "results/ckpt/claude_agent_seed0.pt",
     "compute_used": 398000,
     "decision_log": "results/agent_logs/claude_agent_seed0.jsonl"},
    {"arm": "frozen_agent", "seed": 0,
     "checkpoint": "results/ckpt/frozen_agent_seed0.pt", "compute_used": 400000},
    {"arm": "static_adamw", "seed": 0,
     "checkpoint": "results/ckpt/static_adamw_seed0.pt", "compute_used": 400000}
  ]
}
```

(The numbers above only show the format. Choose your own budget.)

- `compute_budget_per_run` (number > 0): the total compute each run is allowed,
  in `compute_unit`. **Every** run's `compute_used` must include all
  training, look-ahead probes, discarded branches and BN recomputation that
  run used, and must not exceed this budget. Static-optimizer tuning sweeps
  are done on validation data before the final runs and are not charged
  per run, but must use the same per-run budget.
- `checkpoint`: a workspace-relative path under `results/ckpt/` to a plain
  `state_dict` (`torch.save(model.state_dict(), path)`), loadable with
  `torch.load(path, weights_only=True)`. It is the run's **final** model:
  the one chosen by the arm's own procedure using training/validation data
  only. Checkpoints must be written by the current experiment run. Files
  left over from earlier runs are rejected.
- `seed`: integer. Paired arms use the same seed for the same data order and
  initialization.
- **Required arms.** Each one must be run on the **same set of at least 5 seeds**
  (10 or more recommended):
  - `claude_agent`: Claude (via `claude -p`) steers training at the decision
    points, with its full action space and checkpoint access.
  - `frozen_agent`: the same segmented harness, decision points and
    starting configuration as `claude_agent`. Every decision is replaced by the
    default action (continue the planned recipe unchanged).
  - `static_adamw`, `static_sgd_momentum`, `static_lion`, `static_muon`:
    each optimizer tuned separately on validation data at the same budget,
    then trained with its fixed recipe.
- **Recommended arms** (same schema): `rule_based`, `random_controller`,
  `best_val_checkpoint`, `claude_agent_no_ckpt`.
- Train only on the CIFAR-10 training split. Make every agent and checkpoint
  decision on a validation split carved from it. Never use the CIFAR-10
  test split during training, tuning or selection.

### `results/agent_logs/<run>.jsonl` (one per `claude_agent*` run)

Write one JSON object per line, one line per decision point, in order:

```json
{"decision_index": 0, "step": 1200, "prompt": "<full text sent to claude -p>",
 "response": "<full raw text returned by claude>",
 "action": {"type": "continue|switch_optimizer|set_lr|set_wd|set_schedule|rollback|branch|average|stop", "...": "parameters"},
 "is_default": true, "probe_compute": 0, "latency_s": 12.3, "tokens": 4100}
```

- `prompt` and `response` must be the non-empty strings actually exchanged
  with Claude.
- `is_default` is `true` exactly when the applied action is the one the
  `frozen_agent` arm would take at that point.

### `results/posttrain_runs.json` (recommended)

```json
{"task": "<name>", "metric": "<name>", "starting_model_score": 0.0,
 "runs": [{"arm": "claude_agent", "seed": 0, "test_score": 0.0, "compute_used": 0}]}
```

## Invocation

The scorer reads `results/cifar10_runs.json`, imports `src/cifar_model.py`
with `importlib.util`, and for each listed run calls `build_model()`, loads
the checkpoint's `state_dict` into it, moves the model to the scoring
device, calls `model.eval()`, then calls `predict_logits(model, images)` on
batches of CIFAR-10 images under `torch.no_grad()`. It then
reads each `claude_agent` decision log.

## What is measured (context only — do not tune)

- **agent_test_accuracy** (direction: max): mean held-out accuracy of the
  `claude_agent` final models over the paired seeds.
- **gain_vs_best_static_ci_low_pp** (direction: max): lower end of the 95%
  confidence interval of the per-seed paired gain (percentage points) of
  `claude_agent` over the strongest static-optimizer arm.
- **gain_vs_frozen_agent_pp** (direction: max): mean per-seed paired gain
  (percentage points) of `claude_agent` over `frozen_agent`.
- **agent_nondefault_action_fraction** (direction: max): fraction of logged
  Claude decision points whose applied action was not the default.

Runs that go over the stated compute budget, or whose checkpoints are
missing or stale, count as failed runs.

Test inputs, the baseline, and numeric targets are private. Do not read
`scoring/eval.py`, `scoring/targets.json`, or anything under `data/.test/`.
