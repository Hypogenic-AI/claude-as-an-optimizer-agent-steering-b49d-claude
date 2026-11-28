"""Run CIFAR-10 arms for one seed (or the static-optimizer tuning sweep).

Usage:
  python src/run_arms.py tune                 # LR sweep per optimizer on the validation split (seed 1000)
  python src/run_arms.py seed <SEED>          # all arms for one paired seed
  python src/run_arms.py reg_pilot [IDX,...]  # v7: regularisation pilot on tuning seed 1000 (validation only)
  python src/run_arms.py reg_pilot_v2 [IDX,...]  # v8: 3-seed pilot with combinations (tuning seeds 1000-1002, validation only)
  python src/run_arms.py reg_pilot_v2_merge      # v8: merge the per-(config, seed) parts into results/tuning/reg_pilot_v2.json
"""
import json, os, random, re, subprocess, sys, tempfile, time
import torch

sys.path.insert(0, os.path.dirname(__file__))
import harness as H

CLAUDE = os.environ.get("CLAUDE_BIN", "/home/chenhao/.local/bin/claude")
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5-5")
AGENT_CMD = f"claude -p --output-format json --model {CLAUDE_MODEL}"
GRID = {"adamw": [1e-3, 2e-3, 4e-3, 8e-3], "sgd_momentum": [0.05, 0.1, 0.2, 0.4],
        "lion": [1e-4, 2e-4, 4e-4, 8e-4], "muon": [0.05, 0.1, 0.2, 0.4]}   # v2: extended upward (v1 optimum 0.2 was at grid edge)
MAX_PROBES = 3           # probes per decision point
OUT = os.environ.get("RESULTS_DIR", "results")   # scored outputs; override only for smoke tests
LOG = lambda *a: print(*a, flush=True)
TUNED = os.environ.get("TUNED_PATH", "results/tuning/tuned.json")   # override only for the smoke test
REG_PILOT_V7 = "results/tuning/reg_pilot.json"                                  # v7 single-seed pilot (kept untouched)
REG_PILOT_V2 = "results/tuning/reg_pilot_v2.json"                               # v8: 3-seed pilot with combinations
REG_PILOT = os.environ.get("REG_PILOT_PATH", REG_PILOT_V2)   # v8: the pilot table shown to Claude (v7: REG_PILOT_V7)


def run_static(data, seed, fam, lr, wd=None):
    tr = H.Trainer(data, seed, fam, lr, H.DEFAULT_WD[fam] if wd is None else wd)
    tr.train_until(H.BUDGET)
    return tr


# ---------------------------------------------------------------- segmented controller loop
def run_controlled(data, seed, start, policy, allow_ckpt=True, log_path=None):
    """start: dict(family, lr, wd). policy(tr, k, final) -> (action, logrec). Decisions at DECISION_FRACS + final."""
    tr = H.Trainer(data, seed, start["family"], start["lr"], start["wd"])
    logs = []
    marks = [int(f * H.BUDGET) // H.BS * H.BS for f in H.DECISION_FRACS]   # align to batch boundaries
    k = 0
    while not tr.stopped and tr.compute < H.BUDGET and tr.compute < tr.sched["t_end"] * H.BUDGET:
        nxt = next((m for m in marks if m > tr.compute), H.BUDGET)
        # v9: decision index = index of the mark reached (a race can jump past marks); == a plain counter without races
        k = max(k, marks.index(nxt)) if nxt in marks else k
        tr.train_until(nxt)
        if tr.compute + H.BS > min(H.BUDGET, tr.sched["t_end"] * H.BUDGET):
            break
        tr.save_ckpt()
        c0 = tr.compute
        action, rec = policy(tr, k, False, allow_ckpt)
        applied = tr.apply(action, allow_ckpt=allow_ckpt)
        if hasattr(policy, "observe"):          # v4: decision memory (Claude arms) records the applied action
            policy.observe(k, applied)
        if rec is not None:
            # v9: discarded race compute (charged when the race is resolved by apply) counts as probe compute
            rc = tr.last_race["discarded"] if tr.last_race else 0
            rec.update(decision_index=k, step=c0 // H.BS, action=applied,
                       is_default=(applied.get("type") == "continue" and len(applied) == 1),
                       probe_compute=rec.get("probe_compute", 0) + rc)
            if tr.last_race:
                rec["race"] = tr.last_race
            logs.append(rec)
        k += 1
    # v9: k = (index of the last mid-run decision) + 1 here, i.e. the v1-v8 counter value when no race jumped past a mark
    # final decision (model selection) at end of training
    tr.save_ckpt()
    c0 = tr.compute
    action, rec = policy(tr, k, True, allow_ckpt)
    if not allow_ckpt and action.get("final") not in ("averaging", "running_average"):
        action = {"final": "current"}       # no checkpoint access: only current or the in-run running average
    fin = tr.finalize(action)
    if rec is not None:
        ftype = {"average": "average", "averaging": "average", "current": "continue"}.get(fin["final"], "rollback")
        rec.update(decision_index=k, step=c0 // H.BS, action=dict(type=ftype, **fin),
                   is_default=fin["final"] == "current", probe_compute=rec.get("probe_compute", 0))
        logs.append(rec)
    if log_path:
        with open(log_path, "w") as f:
            for r in logs:
                f.write(json.dumps({**{k_: r[k_] for k_ in ("decision_index", "step", "prompt", "response", "action",
                                                            "is_default", "probe_compute", "latency_s", "tokens")},
                                    "probes": r.get("probes", []), **({"race": r["race"]} if r.get("race") else {})}) + "\n")
    return tr, logs


def frozen_policy(tr, k, final, allow_ckpt):
    return ({"type": "continue"} if not final else {"final": "current"}), None


def best_val_policy(tr, k, final, allow_ckpt):
    if not final:
        return {"type": "continue"}, None
    best = max(tr.ckpts, key=lambda c: c["val_acc"])
    return {"final": best["id"]}, None


def make_fixed_avg_policy(mode, at_frac, decay=0.99, every=None, bn="averaged"):
    """Diagnostic (not scored): frozen recipe + fixed rule 'start averaging at at_frac (reserving 5000 for BN
    recompute), final = averaging'. Separates 'the tool helps' from 'Claude's decision helps'."""
    def pol(tr, k, final, allow_ckpt):
        if final:
            return {"final": "averaging", "bn": bn}, None
        if abs(H.DECISION_FRACS[k] - at_frac) < 1e-9:
            a = {"type": "set_averaging", "mode": mode, "decay": decay}
            if bn == "recompute":
                a["end_frac"] = (H.BUDGET - H.BN_RECOMPUTE) / H.BUDGET
            if every:
                a["every"] = every
            return a, None
        return {"type": "continue"}, None
    return pol


def make_scripted_policy(at_actions):
    """v6 diagnostics (not scored): transferred start + a FIXED action at given decision indices, final = current.
    at_actions: {decision_index: action}."""
    def pol(tr, k, final, allow_ckpt):
        if final:
            return {"final": "current"}, None
        return dict(at_actions.get(k, {"type": "continue"})), None
    return pol


SHORT_DISCARD = 90_000     # v9 (pre-registered): fixed exploration cost charged by scripted_pilot_best_short
SHORT_AT = 1               # ... at the 15% decision (the earliest decision at which a race is available)


def make_short_policy(at_actions, discard=SHORT_DISCARD, at=SHORT_AT):
    """v9 diagnostic (not scored): make_scripted_policy(at_actions) + `discard` examples charged at decision `at` through
    the SAME mechanism as discarded race compute (Trainer._charge_discard: main line shortened, remaining schedule
    compressed to end at the budget). Isolates the cost of exploration from its information."""
    base = make_scripted_policy(at_actions)
    def pol(tr, k, final, allow_ckpt):
        if not final and k == at:
            tr._charge_discard(discard)
        return base(tr, k, final, allow_ckpt)
    return pol


# v6 diagnostics: decision 0 is the 5% point (DECISION_FRACS[0] == 0.05)
SCRIPTED_TABLE_LR = {0: {"type": "set_lr", "base_lr": 8e-3}}                    # Claude's v5 main-line action only
FROZEN_CUTOUT_DIAG = {0: {"type": "set_regularization", "cutout": 8, "base_lr": 8e-3}}   # same LR repair + cutout 8, both from 5%

# v7 (pre-registered in planning.md): regularisation pilot grid on tuning seed 1000 (validation only). Every config follows
# the trajectory Claude controls: transferred start -> base_lr 8e-3 at the 5% decision (index 0) -> regularisation setting.
PILOT_LR = 8e-3
_FRAC_IDX = {f: i for i, f in enumerate(H.DECISION_FRACS)}
PILOT_GRID = ([dict(cutout=c, label_smoothing=0.2, from_frac=0.05) for c in H.CUTOUT_SIZES] +
              [dict(cutout=8, label_smoothing=0.2, from_frac=0.3), dict(cutout=8, label_smoothing=0.2, from_frac=0.6)] +
              [dict(cutout=8, label_smoothing=ls, from_frac=0.05) for ls in (0.1, 0.0)])


# v8 (pre-registered in planning.md): pilot v2 on tuning seeds 1000-1002 (validation only, not evaluation seeds). Same
# trajectory, but the regularisation (and optionally wd) is applied in ONE compound action together with base_lr 8e-3 at 5%.
# cutout 20 is not in the harness's allowed set (H.CUTOUT_SIZES), so the allowed set is left unchanged.
PILOT_SEEDS = (1000, 1001, 1002)
PILOT_WD0 = H.DEFAULT_WD["adamw"]
PILOT_GRID_V2 = ([dict(cutout=c, label_smoothing=ls, wd=PILOT_WD0, from_frac=0.05) for c in (0, 8, 12, 16) for ls in (0.0, 0.2)] +
                 [dict(cutout=16, label_smoothing=0.0, wd=wd, from_frac=0.05) for wd in (0.1, 0.2)] +
                 [dict(cutout=8, label_smoothing=0.2, wd=PILOT_WD0, from_frac=0.15)])   # v7 Claude timing (reference)


def pilot_actions(cfg):
    reg = {"type": "set_regularization", "cutout": cfg["cutout"], "label_smoothing": cfg["label_smoothing"]}
    if cfg.get("wd") is not None and cfg["wd"] != PILOT_WD0:
        reg["wd"] = cfg["wd"]                               # v8: wd in the same compound action (honoured by Trainer.apply)
    k = _FRAC_IDX[cfg["from_frac"]]
    if k == 0:
        return {0: dict(reg, base_lr=PILOT_LR)}            # single combined action at 5% (as frozen_cutout_diag)
    return {0: {"type": "set_lr", "base_lr": PILOT_LR}, k: reg}


def make_rule_policy():
    state = {}
    def pol(tr, k, final, allow_ckpt):
        h = tr.ckpts
        if final:
            best = max(h, key=lambda c: c["val_acc"])
            return {"final": best["id"] if best["val_acc"] > h[-1]["val_acc"] else "current"}, None
        cur, best = h[-1], max(h, key=lambda c: c["val_acc"])
        if best["val_acc"] - cur["val_acc"] > 0.01:          # validation dropped >1pp: roll back
            return {"type": "rollback", "checkpoint": best["id"]}, None
        if len(h) >= 2 and cur["val_loss"] > h[-2]["val_loss"] - 0.01:   # plateau in val loss: halve LR
            return {"type": "set_lr", "lr_scale": 0.5}, None
        return {"type": "continue"}, None
    return pol


def make_random_policy(seed, tuned):
    rng = random.Random(seed + 4242)
    def pol(tr, k, final, allow_ckpt):
        if final:
            opts = ["current", rng.choice(tr.ckpts)["id"]] + (["averaging"] if tr.avg is not None else [])
            return {"final": rng.choice(opts), "bn": rng.choice(["averaged", "recompute"])}, None
        c = rng.choice(["continue", "set_lr", "switch_optimizer", "rollback", "set_wd", "average", "set_averaging",
                        "set_regularization", "race"])   # v6: same action space as the agent (v9: + branch race)
        if c == "race":
            # v9: H = 1 race of 'continue' vs one random set_regularization / set_wd / set_lr draw, adopt a random branch
            if not tr.race_status(k)["available"]:
                return {"type": "continue"}, None
            c2 = rng.choice(["set_regularization", "set_wd", "set_lr"])
            if c2 == "set_regularization":
                a = {"type": "set_regularization", "cutout": rng.choice(H.CUTOUT_SIZES), "label_smoothing": rng.choice([0.0, 0.1, 0.2, 0.3])}
            elif c2 == "set_wd":
                a = {"type": "set_wd", "wd": tr.wd * rng.choice([0.5, 2.0])}
            else:
                a = {"type": "set_lr", "lr_scale": rng.choice([0.5, 0.7, 1.5, 2.0])}
            res = tr.race(1, ["continue", a], k)
            if "error" in res:
                return {"type": "continue"}, None
            return {"type": "adopt_race", "index": rng.choice([0, 1])}, None
        if c == "set_regularization":
            a = {"type": "set_regularization"}
            if rng.random() < 0.7:
                a["cutout"] = rng.choice(H.CUTOUT_SIZES)
            if rng.random() < 0.7:
                a["label_smoothing"] = rng.choice([0.0, 0.1, 0.2, 0.3])
            if rng.random() < 0.5:     # v8: compound action, wd only within the existing set_wd range (x0.5 / x2)
                a["wd"] = tr.wd * rng.choice([0.5, 2.0])
            return a, None
        if c == "set_averaging":   # v3: same action space as the agent
            a = {"type": "set_averaging", "mode": rng.choice(["ema", "swa"]), "decay": rng.choice([0.9, 0.99, 0.999]),
                 "every": rng.choice([1, 5])}
            if rng.random() < 0.5:
                a["end_frac"] = (H.BUDGET - H.BN_RECOMPUTE) / H.BUDGET
            return a, None
        if c == "set_lr":
            return {"type": "set_lr", "lr_scale": rng.choice([0.5, 0.7, 1.5, 2.0])}, None
        if c == "switch_optimizer":
            f = rng.choice(H.FAMILIES)
            return {"type": "switch_optimizer", "optimizer": f, "lr": tuned[f]["lr"] * (1 - tr.compute / H.BUDGET)}, None
        if c == "rollback":
            return {"type": "rollback", "checkpoint": rng.choice(tr.ckpts)["id"]}, None
        if c == "set_wd":
            return {"type": "set_wd", "wd": tr.wd * rng.choice([0.5, 2.0])}, None
        if c == "average":
            return {"type": "average", "checkpoints": [tr.ckpts[-1]["id"]] + ([tr.ckpts[-2]["id"]] if len(tr.ckpts) > 1 else []), "include_current": True}, None
        return {"type": "continue"}, None
    return pol


# ---------------------------------------------------------------- Claude agent
SYSTEM = """You are an expert deep-learning practitioner acting as the optimizer controller inside a live CIFAR-10 training run.
Your goal: maximise the FINAL model's held-out test accuracy (you only see a 5k validation split carved from the training set).
Training is paused at a decision point. Decide what to do for the next segment.

Compute accounting: every training example processed with forward+backward counts (main line, probes, discarded branches,
and BN-statistics recomputation = 5000 examples). Total budget per run is fixed; when it runs out training ends.
The baseline you must beat is the CURRENT planned recipe left unchanged (__PROVENANCE__) and the
tuned static optimizers. A 'continue' at every decision reproduces that baseline exactly, so by construction it cannot beat it:
any gain has to come from an intervention that the evidence supports. Act like an experienced practitioner. Form a concrete
hypothesis about what could improve the FINAL model, for example:
  - a hybrid optimizer (switch family for the rest of the run);
  - a different peak or tail learning rate or schedule shape;
  - weight decay;
  - a weight average: of saved checkpoints, or an in-run running average (EMA / tail-uniform) of the main-line weights;
  - a rollback.
Then use your probe budget to test it against the unchanged line from the same point. Run both arms of the comparison with the
same number of steps. Caveat: short look-aheads favour lower learning rates (short-horizon bias), so judge LR probes accordingly.
If the evidence does not favour a change, 'continue' is the right call. Probes cost compute, so spend them where the
information is worth it.

LR schedule semantics: lr(t) = lr0 * shape((t - t0)/(t_end - t0)) for compute t, shape in {linear (decays to 0 at t_end), cosine, constant}.
set_lr has three forms, none of which makes the LR constant:
  "base_lr": X  -> rescales the whole remaining planned schedule so that from now on the LR is exactly what the planned
                   schedule (0.5-epoch warmup, linear decay to 0 at t_end) would give with peak LR X (i.e. lr0 *= X/base).
  "lr_scale": s -> same rescaling with factor s (base_lr *= s).
  "lr": X       -> sets the CURRENT lr to X, i.e. lr0 = X and t0 = now (still decaying to 0 at t_end along the shape). end_frac sets t_end as a fraction of the total
budget; training stops when t_end is reached (unused budget is simply unused).
Optimizer switch creates a fresh optimizer state (momentum reset) with a 10-step warmup ramp to the given lr.
Rollback restores weights and optimizer state of a checkpoint, but spent compute is NOT refunded (the schedule clock keeps running).

Available actions (one 'type' per decision; you may include extra fields, see compound actions below):
  {"type":"continue"}
  {"type":"set_lr","base_lr":<float>}  or {"type":"set_lr","lr_scale":<float>}  or {"type":"set_lr","lr":<float>}
  {"type":"set_wd","wd":<float>}
  {"type":"set_schedule","shape":"linear|cosine|constant","end_frac":<float 0-1>,"lr":<optional float>}
  {"type":"switch_optimizer","optimizer":"adamw|sgd_momentum|lion|muon","lr":<float>,"wd":<optional float>}
  {"type":"rollback","checkpoint":"ckN","lr":<optional float>}
  {"type":"branch","checkpoint":"ckN","optimizer":"...","lr":<float>}   (rollback + new optimizer config)
  {"type":"average","checkpoints":["ckN",...],"include_current":true}   (weight average + BN recompute, costs 5000)
  {"type":"set_averaging","mode":"ema|swa|off","decay":<float 0.9-0.999, ema only>,"every":<int, optional>,"end_frac":<optional float>}
  {"type":"set_regularization","cutout":<0|4|8|12|16>,"label_smoothing":<float 0.0-0.3>,"base_lr":<optional float>,"wd":<optional float>}
                                                                           (every key optional)
  {"type":"stop"}                                                          (end training now; current model is final)
Compound actions: one decision can set several fields at once. In particular a set_regularization object may also carry an
LR change ("base_lr", "lr_scale" or "lr", same semantics as set_lr) and a weight-decay change ("wd", same as set_wd), e.g.
  {"type":"set_regularization","cutout":16,"label_smoothing":0.0,"base_lr":0.008,"wd":0.1}
All fields of the object are applied together at this decision and take effect from the next main-line step; it counts as
one decision.

In-run running average (set_averaging): keeps a SHADOW average of the main-line weights; the main-line weights, optimizer,
data order and schedule are NOT changed by it (unless you also pass end_frac, which acts exactly like set_schedule end_frac).
  - mode "ema": avg = decay*avg + (1-decay)*w after every `every` steps (default every=1, decay default 0.99); the averaging
    horizon is about every/(1-decay) steps. For scale: the whole run is __STEPS__ steps of batch 500.
  - mode "swa": uniform running mean of the weights taken every `every` steps (default 5) from now until the end.
  - "off" discards the average. Starting (again) initialises the average from the current weights.
  - rollback / branch / average restart the running average from the new weights (same settings).
  - Maintaining the average costs 0 training compute. The BatchNorm running statistics are averaged together with the weights.
  - Two ways to return it as the final model:
      {"final":"averaging","bn":"averaged"}  -> averaged weights + averaged BN running statistics. Costs 0 compute. While
         averaging is on, every report shows the validation accuracy/loss of exactly this model (free).
      {"final":"averaging","bn":"recompute"} -> averaged weights with BN statistics recomputed on 5000 training examples
         (charged 5000, like checkpoint averaging). Needs >= 5000 budget left at the end; the planned recipe uses the full
         budget, so this requires end_frac <= (__B__-__BN__)/__B__ = __EF__ (__BNSTEPS__ fewer main-line steps), set at some decision
         point; every probe charged later also shortens the main line by its cost.
  - An end_frac reserve is only useful if you will finalise with bn: recompute; the free averaged-BN final needs no reserve.
  - Probe averaging_eval (cost 5000) reports the BN-recomputed variant's validation accuracy next to the averaged-BN variant
    and the current model. At the FINAL decision it is cached: finalising with bn="recompute" afterwards is not charged again.
Regularisation (set_regularization): sets the training-time regularisation of the main line from the next step on; costs 0
compute; the setting persists (rollback / branch do not undo it) until changed again.
  - "cutout": side length in pixels of one square patch per training image (centre uniform over the 32x32 image, clipped at
    the border) that is set to the dataset-mean pixel, applied after the flip/translate augmentation. 0 = off (the current
    recipe uses 0).
  - "label_smoothing": label-smoothing coefficient of the training cross-entropy (the current recipe uses 0.2).
  Validation evaluation is unaffected by these settings. Their effect builds up over many epochs, so a <=40-step look-ahead
  cannot measure it. Every report includes a free generalisation-gap readout: accuracy and plain cross-entropy of the
  current model on a fixed 5000-image subset of the training split (no augmentation, same 4-view predictor as validation)
  next to the validation numbers, per epoch.
All validation numbers you see are computed with the same predictor used for final scoring (4-view test-time augmentation:
identity, horizontal flip, and a 1-pixel-shifted copy of each).

Branch race (a probe; available at the 15%, 30%, 45%, 60% and 75% decisions):
  {"probe":"race","epochs":H,"candidates":[A,B]}   H in {1, 2, 3} epochs (90, 180 or 270 steps per branch); 1 or 2
  candidates, each either "continue" or an action object of type set_regularization, set_wd or set_lr (compound fields
  allowed, same semantics as the actions above).
  - The harness copies the full training state once per candidate: weights, optimizer state, LR schedule, regularisation
    setting, running-average shadow, and the data-order / augmentation / cutout random-number state. Each branch applies
    its candidate and trains H epochs on the planned schedule. All branches see byte-identical batches, so the comparison
    is paired.
  - Reported per branch: validation accuracy / loss (same 4-view predictor), train-subset accuracy / loss and the gap, and
    the validation trace every half epoch.
  - A race measures an H-epoch effect, longer than a look-ahead but shorter than the full run.
  - After the race you answer either {"type":"adopt_race","index":i} (optionally with further compound fields such as
    "cutout", "label_smoothing", "base_lr" / "lr_scale" / "lr", "wd", applied on top of branch i from its next step), or any
    other decision. adopt_race makes branch i the main line: its H epochs count as main-line progress and are not lost; only
    the other branch's compute is discarded. Any other answer discards every branch, and the main line continues from the
    state before the race with that decision applied.
  - Cost: every branch step is charged. Discarded compute = H x __EPOCH__ examples per discarded branch. Discarded race
    compute is capped at __RCAP__ examples per run (10% of the budget); at most __RMAX__ races per run and one per decision. A
    race is refused if its worst case exceeds the remaining race budget: the worst case is (number of candidates - 1) x H x
    __EPOCH__ if one candidate is "continue", otherwise (number of candidates) x H x __EPOCH__. If discarding every branch
    would exceed the remaining race budget, the "continue" branch is kept as the main line instead.
  - Discarded compute shortens the main line by the same amount: the remaining planned LR schedule is compressed so that
    the LR still decays to 0 exactly when the budget runs out. Every report shows the remaining race budget.
"""
# v4: budget-derived numbers (no hard-coded budget in the prompt)
SYSTEM_T = (SYSTEM.replace("__STEPS__", str(H.BUDGET // H.BS)).replace("__BN__", str(H.BN_RECOMPUTE))
          .replace("__BNSTEPS__", str(H.BN_RECOMPUTE // H.BS)).replace("__EF__", f"{(H.BUDGET - H.BN_RECOMPUTE) / H.BUDGET:.5f}")
          .replace("__B__", str(H.BUDGET)).replace("__EPOCH__", f"{H.EPOCH:,}").replace("__RCAP__", f"{H.RACE_DISCARD_CAP:,}")
          .replace("__RMAX__", str(H.RACE_MAX_PER_RUN)))
EPOCHS = H.BUDGET // H.EPOCH

# v5 (pre-registered in planning.md): the shared start of every controller arm (claude_agent, claude_agent_no_ckpt,
# frozen_agent, rule_based, random_controller, best_val_checkpoint, frozen_ema_diag) is the recipe tuned at the
# 15-epoch budget in v1-v3 (results/v3_previous/tuning/tuned.json: best family adamw, lr 4e-3), reused UNCHANGED at the
# 30-epoch budget ("recipe transferred from a shorter budget"). It is fixed in advance; it is not tuned on any eval seed.
START_TRANSFERRED = dict(family="adamw", lr=4e-3, wd=H.DEFAULT_WD["adamw"])
PROV_TRANSFERRED = (f"the current recipe is the best LR from a 15-epoch sweep, reused at this {EPOCHS}-epoch budget; "
                    f"the static table below was tuned at this {EPOCHS}-epoch budget")
PROV_TUNED = (f"the current recipe is the best tuned static recipe from the table below, which was tuned at this "
              f"{EPOCHS}-epoch budget")


def system_prompt(prov):
    return SYSTEM_T.replace("__PROVENANCE__", prov)


SYSTEM = system_prompt(PROV_TRANSFERRED)

PROBE_HELP = """Before deciding you MAY request up to {n} cheap probes (each is charged to the budget, results are discarded):
  {{"type":"lookahead","steps":<=40,"optimizer":"<family, optional>","lr":<float, optional>,"wd":<optional>,"from_ckpt":"<ckN optional>",
    "cutout":<optional>,"label_smoothing":<optional>}}
     -> trains a throwaway copy (regularisation defaults to the main line's current setting) for `steps` batches of 500 (cost steps*500) and reports val accuracy/loss before and after.
  {{"type":"average_eval","checkpoints":["ckN",...],"include_current":true}}  -> val accuracy of the weight average (cost 5000)
  {{"type":"averaging_eval"}}  -> val accuracy/loss of the in-run running average with BN recomputed, next to the current
     model's (cost 5000; only if set_averaging is on)
  {{"probe":"race","epochs":<1|2|3>,"candidates":["continue" or action, action]}}  -> paired multi-epoch branch race (see
     "Branch race" above; counts as one probe; only at the 15%-75% decisions; you then answer adopt_race or another decision)
To request probes, reply with JSON {{"probes":[...]}} . Otherwise reply with your decision."""

FINAL_HELP = """This is the FINAL decision: training compute is exhausted (or you stopped). Choose which model to return as final:
  {"final":"current"}  |  {"final":"ckN"}  |  {"final":"average","checkpoints":["ckN",...],"include_current":true} (needs 5000 budget remaining)
  |  {"final":"averaging","bn":"averaged"}   (in-run running average with averaged BN stats; free)
  |  {"final":"averaging","bn":"recompute"}  (in-run running average, BN recomputed; needs 5000 budget remaining unless already evaluated by averaging_eval)"""

FINAL_HELP_NO_CKPT = """This is the FINAL decision: training compute is exhausted (or you stopped). Choose which model to return as final:
  {"final":"current"}  |  {"final":"averaging","bn":"averaged"}  (in-run running average with averaged BN stats; free)
  |  {"final":"averaging","bn":"recompute"}  (in-run running average, BN recomputed; needs 5000 budget remaining unless already evaluated by averaging_eval)"""

FINAL_PROBE_HELP = """Before deciding you MAY request ONE probe: {"probes":[{"type":"averaging_eval"}]} (cost 5000, needs 5000 remaining;
if you then choose {"final":"averaging","bn":"recompute"} the BN recompute is reused and not charged again). Otherwise reply with your decision."""

ANSWER = """Reply with a brief rationale (2-6 sentences) followed by ONE JSON object in a ```json fenced block."""


_PILOT_CACHE = {}


def load_pilot():
    if "p" not in _PILOT_CACHE:
        _PILOT_CACHE["p"] = json.load(open(REG_PILOT)) if os.path.exists(REG_PILOT) else None
    return _PILOT_CACHE["p"]


def pilot_block(prov):
    """Neutral, compact rendering of the offline regularisation pilot (validation only, not charged).
    v8: pilot v2 = 3 tuning seeds per config (mean +- sd), compound action at 5%. v7 format (single seed) still supported."""
    p = load_pilot()
    if p is None:
        return []
    if "configs" not in p:      # v7 single-seed table
        title = (f"Regularisation pilot (tuning seed {p['seed']}, validation, this {EPOCHS}-epoch budget; trajectory = "
                 f"current start -> base_lr {PILOT_LR:g} at 5% -> setting below; final = current model; single-seed pilot, "
                 "not charged to this run):")
        if prov == PROV_TUNED:
            title = (f"Regularisation pilot (tuning seed {p['seed']}, validation, this {EPOCHS}-epoch budget; NOTE: run from the "
                     f"transferred-start trajectory adamw lr {START_TRANSFERRED['lr']:g} -> base_lr {PILOT_LR:g} at 5% -> setting "
                     "below, not from this run's start; final = current model; single-seed pilot, not charged to this run):")
        rows = ["  " + " | ".join(("cutout", "label_smoothing", "applied from", "val_acc", "val_loss"))]
        for r in p["runs"]:
            rows.append(f"  {r['cutout']} | {r['label_smoothing']:g} | {r['from_frac']:.0%} | {r['val_acc']:.4f} | {r['val_loss']:.4f}")
        return [title, *rows]
    seeds = ", ".join(str(x) for x in p["seeds"])
    traj = (f"ONE compound action at the 5% decision = base_lr {PILOT_LR:g} + the setting below (row 'from 15%': base_lr "
            f"{PILOT_LR:g} at 5%, setting at the 15% decision); final = current model")
    start = ("current start -> " if prov != PROV_TUNED else
             f"NOTE: run from the transferred-start trajectory adamw lr {START_TRANSFERRED['lr']:g}, not from this run's start -> ")
    title = (f"Regularisation pilot (tuning seeds {seeds}; n = {len(p['seeds'])} seeds per row, mean +- sd; validation split; "
             f"this {EPOCHS}-epoch budget; trajectory = {start}{traj}; offline, not charged to this run):")
    rows = ["  " + " | ".join(("cutout", "label_smoothing", "wd", "applied from", "val_acc mean +- sd", "val_loss mean +- sd", "n"))]
    for c in p["configs"]:
        rows.append(f"  {c['cutout']} | {c['label_smoothing']:g} | {c['wd']:g} | {c['from_frac']:.0%} | "
                    f"{c['val_acc_mean']:.4f} +- {c['val_acc_sd']:.4f} | {c['val_loss_mean']:.4f} +- {c['val_loss_sd']:.4f} | {c['n']}")
    return [title, *rows]


def pilot_best_cfg(path=REG_PILOT_V2):
    """v8: argmax (mean val_acc over the pilot seeds) config of pilot v2; ties -> first in grid order."""
    p = json.load(open(path))
    best = max(p["configs"], key=lambda c: c["val_acc_mean"])
    return {k: best[k] for k in ("cutout", "label_smoothing", "wd", "from_frac")}


def merge_pilot_v2(odir):
    import statistics as st
    parts = {(i, s): f"{odir}/cfg{i}_seed{s}.json" for i in range(len(PILOT_GRID_V2)) for s in PILOT_SEEDS}
    if not all(os.path.exists(f) for f in parts.values()):
        return False
    cfgs = []
    for i, cfg in enumerate(PILOT_GRID_V2):
        rs = [json.load(open(parts[(i, s)])) for s in PILOT_SEEDS]
        va, vl = [r["val_acc"] for r in rs], [r["val_loss"] for r in rs]
        cfgs.append(dict(idx=i, **cfg, n=len(rs), val_acc_mean=round(st.mean(va), 5), val_acc_sd=round(st.stdev(va), 5),
                         val_loss_mean=round(st.mean(vl), 5), val_loss_sd=round(st.stdev(vl), 5),
                         final_acc_gap_mean=round(st.mean(r["final_acc_gap"] for r in rs), 5),
                         per_seed={str(r["seed"]): {k: r[k] for k in ("val_acc", "val_loss", "final_acc_gap", "compute_used")}
                                   for r in rs}))
    json.dump(dict(version="v2", seeds=list(PILOT_SEEDS), split="validation", budget=H.BUDGET, start=START_TRANSFERRED,
                   lr_repair=dict(base_lr=PILOT_LR, at_frac=0.05, compound=True), final="current", charged=False,
                   configs=cfgs), open(REG_PILOT_V2, "w"), indent=1)
    LOG(f"wrote {REG_PILOT_V2}")
    return True


def race_line(tr, k):
    """v9: race budget readout (every report)."""
    st = tr.race_status(k)
    return (f"Branch race budget: races used {st['races_used']}/{st['races_max']}; discarded race compute so far "
            f"{st['discarded_so_far']:,} / cap {st['cap']:,} (remaining {st['remaining']:,}); race available at this decision: "
            + ("yes" if st["available"] else f"no ({st['reason']})"))


def report(tr, tuned, allow_ckpt, final, prov=PROV_TRANSFERRED, k=None):
    r = [f"## Run state  (decision point; compute used {tr.compute:,} / budget {tr.budget:,} = {tr.compute / tr.budget:.0%}, remaining {tr.remaining():,})",
         f"Batch size 500; 1 epoch = {H.EPOCH:,} examples. Model: airbench-style ResNet-less CNN (~2M params, BatchNorm, flip+translate aug).",
         f"Current regularisation: label_smoothing {tr.label_smoothing:g}, cutout {tr.cutout} px (set_regularization).",
         f"Current optimizer: {tr.family}  current lr: {tr.current_lr():.6g}  base (peak) lr of the current plan: {tr.base_lr:.6g}  wd: {tr.wd:g}  schedule: {json.dumps(tr.sched)}",
         f"Provenance: {prov}.",
         *([race_line(tr, k if not final else -1)] if k is not None else []),
         f"Tuned static recipes (tuned at this {EPOCHS}-epoch budget; peak lr found by validation sweep on tuning seed 1000, "
         "linear warmup 0.5 epoch then linear decay to 0 at budget end, default wd):",
         "  " + ", ".join(f"{f}: lr={v['lr']:g} wd={H.DEFAULT_WD[f]:g} (sweep val_acc {v['val_acc']:.4f})" for f, v in tuned.items()),
         *pilot_block(prov),
         "", "## Per-epoch curve (main line)",
         "compute | epoch | optimizer | lr | train_loss | train_acc | val_loss | val_acc | mean_grad_norm"]
    for h in tr.history:
        r.append(f"{h['compute']} | {h['epoch']} | {h['optimizer']} | {h['lr']:.5g} | {h['train_loss']} | {h['train_acc']} | {h['val_loss']} | {h['val_acc']} | {h['grad_norm']}")
    # v6: free generalisation-gap readout (fixed 5k train subset, no augmentation, 4-view predictor, plain CE)
    te = H.evaluate_train_subset(tr.model, tr.data)
    cur = H.evaluate(tr.model, tr.data)
    r += ["", "## Generalisation gap (free; fixed 5000-image TRAIN subset, no augmentation, evaluated exactly like validation, plain cross-entropy)",
          f"now: train-subset acc {te['train_eval_acc']:.4f} / loss {te['train_eval_loss']:.4f}  |  val acc {cur['val_acc']:.4f} / "
          f"loss {cur['val_loss']:.4f}  |  gap (train - val): acc {te['train_eval_acc'] - cur['val_acc']:+.4f}, "
          f"loss {te['train_eval_loss'] - cur['val_loss']:+.4f}",
          "per-epoch: epoch | train-subset acc | val acc | acc gap | train-subset loss | val loss | loss gap (val - train) | cutout | label_smoothing"]
    for h in tr.history:
        if "train_eval_acc" in h:
            r.append(f"{h['epoch']} | {h['train_eval_acc']} | {h['val_acc']} | {h['train_eval_acc'] - h['val_acc']:+.4f} | "
                     f"{h['train_eval_loss']} | {h['val_loss']} | {h['val_loss'] - h['train_eval_loss']:+.4f} | {h['cutout']} | {h['label_smoothing']}")
    r += ["", "## Per-layer statistics over the last segment",
          "layer | weight_norm | relative_update | mean_grad_norm"]
    for l, s in tr.layer_stats().items():
        r.append(f"{l} | {s['weight_norm']} | {s['rel_update_over_segment']} | {s['mean_grad_norm']}")
    if tr.events:
        r += ["", "## Actions applied so far", *[json.dumps(e) for e in tr.events]]
    ai = tr.avg_info()
    if ai is None:
        r += ["", "## In-run running average: off"]
    else:
        ap = tr.avg_eval_approx()
        cur = H.evaluate(tr.model, tr.data)
        r += ["", "## In-run running average: ON  " + json.dumps(ai),
              f"now: running-average val_acc {ap['val_acc']} / val_loss {ap['val_loss']} (averaged BN stats, no recompute = exactly the model "
              f"returned by final averaging with bn=averaged)  |  "
              f"current model val_acc {cur['val_acc']:.4f} / val_loss {cur['val_loss']:.4f}"]
        if tr.avg["hist"]:
            r += ["per-epoch: compute | running-average val_acc (averaged BN stats) | running-average val_loss | current val_acc",
                  *[f"{h['compute']} | {h['approx_avg_val_acc']} | {h['approx_avg_val_loss']} | {h['current_val_acc']}" for h in tr.avg["hist"]]]
    if allow_ckpt:
        r += ["", "## Saved checkpoints (validation scores)", *[json.dumps(c) for c in tr.ckpt_table()]]
    else:
        r += ["", "(Checkpoint access is disabled in this run: no rollback / branch / average / checkpoint selection."
              " The in-run running average (set_averaging, averaging_eval, final averaging) is still available.)"]
    return "\n".join(r)


def call_claude(prompt):
    t0 = time.time()
    with tempfile.TemporaryDirectory() as td:
        try:
            p = subprocess.run([CLAUDE, "-p", "--output-format", "json", "--model", CLAUDE_MODEL],
                               input=prompt, capture_output=True, text=True, timeout=240, cwd=td)
            out = p.stdout
        except subprocess.TimeoutExpired:
            out = ""
    lat = time.time() - t0
    text, tokens = out, 0
    try:
        j = json.loads(out)
        text = j.get("result", "") or ""
        u = j.get("usage", {})
        tokens = sum(int(u.get(k, 0) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens"))
    except Exception:
        pass
    if not text:
        text = "<<empty or failed claude response>> " + out[:500]
    return text, lat, tokens


def parse_json(text):
    m = re.findall(r"```json\s*(\{.*?\})\s*```", text, re.S)
    cands = m[::-1] if m else re.findall(r"(\{.*\})", text, re.S)[::-1]
    for c in cands:
        try:
            return json.loads(c)
        except Exception:
            continue
    return None


REASON_CHARS = 300


def reason_snippet(text, n=REASON_CHARS):
    """Claude's own rationale: the text before the (last) JSON block, whitespace-collapsed, <= n chars."""
    t = text.split("=====ROUND=====")[-1]
    t = re.split(r"```json", t)[0] if "```json" in t else re.sub(r"\{.*\}", "", t, flags=re.S)
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n - 3] + "..."


def probe_summary(p):
    if p.get("type") == "race" and "branches" in p:     # v9: compact race record for the decision memory
        return dict(type="race", epochs=p["epochs"], main_line_val_acc_before=p["main_line_val_acc_before"],
                    branches=[dict(candidate=b["candidate"], val_acc=b["val_acc"], val_loss=b["val_loss"], acc_gap=b["acc_gap"])
                              for b in p["branches"]])
    keep = ("type", "optimizer", "lr", "cutout", "label_smoothing", "steps", "from_ckpt", "ckpts", "val_acc_before", "val_acc_after", "val_loss_after",
            "val_acc", "val_loss", "averaging_bn_recomputed_val_acc", "averaging_bn_averaged_val_acc", "current_val_acc",
            "compute_charged", "error")
    return {k: p[k] for k in keep if k in p}


def memory_block(mem, tr):
    """v4 decision memory: compact record of this run's earlier decisions and what happened since."""
    if not mem:
        return ""
    cur = H.evaluate(tr.model, tr.data)
    r = ["## Your previous decisions in this run (decision memory; most recent last)",
         f"(current main-line val_acc {cur['val_acc']:.4f}, val_loss {cur['val_loss']:.4f})"]
    for m in mem:
        r.append(f"- decision {m['k']} at step {m['step']} ({m['frac']:.0%} of budget): applied {json.dumps(m.get('applied', m['requested']))}")
        r.append(f"  your reason: \"{m['reason']}\"")
        if m["probes"]:
            r.append("  probes: " + "; ".join(json.dumps(probe_summary(p)) for p in m["probes"]))
        r.append(f"  val then: acc {m['val_acc']:.4f} / loss {m['val_loss']:.4f}  ->  change since: "
                 f"acc {cur['val_acc'] - m['val_acc']:+.4f} / loss {cur['val_loss'] - m['val_loss']:+.4f}")
    return "\n".join(r) + "\n\n"


def make_claude_policy(tuned, run_name, memory=True, prov=PROV_TRANSFERRED):
    if load_pilot() is None and not os.environ.get("REG_PILOT_OPTIONAL"):
        raise FileNotFoundError(f"regularisation pilot table {REG_PILOT} missing (v8: run `run_arms.py reg_pilot_v2` first)")
    mem = []
    SYS = system_prompt(prov)
    report_ = lambda tr, tuned, allow_ckpt, final, k=None: report(tr, tuned, allow_ckpt, final, prov, k)

    def observe(k, applied):
        for m in mem:
            if m["k"] == k:
                m["applied"] = applied

    def pol(tr, k, final, allow_ckpt):
        rep = memory_block(mem, tr) + report_(tr, tuned, allow_ckpt, final, k) if memory else report_(tr, tuned, allow_ckpt, final, k)
        c_dec = tr.compute
        ev_dec = dict(val_acc=tr.ckpts[-1]["val_acc"], val_loss=tr.ckpts[-1]["val_loss"])
        if final:
            if not allow_ckpt and tr.avg is None:
                return {"final": "current"}, None   # no checkpoint access and no running average: nothing to decide
            fh = FINAL_HELP if allow_ckpt else FINAL_HELP_NO_CKPT
            if tr.avg is not None:
                fh += "\n" + FINAL_PROBE_HELP
            prompts = [SYS + "\n" + rep + "\n\n" + fh + "\n" + ANSWER]
        else:
            prompts = [SYS + "\n" + rep + "\n\n" + PROBE_HELP.format(n=MAX_PROBES) + "\n" + ANSWER]
        resp, lat, tok = call_claude(prompts[0])
        lats, toks, resps = [lat], [tok], [resp]
        dec = parse_json(resp) or {}
        probe_c = 0
        results = []
        if "probes" in dec and (not final or tr.avg is not None):
            results = []
            is_race = lambda pr: isinstance(pr, dict) and "race" in (pr.get("probe"), pr.get("type"))
            plist = [pr for pr in list(dec["probes"])[:MAX_PROBES] if isinstance(pr, dict)]
            if final:     # only one averaging_eval at the final decision
                plist = [pr for pr in plist if isinstance(pr, dict) and pr.get("type") == "averaging_eval"][:1]
            # v9: a race runs after the other probes of the request (it forks from the state they leave behind)
            plist = [pr for pr in plist if not is_race(pr)] + [pr for pr in plist if is_race(pr)]
            for pr in plist:
                c0 = tr.compute
                try:
                    if is_race(pr):
                        res = tr.race(pr.get("epochs", 1), pr.get("candidates", []), k)
                    elif pr.get("type") == "averaging_eval":
                        res = tr.probe_averaging()
                    elif pr.get("type") == "average_eval" and allow_ckpt:
                        res = tr.probe_average(list(pr.get("checkpoints", [])), bool(pr.get("include_current", True)))
                    else:
                        fc = pr.get("from_ckpt") if allow_ckpt else None
                        res = tr.probe_lookahead(int(pr.get("steps", 20)), pr.get("optimizer"), pr.get("lr"), pr.get("wd"), fc,
                                                 pr.get("cutout"), pr.get("label_smoothing"))
                except Exception as e:
                    res = dict(error=str(e))
                probe_c += tr.compute - c0
                results.append(res)
            race_txt = ""
            if tr._race_pending is not None:
                rr = tr._race_pending["result"]
                race_txt = ("\n\n## Branch race pending (compute of the branches not yet charged)\n"
                            f"Answer {{\"type\":\"adopt_race\",\"index\":i}} (optionally with further compound fields) to make branch i "
                            f"the main line: its {rr['epochs']} epoch(s) count as main-line progress, discarded = {rr['compute_if_adopt']:,}. "
                            f"Any other decision discards every branch (discarded = {rr['compute_if_discard_all']:,}"
                            + ("" if rr["discard_all_allowed"] else "; this exceeds the remaining race budget, so the 'continue' branch "
                               "would be kept as the main line instead") + ") and is applied from the state before the race.")
            p2 = (SYS + "\n" + (memory_block(mem, tr) if memory else "") + report_(tr, tuned, allow_ckpt, final, k) + "\n\n## Your earlier reply\n" + resp +
                  "\n\n## Probe results (compute already charged, except a pending race)\n" + "\n".join(json.dumps(r) for r in results) +
                  race_txt + "\n\nNo more probes are available at this decision point. Now give your decision.\n" +
                  ((FINAL_HELP if allow_ckpt else FINAL_HELP_NO_CKPT) + "\n" if final else "") + ANSWER)
            prompts.append(p2)
            resp2, lat2, tok2 = call_claude(p2)
            resps.append(resp2); lats.append(lat2); toks.append(tok2)
            dec = parse_json(resp2) or {}
        if final:
            action = dec if "final" in dec else {"final": "current"}
        else:
            action = dec if "type" in dec else {"type": "continue"}
        LOG(f"[{run_name}] decision {k} compute={tr.compute} -> {json.dumps(action)[:200]} ({sum(lats):.1f}s)")
        if memory and not final:
            mem.append(dict(k=k, step=c_dec // H.BS, frac=c_dec / H.BUDGET, requested=action, reason=reason_snippet(resps[-1]),
                            probes=results, **ev_dec))
        rec = dict(prompt="\n\n=====ROUND=====\n\n".join(prompts), response="\n\n=====ROUND=====\n\n".join(resps),
                   latency_s=round(sum(lats), 2), tokens=sum(toks), probe_compute=probe_c, probes=results)
        return action, rec
    pol.observe = observe
    pol.memory = mem
    return pol


# ---------------------------------------------------------------- main
def save(tr, arm, seed, extra=None, out=None):
    OUT_ = out or OUT
    path = f"{OUT_}/ckpt/{arm}_seed{seed}.pt"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: v.detach().float().cpu() if v.is_floating_point() else v.cpu() for k, v in tr.model.state_dict().items()}
    torch.save(sd, path)
    ev = H.evaluate(tr.model, tr.data)
    rec = dict(arm=arm, seed=seed, checkpoint=path, compute_used=int(tr.compute), val_acc=ev["val_acc"],
               history=tr.history, events=tr.events, created=time.time(),
               races=tr.races, race_discarded=int(tr.race_discarded))     # v9
    if extra:
        rec.update(extra)
    os.makedirs(f"{OUT_}/runs", exist_ok=True)
    json.dump(rec, open(f"{OUT_}/runs/{arm}_seed{seed}.json", "w"), indent=1)
    LOG(f"{arm} seed{seed}: compute {tr.compute} val_acc {ev['val_acc']:.4f}")
    assert tr.compute <= H.BUDGET


def main():
    mode = sys.argv[1]
    data = H.load_data() if mode not in ("tune_merge", "reg_pilot_v2_merge") else None
    if mode == "tune":
        fam = sys.argv[2] if len(sys.argv) > 2 else None
        res = {}
        for f in ([fam] if fam else H.FAMILIES):
            def one(lr, extended=False):
                t0 = time.time()
                tr = run_static(data, 1000, f, lr)
                ev = H.evaluate(tr.model, data)
                res.setdefault(f, []).append(dict(lr=lr, val_acc=ev["val_acc"], secs=time.time() - t0, extended=extended))
                LOG(f, lr, ev, f"{time.time() - t0:.1f}s", "(grid-edge extension)" if extended else "")
            for lr in GRID[f]:
                one(lr)
            # v4 (pre-registered): if the optimum is on a grid edge, extend that family's grid by ONE point (x2 / x0.5)
            bi = max(range(len(GRID[f])), key=lambda i: res[f][i]["val_acc"])
            if bi == len(GRID[f]) - 1:
                one(GRID[f][-1] * 2, True)
            elif bi == 0:
                one(GRID[f][0] / 2, True)
        os.makedirs("results/tuning", exist_ok=True)
        json.dump(res, open(f"results/tuning/tune_{fam or 'all'}.json", "w"), indent=1)
        return
    if mode == "tune_merge":
        tuned = {}
        for f in H.FAMILIES:
            sw = json.load(open(f"results/tuning/tune_{f}.json"))[f]
            b = max(sw, key=lambda r: r["val_acc"])
            tuned[f] = dict(lr=b["lr"], val_acc=b["val_acc"], sweep=sw)
        json.dump(tuned, open("results/tuning/tuned.json", "w"), indent=1)
        json.dump(dict(budget=H.BUDGET, tuning_seed=1000, grids=GRID), open("results/tuning/meta.json", "w"), indent=1)
        LOG(json.dumps({f: (v["lr"], v["val_acc"]) for f, v in tuned.items()}))
        return
    if mode == "reg_pilot":
        # v7: offline regularisation pilot (tuning seed 1000, validation split only; not an evaluation seed, not charged).
        idx = [int(i) for i in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(len(PILOT_GRID)))
        odir = os.environ.get("PILOT_DIR", "results/tuning/reg_pilot_parts"); os.makedirs(odir, exist_ok=True)
        for i in idx:
            cfg = PILOT_GRID[i]; t0 = time.time()
            tr, _ = run_controlled(data, 1000, dict(START_TRANSFERRED), make_scripted_policy(pilot_actions(cfg)))
            ev = H.evaluate(tr.model, data); te = H.evaluate_train_subset(tr.model, data)
            assert tr.compute <= H.BUDGET
            rec = dict(idx=i, **cfg, val_acc=round(ev["val_acc"], 4), val_loss=round(ev["val_loss"], 4),
                       train_subset_acc=round(te["train_eval_acc"], 4), train_subset_loss=round(te["train_eval_loss"], 4),
                       final_acc_gap=round(te["train_eval_acc"] - ev["val_acc"], 4),
                       final_loss_gap=round(ev["val_loss"] - te["train_eval_loss"], 4),
                       compute_used=int(tr.compute), events=tr.events, secs=round(time.time() - t0, 1))
            json.dump(rec, open(f"{odir}/cfg{i}.json", "w"), indent=1)
            LOG(json.dumps({k: rec[k] for k in ("idx", "cutout", "label_smoothing", "from_frac", "val_acc", "val_loss", "final_acc_gap", "secs")}))
        parts = [json.load(open(f"{odir}/cfg{i}.json")) for i in range(len(PILOT_GRID)) if os.path.exists(f"{odir}/cfg{i}.json")]
        if len(parts) == len(PILOT_GRID):
            json.dump(dict(seed=1000, split="validation", budget=H.BUDGET, start=START_TRANSFERRED, lr_repair=dict(
                type="set_lr", base_lr=PILOT_LR, at_frac=0.05), final="current", charged=False, runs=parts),
                open(REG_PILOT, "w"), indent=1)
            LOG(f"wrote {REG_PILOT}")
        return
    if mode in ("reg_pilot_v2", "reg_pilot_v2_merge"):
        # v8: pilot v2 (tuning seeds 1000-1002, validation split only; not evaluation seeds, not charged to any run)
        odir = os.environ.get("PILOT_DIR", "results/tuning/reg_pilot_v2_parts"); os.makedirs(odir, exist_ok=True)
        if mode == "reg_pilot_v2":
            idx = [int(i) for i in sys.argv[2].split(",")] if len(sys.argv) > 2 else list(range(len(PILOT_GRID_V2)))
            for i in idx:
                cfg = PILOT_GRID_V2[i]
                for sd in PILOT_SEEDS:
                    t0 = time.time()
                    tr, _ = run_controlled(data, sd, dict(START_TRANSFERRED), make_scripted_policy(pilot_actions(cfg)))
                    ev = H.evaluate(tr.model, data); te = H.evaluate_train_subset(tr.model, data)
                    assert tr.compute <= H.BUDGET
                    rec = dict(idx=i, seed=sd, **cfg, actions={str(k): v for k, v in pilot_actions(cfg).items()},
                               val_acc=round(ev["val_acc"], 4), val_loss=round(ev["val_loss"], 4),
                               train_subset_acc=round(te["train_eval_acc"], 4), train_subset_loss=round(te["train_eval_loss"], 4),
                               final_acc_gap=round(te["train_eval_acc"] - ev["val_acc"], 4),
                               final_loss_gap=round(ev["val_loss"] - te["train_eval_loss"], 4),
                               compute_used=int(tr.compute), events=tr.events, secs=round(time.time() - t0, 1))
                    json.dump(rec, open(f"{odir}/cfg{i}_seed{sd}.json", "w"), indent=1)
                    LOG(json.dumps({k: rec[k] for k in ("idx", "seed", "cutout", "label_smoothing", "wd", "from_frac", "val_acc",
                                                        "val_loss", "final_acc_gap", "secs")}))
        ok = merge_pilot_v2(odir)
        if mode == "reg_pilot_v2_merge" and not ok:
            raise SystemExit("pilot v2 parts incomplete")
        return
    if mode == "misspec":
        # Direction D2: start from a deliberately mis-specified recipe (SGD-momentum, lr 10x below tuned).
        seed = int(sys.argv[2]); tuned = json.load(open("results/tuning/tuned.json"))
        # MISSPEC_START=sgd_low (default; SGD lr 0.02 = 10x below tuned) | adamw_default (textbook AdamW lr 1e-3)
        variant = os.environ.get("MISSPEC_START", "sgd_low")
        start = dict(sgd_low=dict(family="sgd_momentum", lr=0.02, wd=H.DEFAULT_WD["sgd_momentum"]),
                     adamw_default=dict(family="adamw", lr=1e-3, wd=H.DEFAULT_WD["adamw"]))[variant]
        odir = "results/misspec" if variant == "sgd_low" else f"results/misspec_{variant}"
        os.makedirs(odir, exist_ok=True)
        def sv(tr, arm, extra=None):
            ev = H.evaluate(tr.model, data)
            rec = dict(arm=arm, seed=seed, compute_used=int(tr.compute), val_acc=ev["val_acc"], history=tr.history, events=tr.events)
            if extra: rec.update(extra)
            json.dump(rec, open(f"{odir}/{arm}_seed{seed}.json", "w"), indent=1)
            sd = {k: v.detach().float().cpu() if v.is_floating_point() else v.cpu() for k, v in tr.model.state_dict().items()}
            os.makedirs(odir + "_ckpt", exist_ok=True); torch.save(sd, f"{odir}_ckpt/{arm}_seed{seed}.pt")
            LOG(arm, seed, tr.compute, ev)
        which = sys.argv[3]
        if which == "base":
            tr, _ = run_controlled(data, seed, start, frozen_policy); sv(tr, "frozen_misspec")
            tr, _ = run_controlled(data, seed, start, make_rule_policy()); sv(tr, "rule_misspec")
        else:
            lp = f"{odir}/claude_misspec_seed{seed}.jsonl"
            tr, _ = run_controlled(data, seed, start, make_claude_policy(tuned, f"claude_misspec s{seed}"), True, lp)
            sv(tr, "claude_misspec", dict(decision_log=lp))
        return
    if mode == "diag":
        # v3 diagnostic arms (NOT in the scored manifest): frozen recipe + fixed averaging rule
        seed = int(sys.argv[2]); tuned = json.load(open(TUNED))
        start = dict(START_TRANSFERRED)      # v5: the frozen arm's (transferred) start
        odir = os.environ.get("DIAG_DIR", "results/diagnostics"); os.makedirs(odir + "/ckpt", exist_ok=True)
        keep = os.environ.get("DIAG_ARMS", "scripted_table_lr,frozen_cutout_diag,scripted_pilot_best,scripted_pilot_best_short").split(",")
        # v8: scripted_pilot_best = transferred start -> ONE compound action (base_lr 8e-3 + pilot-v2 argmax setting) -> current
        pb_cfg = pilot_best_cfg() if ("scripted_pilot_best" in keep or "scripted_pilot_best_short" in keep) else None
        for arm, pol in [a_p for a_p in [("frozen_ema_diag", make_fixed_avg_policy("ema", 0.75, 0.99)),
                         ("frozen_ema_diag_bnrecompute", make_fixed_avg_policy("ema", 0.75, 0.99, bn="recompute")),
                         ("frozen_swa_diag", make_fixed_avg_policy("swa", 0.75, every=5)),
                         ("frozen_swa_diag_bnrecompute", make_fixed_avg_policy("swa", 0.75, every=5, bn="recompute")),
                         ("frozen_ema_diag_d0.995_at0.6", make_fixed_avg_policy("ema", 0.6, 0.995)),
                         ("frozen_ema_diag_d0.999_at0.45", make_fixed_avg_policy("ema", 0.45, 0.999)),
                         # v6: tool-vs-decision controls (transferred start, fixed actions, final current)
                         ("scripted_table_lr", make_scripted_policy(SCRIPTED_TABLE_LR)),
                         ("frozen_cutout_diag", make_scripted_policy(FROZEN_CUTOUT_DIAG)),
                         ("scripted_pilot_best", make_scripted_policy(pilot_actions(pb_cfg)) if pb_cfg else None),
                         # v9: same rule, main line shortened by a fixed 90,000 discarded examples at 15% (exploration cost)
                         ("scripted_pilot_best_short", make_short_policy(pilot_actions(pb_cfg)) if pb_cfg else None)] if a_p[0] in keep]:
            tr, _ = run_controlled(data, seed, start, pol)
            ev = H.evaluate(tr.model, data)
            hist = tr.avg["hist"] if tr.avg else []
            rec = dict(arm=arm, seed=seed, compute_used=int(tr.compute), val_acc=ev["val_acc"], val_loss=ev["val_loss"],
                       bn_averaged_val_acc_at_end=hist[-1]["approx_avg_val_acc"] if hist else None,
                       current_val_acc_at_end=hist[-1]["current_val_acc"] if hist else None,
                       avg_hist=hist, events=tr.events, history=tr.history)
            if arm in ("scripted_pilot_best", "scripted_pilot_best_short"):
                rec.update(pilot_cfg=pb_cfg, pilot_path=REG_PILOT_V2)
            if arm == "scripted_pilot_best_short":
                rec.update(discarded=tr.race_discarded, discard_at_decision=SHORT_AT)
            assert tr.compute <= H.BUDGET
            json.dump(rec, open(f"{odir}/{arm}_seed{seed}.json", "w"), indent=1)
            sd = {k: v.detach().float().cpu() if v.is_floating_point() else v.cpu() for k, v in tr.model.state_dict().items()}
            torch.save(sd, f"{odir}/ckpt/{arm}_seed{seed}.pt")
            LOG(f"{arm} seed{seed}: compute {tr.compute} val_acc {ev['val_acc']:.4f} (avg w/ averaged BN at end "
                f"{rec['bn_averaged_val_acc_at_end']}, main line {rec['current_val_acc_at_end']})")
        return
    seed = int(sys.argv[2])
    arms = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    tuned = json.load(open(TUNED))
    best_f = max(tuned, key=lambda f: tuned[f]["val_acc"])
    start = dict(START_TRANSFERRED)      # v5: shared start of every controller arm (see START_TRANSFERRED)
    tuned_start = dict(family=best_f, lr=tuned[best_f]["lr"], wd=H.DEFAULT_WD[best_f])
    want = lambda a: (arms is None and a != "claude_tuned_start") or (arms is not None and a in arms)
    for f in H.FAMILIES:
        if want(f"static_{f}"):
            save(run_static(data, seed, f, tuned[f]["lr"]), f"static_{f}", seed)
    if want("frozen_agent"):
        tr, _ = run_controlled(data, seed, start, frozen_policy); save(tr, "frozen_agent", seed)
    if want("best_val_checkpoint"):
        tr, _ = run_controlled(data, seed, start, best_val_policy); save(tr, "best_val_checkpoint", seed)
    if want("rule_based"):
        tr, _ = run_controlled(data, seed, start, make_rule_policy()); save(tr, "rule_based", seed)
    if want("random_controller"):
        tr, _ = run_controlled(data, seed, start, make_random_policy(seed, tuned)); save(tr, "random_controller", seed)
    os.makedirs(f"{OUT}/agent_logs", exist_ok=True)
    if want("claude_agent"):
        lp = f"{OUT}/agent_logs/claude_agent_seed{seed}.jsonl"
        tr, logs = run_controlled(data, seed, start, make_claude_policy(tuned, f"claude_agent s{seed}"), True, lp)
        save(tr, "claude_agent", seed, dict(decision_log=lp))
    if want("claude_agent_no_ckpt"):
        lp = f"{OUT}/agent_logs/claude_agent_no_ckpt_seed{seed}.jsonl"
        tr, logs = run_controlled(data, seed, start, make_claude_policy(tuned, f"claude_agent_no_ckpt s{seed}"), False, lp)
        save(tr, "claude_agent_no_ckpt", seed, dict(decision_log=lp))
    if want("claude_tuned_start"):
        # v5 optional UNSCORED diagnostic (not in the manifest): Claude from the tuned 30-epoch optimum; its frozen twin is
        # static_<best family> (bit-identical to frozen from that start). Written under results/diagnostics/.
        dd = os.environ.get("DIAG_DIR", "results/diagnostics")
        os.makedirs(f"{dd}/agent_logs", exist_ok=True)
        lp = f"{dd}/agent_logs/claude_tuned_start_seed{seed}.jsonl"
        tr, logs = run_controlled(data, seed, tuned_start, make_claude_policy(tuned, f"claude_tuned_start s{seed}", prov=PROV_TUNED), True, lp)
        save(tr, "claude_tuned_start", seed, dict(decision_log=lp, start=tuned_start, frozen_twin=f"static_{best_f}"), out=dd)


if __name__ == "__main__":
    main()
