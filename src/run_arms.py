"""Run CIFAR-10 arms for one seed (or the static-optimizer tuning sweep).

Usage:
  python src/run_arms.py tune                 # LR sweep per optimizer on the validation split (seed 1000)
  python src/run_arms.py seed <SEED>          # all arms for one paired seed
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
        tr.train_until(nxt)
        if tr.compute + H.BS > min(H.BUDGET, tr.sched["t_end"] * H.BUDGET):
            break
        tr.save_ckpt()
        c0 = tr.compute
        action, rec = policy(tr, k, False, allow_ckpt)
        applied = tr.apply(action, allow_ckpt=allow_ckpt)
        if rec is not None:
            rec.update(decision_index=k, step=c0 // H.BS, action=applied,
                       is_default=(applied.get("type") == "continue" and len(applied) == 1),
                       probe_compute=rec.get("probe_compute", 0))
            logs.append(rec)
        k += 1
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
                                    "probes": r.get("probes", [])}) + "\n")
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
        c = rng.choice(["continue", "set_lr", "switch_optimizer", "rollback", "set_wd", "average", "set_averaging"])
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
The baseline you must beat is the CURRENT planned recipe left unchanged (it is already a tuned static recipe) and the other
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
Setting a new lr resets lr0 to that value and t0 to now (still decaying to 0 at t_end). end_frac sets t_end as a fraction of the total
budget; training stops when t_end is reached (unused budget is simply unused).
Optimizer switch creates a fresh optimizer state (momentum reset) with a 10-step warmup ramp to the given lr.
Rollback restores weights and optimizer state of a checkpoint, but spent compute is NOT refunded (the schedule clock keeps running).

Available actions (choose exactly one 'type'; you may include extra fields):
  {"type":"continue"}
  {"type":"set_lr","lr":<float>}            or {"type":"set_lr","lr_scale":<float>}
  {"type":"set_wd","wd":<float>}
  {"type":"set_schedule","shape":"linear|cosine|constant","end_frac":<float 0-1>,"lr":<optional float>}
  {"type":"switch_optimizer","optimizer":"adamw|sgd_momentum|lion|muon","lr":<float>,"wd":<optional float>}
  {"type":"rollback","checkpoint":"ckN","lr":<optional float>}
  {"type":"branch","checkpoint":"ckN","optimizer":"...","lr":<float>}   (rollback + new optimizer config)
  {"type":"average","checkpoints":["ckN",...],"include_current":true}   (weight average + BN recompute, costs 5000)
  {"type":"set_averaging","mode":"ema|swa|off","decay":<float 0.9-0.999, ema only>,"every":<int, optional>,"end_frac":<optional float>}
  {"type":"stop"}                                                          (end training now; current model is final)

In-run running average (set_averaging): keeps a SHADOW average of the main-line weights; the main-line weights, optimizer,
data order and schedule are NOT changed by it (unless you also pass end_frac, which acts exactly like set_schedule end_frac).
  - mode "ema": avg = decay*avg + (1-decay)*w after every `every` steps (default every=1, decay default 0.99); the averaging
    horizon is about every/(1-decay) steps. For scale: the whole run is 1350 steps of batch 500.
  - mode "swa": uniform running mean of the weights taken every `every` steps (default 5) from now until the end.
  - "off" discards the average. Starting (again) initialises the average from the current weights.
  - rollback / branch / average restart the running average from the new weights (same settings).
  - Maintaining the average costs 0 training compute. The BatchNorm running statistics are averaged together with the weights.
  - Two ways to return it as the final model:
      {"final":"averaging","bn":"averaged"}  -> averaged weights + averaged BN running statistics. Costs 0 compute. While
         averaging is on, every report shows the validation accuracy/loss of exactly this model (free).
      {"final":"averaging","bn":"recompute"} -> averaged weights with BN statistics recomputed on 5000 training examples
         (charged 5000, like checkpoint averaging). Needs >= 5000 budget left at the end; the planned recipe uses the full
         budget, so this requires end_frac <= (675000-5000)/675000 = 0.99259 (10 fewer main-line steps), set at some decision
         point; every probe charged later also shortens the main line by its cost.
  - Probe averaging_eval (cost 5000) reports the BN-recomputed variant's validation accuracy next to the averaged-BN variant
    and the current model. At the FINAL decision it is cached: finalising with bn="recompute" afterwards is not charged again.
"""

PROBE_HELP = """Before deciding you MAY request up to {n} cheap probes (each is charged to the budget, results are discarded):
  {{"type":"lookahead","steps":<=40,"optimizer":"<family, optional>","lr":<float, optional>,"wd":<optional>,"from_ckpt":"<ckN optional>"}}
     -> trains a throwaway copy for `steps` batches of 500 (cost steps*500) and reports val accuracy/loss before and after.
  {{"type":"average_eval","checkpoints":["ckN",...],"include_current":true}}  -> val accuracy of the weight average (cost 5000)
  {{"type":"averaging_eval"}}  -> val accuracy/loss of the in-run running average with BN recomputed, next to the current
     model's (cost 5000; only if set_averaging is on)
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


def report(tr, tuned, allow_ckpt, final):
    r = [f"## Run state  (decision point; compute used {tr.compute:,} / budget {tr.budget:,} = {tr.compute / tr.budget:.0%}, remaining {tr.remaining():,})",
         f"Batch size 500; 1 epoch = {H.EPOCH:,} examples. Model: airbench-style ResNet-less CNN (~2M params, BatchNorm, label smoothing 0.2, flip+translate aug).",
         f"Current optimizer: {tr.family}  current lr: {tr.current_lr():.6g}  wd: {tr.wd:g}  schedule: {json.dumps(tr.sched)}",
         "Tuned static recipes (peak lr found by validation sweep, linear warmup 0.5 epoch then linear decay to 0 at budget end, default wd):",
         "  " + ", ".join(f"{f}: lr={v['lr']:g} wd={H.DEFAULT_WD[f]:g} (sweep val_acc {v['val_acc']:.4f})" for f, v in tuned.items()),
         "", "## Per-epoch curve (main line)",
         "compute | epoch | optimizer | lr | train_loss | train_acc | val_loss | val_acc | mean_grad_norm"]
    for h in tr.history:
        r.append(f"{h['compute']} | {h['epoch']} | {h['optimizer']} | {h['lr']:.5g} | {h['train_loss']} | {h['train_acc']} | {h['val_loss']} | {h['val_acc']} | {h['grad_norm']}")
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


def make_claude_policy(tuned, run_name):
    def pol(tr, k, final, allow_ckpt):
        rep = report(tr, tuned, allow_ckpt, final)
        if final:
            if not allow_ckpt and tr.avg is None:
                return {"final": "current"}, None   # no checkpoint access and no running average: nothing to decide
            fh = FINAL_HELP if allow_ckpt else FINAL_HELP_NO_CKPT
            if tr.avg is not None:
                fh += "\n" + FINAL_PROBE_HELP
            prompts = [SYSTEM + "\n" + rep + "\n\n" + fh + "\n" + ANSWER]
        else:
            prompts = [SYSTEM + "\n" + rep + "\n\n" + PROBE_HELP.format(n=MAX_PROBES) + "\n" + ANSWER]
        resp, lat, tok = call_claude(prompts[0])
        lats, toks, resps = [lat], [tok], [resp]
        dec = parse_json(resp) or {}
        probe_c = 0
        results = []
        if "probes" in dec and (not final or tr.avg is not None):
            results = []
            plist = list(dec["probes"])[:MAX_PROBES]
            if final:     # only one averaging_eval at the final decision
                plist = [pr for pr in plist if isinstance(pr, dict) and pr.get("type") == "averaging_eval"][:1]
            for pr in plist:
                c0 = tr.compute
                try:
                    if pr.get("type") == "averaging_eval":
                        res = tr.probe_averaging()
                    elif pr.get("type") == "average_eval" and allow_ckpt:
                        res = tr.probe_average(list(pr.get("checkpoints", [])), bool(pr.get("include_current", True)))
                    else:
                        fc = pr.get("from_ckpt") if allow_ckpt else None
                        res = tr.probe_lookahead(int(pr.get("steps", 20)), pr.get("optimizer"), pr.get("lr"), pr.get("wd"), fc)
                except Exception as e:
                    res = dict(error=str(e))
                probe_c += tr.compute - c0
                results.append(res)
            p2 = (SYSTEM + "\n" + report(tr, tuned, allow_ckpt, final) + "\n\n## Your earlier reply\n" + resp +
                  "\n\n## Probe results (compute already charged)\n" + "\n".join(json.dumps(r) for r in results) +
                  "\n\nNo more probes are available at this decision point. Now give your decision.\n" +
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
        rec = dict(prompt="\n\n=====ROUND=====\n\n".join(prompts), response="\n\n=====ROUND=====\n\n".join(resps),
                   latency_s=round(sum(lats), 2), tokens=sum(toks), probe_compute=probe_c, probes=results)
        return action, rec
    return pol


# ---------------------------------------------------------------- main
def save(tr, arm, seed, extra=None):
    path = f"{OUT}/ckpt/{arm}_seed{seed}.pt"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sd = {k: v.detach().float().cpu() if v.is_floating_point() else v.cpu() for k, v in tr.model.state_dict().items()}
    torch.save(sd, path)
    ev = H.evaluate(tr.model, tr.data)
    rec = dict(arm=arm, seed=seed, checkpoint=path, compute_used=int(tr.compute), val_acc=ev["val_acc"],
               history=tr.history, events=tr.events, created=time.time())
    if extra:
        rec.update(extra)
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    json.dump(rec, open(f"{OUT}/runs/{arm}_seed{seed}.json", "w"), indent=1)
    LOG(f"{arm} seed{seed}: compute {tr.compute} val_acc {ev['val_acc']:.4f}")
    assert tr.compute <= H.BUDGET


def main():
    mode = sys.argv[1]
    data = H.load_data() if mode != "tune_merge" else None
    if mode == "tune":
        fam = sys.argv[2] if len(sys.argv) > 2 else None
        res = {}
        for f in ([fam] if fam else H.FAMILIES):
            for lr in GRID[f]:
                t0 = time.time()
                tr = run_static(data, 1000, f, lr)
                ev = H.evaluate(tr.model, data)
                res.setdefault(f, []).append(dict(lr=lr, val_acc=ev["val_acc"], secs=time.time() - t0))
                LOG(f, lr, ev, f"{time.time() - t0:.1f}s")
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
        LOG(json.dumps({f: (v["lr"], v["val_acc"]) for f, v in tuned.items()}))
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
        seed = int(sys.argv[2]); tuned = json.load(open("results/tuning/tuned.json"))
        best_f = max(tuned, key=lambda f: tuned[f]["val_acc"])
        start = dict(family=best_f, lr=tuned[best_f]["lr"], wd=H.DEFAULT_WD[best_f])
        odir = os.environ.get("DIAG_DIR", "results/diagnostics"); os.makedirs(odir + "/ckpt", exist_ok=True)
        for arm, pol in [("frozen_ema_diag", make_fixed_avg_policy("ema", 0.75, 0.99)),
                         ("frozen_ema_diag_bnrecompute", make_fixed_avg_policy("ema", 0.75, 0.99, bn="recompute")),
                         ("frozen_swa_diag", make_fixed_avg_policy("swa", 0.75, every=5)),
                         ("frozen_swa_diag_bnrecompute", make_fixed_avg_policy("swa", 0.75, every=5, bn="recompute")),
                         ("frozen_ema_diag_d0.995_at0.6", make_fixed_avg_policy("ema", 0.6, 0.995)),
                         ("frozen_ema_diag_d0.999_at0.45", make_fixed_avg_policy("ema", 0.45, 0.999))]:
            tr, _ = run_controlled(data, seed, start, pol)
            ev = H.evaluate(tr.model, data)
            hist = tr.avg["hist"] if tr.avg else []
            rec = dict(arm=arm, seed=seed, compute_used=int(tr.compute), val_acc=ev["val_acc"], val_loss=ev["val_loss"],
                       bn_averaged_val_acc_at_end=hist[-1]["approx_avg_val_acc"] if hist else None,
                       current_val_acc_at_end=hist[-1]["current_val_acc"] if hist else None,
                       avg_hist=hist, events=tr.events, history=tr.history)
            assert tr.compute <= H.BUDGET
            json.dump(rec, open(f"{odir}/{arm}_seed{seed}.json", "w"), indent=1)
            sd = {k: v.detach().float().cpu() if v.is_floating_point() else v.cpu() for k, v in tr.model.state_dict().items()}
            torch.save(sd, f"{odir}/ckpt/{arm}_seed{seed}.pt")
            LOG(f"{arm} seed{seed}: compute {tr.compute} val_acc {ev['val_acc']:.4f} (avg w/ averaged BN at end "
                f"{rec['bn_averaged_val_acc_at_end']}, main line {rec['current_val_acc_at_end']})")
        return
    seed = int(sys.argv[2])
    arms = sys.argv[3].split(",") if len(sys.argv) > 3 else None
    tuned = json.load(open("results/tuning/tuned.json"))
    best_f = max(tuned, key=lambda f: tuned[f]["val_acc"])
    start = dict(family=best_f, lr=tuned[best_f]["lr"], wd=H.DEFAULT_WD[best_f])
    want = lambda a: arms is None or a in arms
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


if __name__ == "__main__":
    main()
